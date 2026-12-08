"""Passo 1c: séries telemétricas adotadas (cota, vazão e chuva) pela API REST da ANA.

Endpoint HidroinfoanaSerieTelemetricaAdotada/v2 (até 10 estações por chamada, janela de 30 dias; a janela com
"Data de Busca" D cobre de D-29 00:00 a D 23:45, conferido em teste). Janelas contíguas de 30 dias, de
2025-12-31 para trás até cobrir 2015-01-01. Dois grupos (JG e Buri) para não carregar demais cada resposta.
Brutos: dados/telemetria/telem_v2_<grupo>.jsonl.gz (um registro por chamada). Tabela longa com todos os
campos, em texto como vieram: dados/telemetria/telem_<grupo>_longo.parquet.

    uv run python s02_telemetria.py
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta

import pandas as pd

from comum import DADOS, EP_TELEM_V2, GravadorBruto, chama, cliente, configura_log, itens, le_bruto, log

GRUPOS = {
    "JG": ["62776800", "62776780", "62776580", "62780700", "62776750"],
    "BURI": ["64119000", "64115000", "64080000"],
}
INICIO = date(2015, 1, 1)
FIM = date(2025, 12, 31)


def janelas() -> list[date]:
    out, d = [], FIM
    while True:
        out.append(d)
        if d - timedelta(days=29) <= INICIO:
            return out
        d -= timedelta(days=30)


_local = threading.local()


def cli_thread():
    """Um cliente por thread (o token do cliente não é compartilhado entre threads)."""
    if getattr(_local, "cli", None) is None:
        _local.cli = cliente()
    return _local.cli


def baixa_grupo(nome: str, cods: list[str]) -> None:
    pasta = DADOS / "telemetria"
    caminho = pasta / f"telem_v2_{nome}.jsonl.gz"
    feitos: set[str] = set()
    if caminho.exists():
        for r in le_bruto(caminho):
            if r["situacao"] == "ok":
                feitos.add(r["params"]["Data de Busca (yyyy-MM-dd)"])
    g = GravadorBruto(caminho)
    pend = [d for d in janelas() if d.isoformat() not in feitos]
    log.info("grupo %s: %d janelas, %d pendentes", nome, len(janelas()), len(pend))

    def tarefa(d: date) -> tuple[str, str, int]:
        params = {"Codigos_Estacoes": ",".join(cods), "Tipo Filtro Data": "DATA_LEITURA",
                  "Data de Busca (yyyy-MM-dd)": d.isoformat(), "Range Intervalo de busca": "DIAS_30"}
        sit, pay = chama(cli_thread(), EP_TELEM_V2, params)
        g.grava(EP_TELEM_V2, params, sit, pay)
        return d.isoformat(), sit, len(itens(pay))

    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(tarefa, d) for d in pend]
        for k, f in enumerate(as_completed(futs), 1):
            d, sit, n = f.result()
            log.info("%s %s: %s, %d itens (%d/%d)", nome, d, sit[:80], n, k, len(pend))


def consolida(nome: str) -> None:
    pasta = DADOS / "telemetria"
    linhas = []
    for r in le_bruto(pasta / f"telem_v2_{nome}.jsonl.gz"):
        if r["situacao"] != "ok":
            continue
        for it in itens(r["payload"]):
            linhas.append({k: (None if v is None else str(v)) for k, v in it.items()})
    df = pd.DataFrame(linhas).drop_duplicates()
    df.to_parquet(pasta / f"telem_{nome}_longo.parquet", index=False)
    cont = df.groupby("codigoestacao").size()
    log.info("consolidado %s: %d linhas; por estação: %s", nome, len(df), cont.to_dict())


def main() -> None:
    configura_log("s02_telemetria")
    for nome, cods in GRUPOS.items():
        baixa_grupo(nome, cods)
        consolida(nome)


if __name__ == "__main__":
    main()
