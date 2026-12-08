"""Passo 1d: dados convencionais das estações fluviométricas pela API REST da ANA.

Para cada estação: cotas e vazões convencionais (HidroSerieCotas, HidroSerieVazao; registros mensais), medições
de descarga (HidroSerieResumoDescarga), perfis transversais (HidroSeriePerfilTransversal) e curvas de descarga
(HidroSerieCurvaDescarga). Janelas de um ano civil (limite de 366 dias). A curva é filtrada pela data da última
alteração (conferido em teste: a consulta de 2021 devolve curvas válidas de 1981 a 2019, alteradas em 16/04/2021),
por isso varre 1990 a 2026. Brutos: dados/fluvio_convencional/<codigo>.jsonl.gz (um registro por chamada).

    uv run python s03_fluvio_convencional.py
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from comum import (DADOS, EP_COTAS, EP_CURVA, EP_PERFIL, EP_RESUMO, EP_VAZAO, GravadorBruto, chama, cliente,
                   configura_log, itens, le_bruto, log)

ESTACOES = ["62776800", "62776780", "62776580", "62780700", "62776750", "64119000", "64115000", "64080000"]
PLANO = [
    (EP_COTAS, range(2015, 2026), True),
    (EP_VAZAO, range(2015, 2026), True),
    (EP_RESUMO, range(2005, 2026), True),
    (EP_PERFIL, range(2010, 2026), True),
    (EP_CURVA, range(1990, 2027), False),
]
_local = threading.local()


def cli_thread():
    if getattr(_local, "cli", None) is None:
        _local.cli = cliente()
    return _local.cli


def chave(ep: str, p: dict) -> str:
    return f"{ep}|{p['Data Inicial (yyyy-MM-dd)']}"


def baixa_estacao(cod: str) -> str:
    caminho = DADOS / "fluvio_convencional" / f"{cod}.jsonl.gz"
    feitos = set()
    if caminho.exists():
        feitos = {chave(r["endpoint"], r["params"]) for r in le_bruto(caminho) if r["situacao"] == "ok"}
    g = GravadorBruto(caminho)
    n_ok = n_it = n_err = 0
    for ep, anos, com_tipo in PLANO:
        for ano in anos:
            p = {"Código da Estação": cod, "Data Inicial (yyyy-MM-dd)": f"{ano}-01-01",
                 "Data Final (yyyy-MM-dd)": f"{ano}-12-31"}
            if com_tipo:
                p = {"Código da Estação": cod, "Tipo Filtro Data": "DATA_LEITURA", **{k: v for k, v in p.items()
                                                                                       if k != "Código da Estação"}}
            if chave(ep, p) in feitos:
                continue
            sit, pay = chama(cli_thread(), ep, p)
            g.grava(ep, p, sit, pay)
            if sit == "ok":
                n_ok += 1
                n_it += len(itens(pay))
            else:
                n_err += 1
                log.warning("%s %s %d: %s", cod, ep, ano, sit[:160])
    return f"{cod}: {n_ok} chamadas ok, {n_err} com erro, {n_it} itens"


def main() -> None:
    configura_log("s03_fluvio_convencional")
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(baixa_estacao, c): c for c in ESTACOES}
        for f in as_completed(futs):
            log.info(f.result())


if __name__ == "__main__":
    main()
