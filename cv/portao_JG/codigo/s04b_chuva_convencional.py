"""Passo 3b: chuva diária dos pluviômetros convencionais (HidroSerieChuva/v1) a até 20 km das duas bacias.

Janelas de um ano civil (limite de 366 dias), de 2016 a 2025, para todos os registros de postos_20km.parquet
(os dois conjuntos, sem repetir código). Brutos: dados/chuva_convencional/brutos/<codigo>.jsonl.gz.
Com o argumento "teste <codigo>", baixa só 2024 dessa estação e mostra o formato.

    uv run python s04b_chuva_convencional.py
"""

from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from comum import DADOS, EP_CHUVA, GravadorBruto, chama, cliente, configura_log, itens, le_bruto, log

ANOS = range(2016, 2026)
_local = threading.local()


def cli_thread():
    if getattr(_local, "cli", None) is None:
        _local.cli = cliente()
    return _local.cli


def params(cod: str, ano: int) -> dict:
    return {"Código da Estação": cod, "Tipo Filtro Data": "DATA_LEITURA",
            "Data Inicial (yyyy-MM-dd)": f"{ano}-01-01", "Data Final (yyyy-MM-dd)": f"{ano}-12-31"}


def baixa(cod: str) -> str:
    caminho = DADOS / "chuva_convencional" / "brutos" / f"{cod}.jsonl.gz"
    feitos = set()
    if caminho.exists():
        feitos = {r["params"]["Data Inicial (yyyy-MM-dd)"] for r in le_bruto(caminho) if r["situacao"] == "ok"}
    g = GravadorBruto(caminho)
    n_it, err = 0, 0
    for ano in ANOS:
        p = params(cod, ano)
        if p["Data Inicial (yyyy-MM-dd)"] in feitos:
            continue
        sit, pay = chama(cli_thread(), EP_CHUVA, p)
        g.grava(EP_CHUVA, p, sit, pay)
        if sit == "ok":
            n_it += len(itens(pay))
        else:
            err += 1
            log.warning("%s %d: %s", cod, ano, sit[:160])
    return f"{cod}: {n_it} itens novos, {err} erros"


def main() -> None:
    configura_log("s04b_chuva_convencional")
    if len(sys.argv) > 2 and sys.argv[1] == "teste":
        with cliente() as cli:
            sit, pay = chama(cli, EP_CHUVA, params(sys.argv[2], 2024))
        it = itens(pay)
        log.info("teste %s: %s, %d itens", sys.argv[2], sit[:100], len(it))
        if it:
            log.info("chaves: %s", sorted(it[0].keys()))
            log.info("exemplo: %s", json.dumps(it[0], ensure_ascii=False)[:1500])
        return
    postos = pd.read_parquet(DADOS / "chuva_convencional" / "postos_20km.parquet")
    # primeiro os que têm pluviômetro no cadastro, depois os demais
    postos["ordem"] = (postos.Tipo_Estacao_Pluviometro != "1").astype(int)
    cods = postos.sort_values(["ordem", "dist_km"]).codigo.drop_duplicates().tolist()
    log.info("%d códigos a baixar (%d anos cada)", len(cods), len(ANOS))
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(baixa, c) for c in cods]
        for k, f in enumerate(as_completed(futs), 1):
            log.info("%s (%d/%d)", f.result(), k, len(cods))


if __name__ == "__main__":
    main()
