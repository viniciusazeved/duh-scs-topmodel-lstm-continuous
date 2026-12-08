"""Passo 1a: inventário da ANA pela API (HidroInventarioEstacoes/v1).

Baixa o inventário completo de SP e PR (filtro por UF, uma chamada cada) e o registro de cada estação
fluviométrica do portão (filtro por código). Brutos em dados/inventario/*.jsonl.gz; tabela normalizada em
dados/inventario/inventario_SP_PR.parquet (todos os campos como vieram, em texto, mais colunas numéricas).

    cd portao_JG/codigo ; uv run python s01_inventario.py
"""

from __future__ import annotations

import pandas as pd

from comum import DADOS, EP_INVENTARIO, GravadorBruto, chama, cliente, configura_log, itens, le_bruto, log

FLUVIO = ["62776800", "62776780", "62776580", "62780700", "64119000", "64115000", "64105800", "64247000"]
UFS = ["SP", "PR"]


def main() -> None:
    configura_log("s01_inventario")
    pasta = DADOS / "inventario"
    pasta.mkdir(parents=True, exist_ok=True)
    g_uf = GravadorBruto(pasta / "inventario_uf.jsonl.gz")
    g_cod = GravadorBruto(pasta / "inventario_codigos.jsonl.gz")
    with cliente() as cli:
        for uf in UFS:
            params = {"Unidade Federativa": uf}
            sit, pay = chama(cli, EP_INVENTARIO, params)
            g_uf.grava(EP_INVENTARIO, params, sit, pay)
            log.info("inventário %s: %s, %d registros", uf, sit[:60], len(itens(pay)))
        for cod in FLUVIO:
            params = {"Código da Estação": int(cod)}
            sit, pay = chama(cli, EP_INVENTARIO, params)
            g_cod.grava(EP_INVENTARIO, params, sit, pay)
            log.info("inventário %s: %s, %d registros", cod, sit[:60], len(itens(pay)))

    linhas = []
    for reg in le_bruto(pasta / "inventario_uf.jsonl.gz"):
        for it in itens(reg["payload"]):
            linhas.append({k: (None if v is None else str(v)) for k, v in it.items()})
    inv = pd.DataFrame(linhas).drop_duplicates()
    inv["codigo"] = inv["codigoestacao"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(8)
    for c_src, c_dst in (("Latitude", "lat"), ("Longitude", "lon"), ("Area_Drenagem", "area_km2"),
                         ("Altitude", "alt_m")):
        inv[c_dst] = pd.to_numeric(inv[c_src].str.replace(",", "."), errors="coerce")
    inv.to_parquet(pasta / "inventario_SP_PR.parquet", index=False)
    log.info("inventário normalizado: %d linhas, %d códigos", len(inv), inv.codigo.nunique())


if __name__ == "__main__":
    main()
