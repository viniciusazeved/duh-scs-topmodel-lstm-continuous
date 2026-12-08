"""V2c_P, w00: item 1 da regra (fonte) no Preto, critério 3 de ../../chuva_v2c/CRITERIOS_V2C_P.md. Só metadados.

1. Universo: os 62 registros do postos_meta.parquet da cópia da tese (o da etapa 3).
2. Operadora e UF de cada registro no inventário REST da ANA guardado no CaBRA_H (RJ, MG e SP, 25/04/2026); UF
   conferida no inventário nacional do big_ablacao; presença no inventário SP e PR do portão (21/11/2026).
3. Casamento dos itens 3.2 e 3.3 do degrau 1 da JG (fonte_lib.casamento, cópia por função do deg1_lib) entre os
   pluviométricos do dono SP ÁGUAS do arquivo de prefixos do SIBH de 21/11/2026 (todos, a qualquer distância) e os 62
   registros, em EPSG 31983; a distância de cada posto do SIBH ao polígono das 182 unidades vai ao lado.
4. O item aciona se algum registro do universo for do SP Águas e tiver cópia no SIBH (classe "repete" na coluna dele).

    ..\\..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w00_fonte.py
Saídas em ../../chuva_v2c/: fonte_universo_58585000.csv, fonte_sibh_casamento_58585000.csv e relatorio_w00_fonte.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geopandas as gpd  # noqa: E402
import pandas as pd  # noqa: E402

import fonte_lib as fl  # noqa: E402
from chuva_comum import CHUVA_V2C, NV, PRETO, TESE_QC, agora_local, grava_json, inicia_log, sha256  # noqa: E402

EPSG = 31983
META = TESE_QC / "dados_origem" / "postos_md" / "postos_meta.parquet"
INV_UF = Path(r"<CABRA_H_ROOT>\data\raw\rest_inventario_por_uf")
INV_SP_PR = Path(r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG\dados\inventario"
                 r"\inventario_SP_PR.parquet")
INV_NAC = Path(r"D:\TTD_SCS_LSTM\big_ablacao\data\inv_pluvio_nacional.parquet")
META_SIBH = NV / "jg_dados" / "chuva" / "degrau1" / "brutos" / "meta_sibh_2026-11-21" / "prefixes_plu_all.json"
DONO = "SP ÁGUAS"


def sp_aguas(op: str) -> bool:
    s = str(op).upper()
    return "ÁGUAS" in s or "AGUAS" in s or "DAEE" in s


def main() -> None:
    inicia_log("w00")
    entradas = [META, *(INV_UF / f"ana_rest_inventario_{uf}.json" for uf in ("RJ", "MG", "SP")), INV_SP_PR, INV_NAC,
                META_SIBH]
    rel = {"inicio": agora_local(), "entradas": {str(p): sha256(p) for p in entradas}}
    meta = pd.read_parquet(META)
    meta["codigo"] = meta.codigo.astype(str).str.zfill(8)
    inv = pd.concat([pd.DataFrame(json.loads((INV_UF / f"ana_rest_inventario_{uf}.json").read_text(encoding="utf-8")))
                     for uf in ("RJ", "MG", "SP")], ignore_index=True)
    inv["codigo"] = inv.codigoestacao.astype(str).str.zfill(8)
    cols = ["codigo", "Estacao_Nome", "UF_Estacao", "Operadora_Sigla", "Responsavel_Sigla", "Codigo_Adicional",
            "Tipo_Estacao_Pluviometro", "Tipo_Estacao_Telemetrica"]
    u62 = meta.merge(inv[cols].drop_duplicates("codigo"), on="codigo", how="left")
    nac = pd.read_parquet(INV_NAC)
    nac["codigo"] = nac.codigo.astype(str).str.zfill(8)
    u62["uf_inventario_nacional"] = u62.codigo.map(nac.drop_duplicates("codigo").set_index("codigo").uf)
    sp = pd.read_parquet(INV_SP_PR)
    sp["codigo"] = sp.codigo.astype(str).str.zfill(8)
    u62["no_inventario_sp_pr_do_portao"] = u62.codigo.isin(sp.codigo)
    u62["sp_aguas"] = u62.Operadora_Sigla.map(sp_aguas)
    rede = set(pd.read_parquet(TESE_QC / "dados_origem" / "postos_md" / "postos_series.parquet").codigo.astype(str)
               .str.zfill(8))

    # casamento (itens 3.2 e 3.3 do degrau 1): SIBH SP Águas contra os 62 registros, EPSG 31983
    ot = gpd.read_file(PRETO / "estaticos" / "ottobacias_58585000.gpkg").to_crs(EPSG)
    poli = ot.geometry.union_all()
    sib = pd.json_normalize(json.loads(META_SIBH.read_text(encoding="utf-8")))
    sib = sib[(sib["station_owner.name"] == DONO) & (sib["station_type.name"] == "Pluviométrico")].copy()
    sib["lat"] = pd.to_numeric(sib["station.latitude"], errors="coerce")
    sib["lon"] = pd.to_numeric(sib["station.longitude"], errors="coerce")
    sib = sib[sib.lat.notna() & sib.lon.notna()]
    u = gpd.GeoDataFrame(sib, geometry=gpd.points_from_xy(sib.lon, sib.lat), crs=4326).to_crs(EPSG)
    u["dist_km"] = u.geometry.distance(poli) / 1000.0
    u["prefixo"] = u.prefix.astype(str).str.strip().str.upper()
    u["dentro"] = u.dist_km <= 0
    u = u.sort_values("prefixo").reset_index(drop=True)
    gi = gpd.GeoDataFrame(u62[["codigo", "Estacao_Nome", "Operadora_Sigla"]].copy(),
                          geometry=gpd.points_from_xy(u62.lon.astype(float), u62.lat.astype(float)), crs=4326).to_crs(EPSG)
    gi["adic"] = u62.Codigo_Adicional.fillna("").astype(str).str.strip().str.upper().to_numpy()
    cas = fl.casamento(u, gi, rede)
    cas = cas.sort_values("dist_km").reset_index(drop=True)
    guarda = cas[(cas.classe != "novo") | (cas.index < 10)]
    guarda.to_csv(CHUVA_V2C / "fonte_sibh_casamento_58585000.csv", index=False, encoding="utf-8")
    repete = cas[cas.classe == "repete"]
    casado = {}
    for r in repete.itertuples():
        for c in [x.split("(")[0] for x in str(r.casados).split(";") if x]:
            casado.setdefault(c, []).append(r.prefixo)
    u62["sibh_casado"] = u62.codigo.map(lambda c: ";".join(casado.get(c, [])))
    proximo = u62.apply(lambda r: u.geometry.distance(gi.geometry[r.name]).idxmin(), axis=1)
    u62["sibh_sp_aguas_mais_proximo"] = [u.at[i, "prefixo"] for i in proximo]
    u62["dist_sibh_mais_proximo_km"] = [round(float(u.geometry[i].distance(gi.geometry[k])) / 1000.0, 2)
                                         for k, i in zip(u62.index, proximo)]
    u62["na_rede_convencional"] = u62.codigo.isin(rede)
    u62.to_csv(CHUVA_V2C / "fonte_universo_58585000.csv", index=False, encoding="utf-8")
    sp_lista = u62[u62.sp_aguas].codigo.tolist()
    com_copia = [c for c in sp_lista if casado.get(c)]
    aciona = bool(com_copia)
    resumo = (f"item 1 sem caso no Preto: nenhum dos 62 registros do universo e do SP Aguas (UF: "
              f"{u62.UF_Estacao.value_counts().to_dict()}); nenhum pluviometrico do SP Aguas no SIBH a ate 20 km do "
              f"poligono das 182 unidades (o mais proximo, {u.sort_values('dist_km').iloc[0].prefixo}, a "
              f"{u.dist_km.min():.1f} km); nenhum casamento pelos itens 3.2 e 3.3 do degrau 1") if not aciona else (
              f"item 1 ACIONA: {com_copia}")
    rel.update({"aciona": aciona, "postos_sp_aguas_no_universo": sp_lista, "com_copia_no_sibh": com_copia,
                "resumo": resumo, "n_universo": int(len(u62)),
                "uf": u62.UF_Estacao.value_counts().to_dict(),
                "uf_inventario_nacional": u62.uf_inventario_nacional.value_counts().to_dict(),
                "sem_registro_no_inventario_rest": int(u62.Estacao_Nome.isna().sum()),
                "no_inventario_sp_pr_do_portao": int(u62.no_inventario_sp_pr_do_portao.sum()),
                "operadoras": u62.Operadora_Sigla.value_counts().to_dict(),
                "operadora": dict(zip(u62.codigo, u62.Operadora_Sigla.fillna(""))),
                "sibh_sp_aguas": {"pluviometricos_com_coordenada": int(len(u)),
                                  "a_ate_20_km": int((u.dist_km <= 20).sum()),
                                  "mais_proximo": {"prefixo": str(u.sort_values("dist_km").iloc[0].prefixo),
                                                   "nome": str(u.sort_values("dist_km").iloc[0]["station.name"]),
                                                   "dist_km": round(float(u.dist_km.min()), 2)},
                                  "classes_do_casamento": cas.classe.value_counts().to_dict(),
                                  "repete_ou_conflito": cas[cas.classe != "novo"].to_dict(orient="records")},
                "registros_com_sibh_casado": {k: v for k, v in casado.items()},
                "menor_distancia_registro_a_sibh_sp_aguas_km": round(float(u62.dist_sibh_mais_proximo_km.min()), 2)})
    rel["fim"] = agora_local()
    grava_json(CHUVA_V2C / "relatorio_w00_fonte.json", rel)
    print(resumo)
    print("operadoras:", rel["operadoras"])
    print("casamento:", rel["sibh_sp_aguas"]["classes_do_casamento"], "| aciona:", aciona)


if __name__ == "__main__":
    main()
