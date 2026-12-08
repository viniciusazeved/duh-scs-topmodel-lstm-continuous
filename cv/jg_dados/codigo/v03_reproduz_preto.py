"""Etapa 3, passo v03: portão da generalização (critério 4.7). O `chuva_lib.py`, com as entradas do Preto, tem de
reproduzir a precipitação dos h5 V1 e V2 da tese (diferença máxima de até 1e-4 mm/h) e as mesmas marcações do QC.

Entradas, só leitura: cópias da tese em D:/Tese/experimentos/chuva_qc/dados_origem (telemetria horária, metadados,
convencionais, ottobacias, IMERG por ottobacia) e as saídas da tese em D:/Tese/experimentos/chuva_qc/saida
(`dataset_58585000_telemqc_v1.h5`, `dataset_58585000_telemqc.h5`, `marcacoes_qc.csv`, `resumo_construcao.json`).
Também calcula, para a regra de contagem do critério 6.1, os telemétricos aprovados do Preto por ano (2021 a 2025).

    ..\\ambiente\\.venv\\Scripts\\python.exe -I v03_reproduz_preto.py
Saídas: ../chuva/relatorio_v03_reproducao_preto.json e ../chuva/_intermediarios/preto_contagem_telemetricos.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geopandas as gpd  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import chuva_lib as cl  # noqa: E402
from chuva_comum import CHUVA, INTER, TESE_QC, agora_local, grava_json, inicia_log, sha256  # noqa: E402

ORIG = TESE_QC / "dados_origem"
SAIDA_TESE = TESE_QC / "saida"
EPSG = 31983
SPLITS = ("train", "val", "test")


def norm_cod(x) -> str:
    s = (x.decode() if isinstance(x, bytes) else str(x)).strip()
    return s[:-2] if s.endswith(".0") else s


def carrega_preto() -> dict:
    ot = gpd.read_file(ORIG / "geo" / "ottobacias_tc.gpkg").to_crs(EPSG)
    colc = next(c for c in ot.columns if c.lower().startswith("cobacia"))
    ot["cob"] = ot[colc].map(norm_cod)
    cen = ot.set_index("cob").geometry.centroid
    ordem = list(ot["cob"])
    c = np.array([[cen[k].x, cen[k].y] for k in ordem])
    ser = pd.read_parquet(ORIG / "postos_md" / "postos_telem_series.parquet")
    ser["codigo"] = ser.codigo.astype(str).str.zfill(8)
    ser["data_hora"] = pd.to_datetime(ser.data_hora, utc=True)
    meta = pd.read_parquet(ORIG / "postos_md" / "postos_meta.parquet")
    meta["codigo"] = meta.codigo.astype(str).str.zfill(8)
    meta = meta.set_index("codigo")
    cods = sorted(ser.codigo.unique())
    piv = ser.pivot_table(index="data_hora", columns="codigo", values="chuva_mm", aggfunc="sum").reindex(columns=cods)
    ps = pd.read_parquet(ORIG / "postos_md" / "postos_series.parquet")
    ps["codigo"] = ps.codigo.astype(str).str.zfill(8)
    ps["data"] = pd.to_datetime(ps.data)
    ps = ps[(ps.data >= "2020-12-01") & (ps.data < "2026-01-08")]
    conv = ps.pivot_table(index="data", columns="codigo", values="chuva_mm", aggfunc="sum")
    partes = []
    with h5py.File(ORIG / "produtos" / "dataset_58585000_imerg.h5", "r") as f:
        for s in SPLITS:
            idx = pd.to_datetime(f[f"{s}/timestamps"][:].astype("int64"), unit="s", utc=True)
            partes.append(pd.DataFrame(f[f"{s}/precipitation"][:].astype(np.float64), index=idx))
    imerg = pd.concat(partes)
    imerg.columns = ordem
    grade = {}
    with h5py.File(SAIDA_TESE / "dataset_58585000_telemqc.h5", "r") as f:
        for s in SPLITS:
            grade[s] = pd.to_datetime(f[f"{s}/timestamps"][:].astype("int64"), unit="s", utc=True)
    return {"c": c, "ordem": ordem, "piv": piv, "meta": meta, "conv": conv, "imerg": imerg, "grade": grade,
            "ot": ot}


def contagem_aprovados(piv: pd.DataFrame, mask: pd.DataFrame, dentro: pd.Series, anos: range) -> pd.DataFrame:
    """Posto-ano com 50% ou mais das horas do ano local com dado válido depois da máscara (critério 6.1)."""
    m = piv.mask(mask.reindex(index=piv.index, columns=piv.columns).fillna(False).to_numpy(bool))
    m = m.mask(m > 305.0)
    m.index = m.index.tz_convert(None) - cl.TZ
    bruto = piv.copy()
    bruto.index = bruto.index.tz_convert(None) - cl.TZ
    linhas = []
    for a in anos:
        n_h = (pd.Timestamp(f"{a + 1}-01-01") - pd.Timestamp(f"{a}-01-01")) / pd.Timedelta(hours=1)
        sel_b = (bruto.index >= pd.Timestamp(f"{a}-01-01")) & (bruto.index < pd.Timestamp(f"{a + 1}-01-01"))
        sel_m = (m.index >= pd.Timestamp(f"{a}-01-01")) & (m.index < pd.Timestamp(f"{a + 1}-01-01"))
        vb = bruto.loc[sel_b].notna().sum() / n_h
        va = m.loc[sel_m].notna().sum() / n_h
        for cod in piv.columns:
            linhas.append({"ano": a, "codigo": cod, "dentro": bool(dentro.get(cod, False)),
                           "frac_bruta": round(float(vb[cod]), 4), "frac_aprovada": round(float(va[cod]), 4)})
    return pd.DataFrame(linhas)


def main() -> None:
    inicia_log("v03")
    INTER.mkdir(parents=True, exist_ok=True)
    rel = {"inicio": agora_local()}
    d = carrega_preto()
    piv, meta, conv, c, ordem = d["piv"], d["meta"], d["conv"], d["c"], d["ordem"]
    print(f"Preto: {len(ordem)} ottobacias, {piv.shape[1]} telemétricos, {piv.shape[0]} horas, {conv.shape[1]} convencionais")
    lacunas = pd.date_range(piv.index.min(), piv.index.max(), freq="h").difference(piv.index)
    rel["lacunas_no_indice_telemetrico"] = int(len(lacunas))
    conv, teste_c1 = cl.c1_convencionais(piv, conv)       # mudança C1 (23:23): no Preto não pode tirar nenhuma série
    rel["c1"] = {"teste": teste_c1.round(3).to_dict(orient="records"),
                 "series_retiradas": teste_c1[teste_c1.sai].codigo.tolist()}
    print("C1 no Preto:", rel["c1"]["series_retiradas"], "\n", teste_c1.round(3).to_string(index=False))
    d["conv"] = conv
    mask, tab, res = cl.qc(piv, meta, conv, EPSG)
    px, py = cl.xy(meta, list(piv.columns), EPSG)
    v1, info_v1 = cl.idw(piv, px.to_numpy(), py.to_numpy(), c, ordem, mascara=mask, sem_posto_nan=True)
    idx = cl.indice_completo(piv.index, *d["grade"].values())
    v1c = v1.reindex(idx)
    conv_o, n_conv = cl.convencional_ottobacias(c, conv, meta, EPSG)
    v2, info_v2, padrao = cl.constroi_v2(v1c, conv_o, d["imerg"])

    # comparação com a tese
    tab_t = pd.read_csv(SAIDA_TESE / "marcacoes_qc.csv", dtype={"codigo": str})
    tab_t["codigo"] = tab_t.codigo.str.zfill(8)
    res_t = json.loads((SAIDA_TESE / "resumo_construcao.json").read_text(encoding="utf-8"))
    comp = {}
    for nome, serie, arq in (("V1", v1c, "dataset_58585000_telemqc_v1.h5"), ("V2", v2, "dataset_58585000_telemqc.h5")):
        comp[nome] = {}
        with h5py.File(SAIDA_TESE / arq, "r") as f:
            for s in ("train", "val", "test"):
                ref = f[f"{s}/precipitation"][:].astype(np.float64)
                rec = serie.reindex(index=d["grade"][s]).to_numpy(np.float32).astype(np.float64)
                dif = np.abs(rec - ref)
                comp[nome][s] = {"forma": list(ref.shape), "nan_ref": int(np.isnan(ref).sum()),
                                 "nan_rec": int(np.isnan(rec).sum()),
                                 "max_abs_dif": float(np.nanmax(dif)) if np.isfinite(dif).any() else None,
                                 "nan_divergentes": int((np.isnan(rec) != np.isnan(ref)).sum())}
        comp[nome]["passa"] = all(v["max_abs_dif"] is not None and v["max_abs_dif"] <= 1e-4 and v["nan_divergentes"] == 0
                                  for k, v in comp[nome].items() if k in ("train", "val", "test"))
    cont_rec = tab.groupby("regra").size().to_dict()
    cont_tese = tab_t.groupby("regra").size().to_dict()
    chave = ["codigo", "periodo", "regra"]
    a = set(map(tuple, tab[chave].astype(str).to_numpy()))
    b = set(map(tuple, tab_t[chave].astype(str).to_numpy()))
    comp["marcacoes"] = {"reconstruida": cont_rec, "tese": cont_tese, "so_na_reconstrucao": sorted(a - b)[:20],
                         "so_na_tese": sorted(b - a)[:20], "iguais": a == b,
                         "fora_r4_reconstruida": res["postos_fora_r4"], "fora_r4_tese": res_t["qc"]["postos_fora_r4"]}
    comp["info_v1"] = {"reconstruida": info_v1, "tese": res_t["v1"]}
    comp["info_v2"] = {"reconstruida": {k: info_v2[k] for k in ("dias_otto_conv_nan", "frac_volume", "fator_percentis_vol",
                                                                 "horas_otto_acima_100", "max_mm_h", "dias_sem_posto")},
                       "tese": res_t["v2"]}
    comp["convencao"] = {"reconstruida": res["convencao_data"], "tese": res_t["qc"]["convencao_data"]}
    comp["r4_detalhe"] = res["r4_detalhe"]
    passa = comp["V1"]["passa"] and comp["V2"]["passa"] and comp["marcacoes"]["iguais"] and \
        sorted(comp["marcacoes"]["fora_r4_reconstruida"]) == sorted(comp["marcacoes"]["fora_r4_tese"])
    rel["comparacao"] = comp
    rel["portao_4_7"] = "passa" if passa else "NÃO PASSA"
    print(json.dumps({k: comp[k] for k in ("V1", "V2")}, indent=1))
    print("marcações:", comp["marcacoes"]["reconstruida"], "tese:", comp["marcacoes"]["tese"], "iguais:",
          comp["marcacoes"]["iguais"])
    print("R4:", comp["marcacoes"]["fora_r4_reconstruida"], comp["marcacoes"]["fora_r4_tese"])
    print("V2 info reconstruída:", comp["info_v2"]["reconstruida"])
    print("PORTÃO 4.7:", rel["portao_4_7"])

    # contagem de telemétricos aprovados no Preto (critério 6.1), 2021 a 2025
    poli = d["ot"].geometry.union_all()
    pts = gpd.GeoSeries(gpd.points_from_xy(meta.reindex(piv.columns).lon.astype(float),
                                           meta.reindex(piv.columns).lat.astype(float)), crs=4326).to_crs(EPSG)
    dentro = pd.Series([poli.contains(p) or poli.touches(p) for p in pts], index=piv.columns)
    cont = contagem_aprovados(piv, mask, dentro, range(2021, 2026))
    cont.to_csv(INTER / "preto_contagem_telemetricos.csv", index=False)
    area = float(d["ot"].area.sum() / 1e6)
    por_ano = cont.assign(ok=cont.frac_aprovada >= 0.5, okb=cont.frac_bruta >= 0.5).groupby("ano").apply(
        lambda g: pd.Series({"aprovados_20km": int(g.ok.sum()), "aprovados_dentro": int((g.ok & g.dentro).sum()),
                             "brutos_20km": int(g.okb.sum()), "brutos_dentro": int((g.okb & g.dentro).sum())}))
    por_ano["dens_dentro_por_1000km2"] = por_ano.aprovados_dentro / area * 1000
    rel["preto_contagem"] = {"area_km2": round(area, 2), "por_ano": por_ano.to_dict(orient="index"),
                             "mediana_aprovados_20km": float(por_ano.aprovados_20km.median()),
                             "mediana_dens_dentro": float(por_ano.dens_dentro_por_1000km2.median())}
    print("Preto, telemétricos aprovados por ano:\n", por_ano.to_string())
    rel["sha256_entradas"] = {str(p.relative_to(TESE_QC)): sha256(p) for p in (
        ORIG / "postos_md" / "postos_telem_series.parquet", ORIG / "postos_md" / "postos_meta.parquet",
        ORIG / "postos_md" / "postos_series.parquet", ORIG / "geo" / "ottobacias_tc.gpkg",
        ORIG / "produtos" / "dataset_58585000_imerg.h5", SAIDA_TESE / "dataset_58585000_telemqc_v1.h5",
        SAIDA_TESE / "dataset_58585000_telemqc.h5")}
    rel["fim"] = agora_local()
    grava_json(CHUVA / "relatorio_v03_reproducao_preto.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
