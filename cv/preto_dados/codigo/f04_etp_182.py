"""Etapa 2 do Preto, f04: ETP horaria das 182 unidades pelo metodo do P1 (funcoes do calcular_pet_otto.py; t2m do
ERA5-Land pelo centroide, conferido no G1) e criterios 3a a 3d do CRITERIOS_ETAPA2.md, como o f04 da JG (copia em
origem/jg_f04_etp_jg.py). A ETP diaria e calculada ano a ano (a de um dia so depende das horas do proprio dia UTC).

Saidas: forcantes/pet_58585000_diaria.csv (mm/dia, dias x unidades), forcantes/_intermediarios/pet_horaria.npz
(timestamps, pet em mm/h, cobacia) e forcantes/relatorio_f04_etp_182.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forcantes_lib as fl  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
BRUTO = fl.BRUTOS / "u182" / "t2m_centroide"
INTER = fl.FORC / "_intermediarios"
ANOS = range(2020, 2026)
TC_ANOS = (2020, 2024)
MAPA = fl.PRETO / "estaticos" / "mapa_pecas_unidades_58585000.csv"


def terraclimate_anual(gpkg, anos):
    """ETo de Penman-Monteith do TerraClimate (mm/mes, fator 0,1), media no poligono da bacia, total por ano
    (copia da funcao do f04 da JG)."""
    ee = fl.ee_init()
    import geopandas as gpd
    from shapely.geometry import mapping
    pol = gpd.read_file(gpkg).to_crs(4326).union_all().simplify(0.002)
    geom = ee.Geometry(mapping(pol))
    col = ee.ImageCollection("IDAHO_EPSCOR/TERRACLIMATE").select("pet").filterDate(f"{anos[0]}-01-01", f"{anos[1] + 1}-01-01")
    nomes = col.aggregate_array("system:index").getInfo()
    escala = col.first().projection().nominalScale().getInfo()
    v = col.toBands().reduceRegion(ee.Reducer.mean(), geom, scale=escala, maxPixels=1e9).getInfo()
    mensal = {k.split("_")[0]: val * 0.1 for k, val in v.items()}  # chave AAAAMM
    anual = {}
    for k, val in mensal.items():
        anual[int(k[:4])] = anual.get(int(k[:4]), 0.0) + val
    return {"anual_mm": anual, "n_meses": len(nomes), "escala_m": escala, "mensal_mm": mensal}


def anual_soma(ts_s, serie_h):
    """Total por ano (mm) = soma das horas do ano (mm/h x 1 h)."""
    s = pd.Series(serie_h, index=pd.to_datetime(ts_s, unit="s", utc=True))
    return {int(a): float(g.sum()) for a, g in s.groupby(s.index.year)}


def unidades_de_uma_peca(ordem, cob245):
    m = pd.read_csv(MAPA, dtype=str)
    n = m.groupby("cobacia_merged")["cobacia"].agg(list)
    pares = [(u, v[0]) for u, v in n.items() if len(v) == 1]
    iu = [ordem.index(u) for u, _ in pares]
    ip = [cob245.index(p) for _, p in pares]
    return pares, np.array(iu), np.array(ip)


def main():
    rel = {"inicio": fl.agora(), "metodo": "calcular_pet_otto.py do P1 (copia 22_), t2m ERA5-Land pelo centroide",
           "criterios_sha256": fl.el.sha256(fl.FORC / "CRITERIOS_ETAPA2.md")}
    ordem = fl.ordem_jg()   # nesta copia da biblioteca: ottobacia/cobacia do estaticos_58585000.h5
    area = fl.areas_jg()
    w = area / area.sum()
    lat_by_cob, cob_gpkg = fl.lat_centroide(fl.GPKG_UNIDADES)
    assert cob_gpkg == ordem, "ordem do gpkg difere da do h5 dos estaticos"
    rel["n_unidades"] = len(ordem)
    rel["latitude_centroides"] = {"min": float(min(lat_by_cob.values())), "max": float(max(lat_by_cob.values()))}

    partes, cont_lt, cont_gt, linhas, nulos, diag = [], 0, 0, 0, 0, []
    for ano in ANOS:
        df = fl.le_brutos(BRUTO, [(ano, m) for m in range(1, 13)])
        linhas += len(df)
        nulos += int(df["mean"].isna().sum())
        ts_d = pd.to_datetime(df["t"], unit="ms", utc=True).dt.floor("D")
        cont = df.assign(dia=ts_d).groupby(["cob", "dia"]).size()
        cont_lt += int((cont < 24).sum())
        cont_gt += int((cont > 24).sum())
        partes.append(fl.pet_diaria_p1(df, lat_by_cob))
        # diagnostico: temperatura diaria da bacia (mesma agregacao do P1)
        tc_h = df.assign(dia=ts_d, tc=df["mean"] - 273.15)
        tc_h["cob"] = tc_h["cob"].map(fl.norm_cod)
        gd = tc_h.groupby(["cob", "dia"])["tc"].agg(["min", "max", "mean"]).reset_index()
        gd["w"] = gd["cob"].map(dict(zip(ordem, w)))
        diag.append(gd.assign(tmed=gd["mean"] * gd["w"], amp=(gd["max"] - gd["min"]) * gd["w"]).groupby("dia")[["tmed", "amp"]].sum())
        print(f"  {ano}: {len(df)} linhas", flush=True)
        del df, tc_h, gd
    petd = pd.concat(partes).sort_index()
    diag = pd.concat(diag)
    rel["linhas_t2m"] = linhas
    rel["nulos_t2m"] = nulos
    rel["dias_unidade_com_menos_de_24h"] = cont_lt
    rel["dias_unidade_com_mais_de_24h"] = cont_gt

    ts = fl.grade_horaria("2020-01-01 00:00", "2025-12-31 23:00")
    dias_grade = pd.to_datetime(ts, unit="s", utc=True).floor("D")
    rel["dias_sem_pet_na_grade"] = int((~dias_grade.isin(petd.index)).sum())
    peth = fl.pet_horaria_p1(petd, ordem, ts)

    # 3a: formato
    pd_ord = petd.reindex(columns=ordem)
    blocos = peth.reshape(-1, 24, peth.shape[1])
    a3 = {"forma_horaria": list(peth.shape), "dias": int(petd.shape[0]), "unidades": int(petd.shape[1]),
          "nan_horaria": int(np.isnan(peth).sum()), "nan_diaria": int(pd_ord.isna().sum().sum()),
          "min_mm_h": float(peth.min()), "max_mm_h": float(peth.max()),
          "constante_no_dia_utc": bool(np.all(blocos.max(axis=1) == blocos.min(axis=1))),
          "dias_sem_pet_na_grade": rel["dias_sem_pet_na_grade"],
          "primeiro": str(pd.to_datetime(ts[0], unit="s", utc=True)), "ultimo": str(pd.to_datetime(ts[-1], unit="s", utc=True))}
    a3["passa"] = bool(a3["forma_horaria"] == [52608, 182] and a3["dias"] == 2192 and a3["unidades"] == 182
                       and a3["nan_horaria"] == 0 and a3["nan_diaria"] == 0 and a3["min_mm_h"] >= 0
                       and a3["constante_no_dia_utc"] and a3["dias_sem_pet_na_grade"] == 0)
    rel["3a"] = a3

    # 3b: unidades de uma peca contra a peca na extracao das 245 (f02)
    p245 = np.load(INTER / "pet_horaria_p1_245.npz")
    cob245 = [str(x) for x in p245["cobacia"]]
    assert np.array_equal(p245["timestamps"], ts)
    pares, iu, ip = unidades_de_uma_peca(ordem, cob245)
    d3b = np.abs(peth[:, iu].astype(np.float64) - p245["pet"][:, ip].astype(np.float64))
    b3 = {"n_unidades_de_uma_peca": len(pares), "dif_max_mm_h": float(d3b.max()), "frac_iguais_exatos": float((d3b == 0).mean())}
    b3["passa"] = bool(len(pares) == 143 and b3["dif_max_mm_h"] <= 1e-6)
    rel["3b"] = b3

    # 3c: sazonalidade da bacia (media ponderada por area)
    bacia_d = pd.Series(pd_ord.to_numpy() @ w, index=pd_ord.index)
    clim = bacia_d.groupby(bacia_d.index.month).mean()
    rel["3c"] = {"climatologia_mensal_mm_dia": {int(k): round(float(v), 3) for k, v in clim.items()},
                 "mes_max": int(clim.idxmax()), "mes_min": int(clim.idxmin())}
    rel["3c"]["passa"] = bool(rel["3c"]["mes_max"] in (10, 11, 12, 1, 2, 3) and rel["3c"]["mes_min"] in (5, 6, 7))

    # 3d: total anual da bacia contra as 245 pecas (mesma extracao), e informativo contra o h5 do P1
    with h5py.File(fl.H5_V2, "r") as f:
        ts_p = np.concatenate([f[f"{s}/timestamps"][:].astype("int64") for s in fl.SPLITS])
        pet_p = np.concatenate([f[f"{s}/pet"][:] for s in fl.SPLITS]).astype(np.float64)
        area_p = f["ottobacia/area_km2"][:].astype(np.float64)
    wp = area_p / area_p.sum()
    bac182 = peth.astype(np.float64) @ w
    bac245 = p245["pet"].astype(np.float64) @ wp
    an182, an245 = anual_soma(ts, bac182), anual_soma(ts, bac245)
    raz = {a: an182[a] / an245[a] for a in ANOS}
    d3 = {"anual_182_mm": {a: round(an182[a], 1) for a in ANOS}, "anual_245_mm": {a: round(an245[a], 1) for a in ANOS},
          "razao_182_245": {a: round(raz[a], 5) for a in ANOS},
          "media_anual_182_mm": round(float(np.mean([an182[a] for a in ANOS])), 1),
          "media_mm_dia_182": round(float(bac182.mean() * 24), 3)}
    ok = all(0.99 <= r <= 1.01 for r in raz.values())
    nota = all(0.97 <= r <= 1.03 for r in raz.values())
    d3["resultado"] = "passa" if ok else ("passa com nota" if nota else "investigar")
    sel = np.isin(ts, ts_p)
    an182_p = anual_soma(ts[sel], bac182[sel])
    an_p1 = anual_soma(ts_p, pet_p @ wp)
    d3["informativo_vs_h5_p1_nas_horas_da_grade_p1"] = {
        "anual_182_mm": {a: round(v, 1) for a, v in an182_p.items()}, "anual_h5_p1_mm": {a: round(v, 1) for a, v in an_p1.items()},
        "razao": {a: round(an182_p[a] / an_p1[a], 5) for a in an_p1}}
    rel["3d"] = d3

    # informativo: TerraClimate na bacia (uniao das 182) e temperatura
    tc = terraclimate_anual(fl.GPKG_UNIDADES, TC_ANOS)
    anos_c = list(range(TC_ANOS[0], TC_ANOS[1] + 1))
    rel["informativo_terraclimate"] = {
        "terraclimate_anual_mm": {int(k): round(v, 1) for k, v in sorted(tc["anual_mm"].items())},
        "razao_hs_tc_por_ano": {a: round(an182[a] / tc["anual_mm"][a], 3) for a in anos_c},
        "razao_hs_tc_2020_2024": round(float(np.mean([an182[a] for a in anos_c]) / np.mean([tc["anual_mm"][a] for a in anos_c])), 3),
        "razao_hs_tc_2021_2024": round(float(np.mean([an182[a] for a in anos_c[1:]]) / np.mean([tc["anual_mm"][a] for a in anos_c[1:]])), 3),
        "escala_m": tc["escala_m"], "meses": tc["n_meses"]}
    rel["informativo_temperatura"] = {"tmed_media_C": round(float(diag["tmed"].mean()), 2),
                                      "amplitude_media_C": round(float(diag["amp"].mean()), 2)}

    # gravacao
    INTER.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(INTER / "pet_horaria.npz", timestamps=ts, pet=peth.astype(np.float32), cobacia=np.array(ordem))
    tab = pd_ord.copy()
    tab.index = tab.index.strftime("%Y-%m-%d")
    tab.index.name = "dia_utc"
    tab.insert(0, "bacia_ponderada", bacia_d.values)
    tab.round(5).to_csv(fl.FORC / "pet_58585000_diaria.csv", encoding="utf-8")
    rel["fim"] = fl.agora()
    fl.grava_json(fl.FORC / "relatorio_f04_etp_182.json", rel)
    print({k: rel[k] for k in ("3a", "3b", "3c", "3d", "informativo_terraclimate", "informativo_temperatura")})


if __name__ == "__main__":
    main()
