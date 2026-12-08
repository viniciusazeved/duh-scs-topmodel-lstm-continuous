"""Etapa 2, f04: ETP horaria da JG pelo metodo do P1 (funcoes do calcular_pet_otto.py; t2m do ERA5-Land pelo
centroide, conferido no E1b) e criterios 4a a 4c do CRITERIOS_ETAPA2.md.

Saidas: forcantes/pet_62776800_diaria.csv (mm/dia, dias x ottobacias), forcantes/_intermediarios/pet_horaria.npz
(timestamps, pet em mm/h, cobacia) e forcantes/relatorio_f04_etp_jg.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forcantes_lib as fl  # noqa: E402

import calendar

import h5py
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BRUTO = fl.BRUTOS / "jg" / "t2m_centroide"
INTER = fl.FORC / "_intermediarios"
REF1_PM = 1082.0     # ETo PM-FAO, CRHEA-USP (Itirapina), 2005 (Barreto, Wendland e Marcuzzo, 2009)
REF1_TH = 936.0      # Thornthwaite, mesma fonte
REF2_VIES = 1.13     # HS sobre PM, Bebedouro (Palaretti, Mantovani e Sediyama, 2014)
TC_ANOS = (2016, 2024)


def anual_por_media(ts_s, serie_h):
    """Total anual (mm) = media horaria do ano x 24 x dias do ano (a PET e constante no dia)."""
    idx = pd.to_datetime(ts_s, unit="s", utc=True)
    s = pd.Series(serie_h, index=idx)
    out = {}
    for a, g in s.groupby(s.index.year):
        out[int(a)] = float(g.mean() * 24 * (366 if calendar.isleap(a) else 365))
    return out


def terraclimate_anual(gpkg, anos):
    """ETo de Penman-Monteith do TerraClimate (mm/mes, fator 0,1), media no poligono da bacia, total por ano."""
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


def main():
    rel = {"inicio": fl.agora(), "metodo": "calcular_pet_otto.py do P1 (copia 22_), t2m ERA5-Land pelo centroide"}
    df = fl.le_brutos(BRUTO)
    rel["linhas_t2m"] = int(len(df))
    rel["nulos_t2m"] = int(df["mean"].isna().sum())
    ordem = fl.ordem_jg()
    area = fl.areas_jg()
    lat_by_cob, cob_gpkg = fl.lat_centroide(fl.GPKG_JG)
    assert cob_gpkg == ordem, "ordem do gpkg difere da do h5 dos estaticos"
    rel["latitude_centroides"] = {"min": float(min(lat_by_cob.values())), "max": float(max(lat_by_cob.values()))}

    # horas por dia e ottobacia (o codigo do P1 usa as horas presentes)
    ts_d = pd.to_datetime(df["t"], unit="ms", utc=True).dt.floor("D")
    cont = df.assign(dia=ts_d).groupby(["cob", "dia"]).size()
    rel["dias_ottobacia_com_menos_de_24h"] = int((cont < 24).sum())
    rel["dias_ottobacia_com_mais_de_24h"] = int((cont > 24).sum())

    petd = fl.pet_diaria_p1(df, lat_by_cob)
    ts = fl.grade_horaria("2016-01-01 00:00", "2025-12-31 23:00")
    dias_grade = pd.to_datetime(ts, unit="s", utc=True).floor("D")
    rel["dias_sem_pet_na_grade"] = int((~dias_grade.isin(petd.index)).sum())
    peth = fl.pet_horaria_p1(petd, ordem, ts)

    # 4a: formato
    pd_ord = petd.reindex(columns=ordem)
    blocos = peth.reshape(-1, 24, peth.shape[1])
    a4 = {"forma_horaria": list(peth.shape), "dias": int(petd.shape[0]), "ottobacias": int(petd.shape[1]),
          "nan_horaria": int(np.isnan(peth).sum()), "nan_diaria": int(pd_ord.isna().sum().sum()),
          "min_mm_h": float(peth.min()), "max_mm_h": float(peth.max()),
          "constante_no_dia_utc": bool(np.all(blocos.max(axis=1) == blocos.min(axis=1))),
          "primeiro": str(pd.to_datetime(ts[0], unit="s", utc=True)), "ultimo": str(pd.to_datetime(ts[-1], unit="s", utc=True))}
    a4["passa"] = bool(a4["forma_horaria"] == [87672, 137] and a4["dias"] == 3653 and a4["nan_horaria"] == 0
                       and a4["nan_diaria"] == 0 and a4["min_mm_h"] >= 0 and a4["constante_no_dia_utc"])
    rel["4a"] = a4

    # serie da bacia (media ponderada por area)
    w = area / area.sum()
    bacia_d = pd.Series(pd_ord.to_numpy() @ w, index=pd_ord.index)
    clim = bacia_d.groupby(bacia_d.index.month).mean()
    rel["4b"] = {"climatologia_mensal_mm_dia": {int(k): round(float(v), 3) for k, v in clim.items()},
                 "mes_max": int(clim.idxmax()), "mes_min": int(clim.idxmin())}
    rel["4b"]["passa"] = bool(rel["4b"]["mes_max"] in (10, 11, 12, 1, 2, 3) and rel["4b"]["mes_min"] in (5, 6, 7))

    # 4c: total anual
    anual = bacia_d.groupby(bacia_d.index.year).sum()
    media_anual = float(anual.mean())
    tc = terraclimate_anual(fl.GPKG_JG, TC_ANOS)
    anos_c = [a for a in range(TC_ANOS[0], TC_ANOS[1] + 1)]
    hs_c = float(np.mean([anual[a] for a in anos_c]))
    tc_c = float(np.mean([tc["anual_mm"][a] for a in anos_c]))
    r1, r3 = media_anual / REF1_PM, hs_c / tc_c
    c4 = {"anual_mm": {int(k): round(float(v), 1) for k, v in anual.items()}, "media_2016_2025_mm": round(media_anual, 1),
          "media_mm_dia": round(float(bacia_d.mean()), 3),
          "ref1_pm_crhea_2005_mm": REF1_PM, "razao_ref1": round(r1, 3),
          "ref1_thornthwaite_mm": REF1_TH, "razao_thornthwaite": round(media_anual / REF1_TH, 3),
          "esperado_ref2_mm": round(REF2_VIES * REF1_PM, 1),
          "terraclimate_anual_mm": {int(k): round(v, 1) for k, v in sorted(tc["anual_mm"].items())},
          "terraclimate_media_2016_2024_mm": round(tc_c, 1), "hs_media_2016_2024_mm": round(hs_c, 1),
          "razao_terraclimate": round(r3, 3), "terraclimate_escala_m": tc["escala_m"], "terraclimate_meses": tc["n_meses"]}
    passa = (1.00 <= r1 <= 1.40) and (0.95 <= r3 <= 1.35)
    nota = (0.90 <= r1 <= 1.50) and (0.90 <= r3 <= 1.50)
    c4["resultado"] = "passa" if passa else ("passa com nota" if nota else "investigar")
    rel["4c"] = c4

    # diagnostico: temperatura diaria da bacia (mesma agregacao do P1)
    tc_h = df.assign(dia=ts_d, tc=df["mean"] - 273.15)
    tc_h["cob"] = tc_h["cob"].map(fl.norm_cod)
    gd = tc_h.groupby(["cob", "dia"])["tc"].agg(["min", "max", "mean"]).reset_index()
    gd["w"] = gd["cob"].map(dict(zip(ordem, w)))
    diag = gd.assign(tmed=gd["mean"] * gd["w"], amp=(gd["max"] - gd["min"]) * gd["w"]).groupby("dia")[["tmed", "amp"]].sum()
    rel["diagnostico_temperatura_jg"] = {"tmed_media_C": round(float(diag["tmed"].mean()), 2),
                                         "amplitude_media_C": round(float(diag["amp"].mean()), 2)}

    # informativo: Preto pelo mesmo metodo (PET do h5 V2) e TerraClimate no Preto
    with h5py.File(fl.H5_V2, "r") as f:
        ts_p = np.concatenate([f[f"{s}/timestamps"][:].astype("int64") for s in fl.SPLITS])
        pet_p = np.concatenate([f[f"{s}/pet"][:] for s in fl.SPLITS]).astype(np.float64)
        area_p = f["ottobacia/area_km2"][:].astype(np.float64)
    bacia_p = pet_p @ (area_p / area_p.sum())
    anual_p = anual_por_media(ts_p, bacia_p)
    anual_jg_h = anual_por_media(ts, peth.astype(np.float64) @ w)
    comuns = [a for a in range(2021, 2026)]
    tc_p = terraclimate_anual(fl.GPKG_PRETO, (2021, 2024))
    rel["informativo_preto"] = {
        "preto_anual_mm": {a: round(v, 1) for a, v in anual_p.items()},
        "jg_anual_mm_mesma_conta": {a: round(anual_jg_h[a], 1) for a in comuns},
        "razao_jg_preto_2021_2025": round(float(np.mean([anual_jg_h[a] for a in comuns]) / np.mean([anual_p[a] for a in comuns])), 3),
        "terraclimate_preto_anual_mm": {int(k): round(v, 1) for k, v in sorted(tc_p["anual_mm"].items())},
        "razao_hs_terraclimate_preto_2021_2024": round(float(np.mean([anual_p[a] for a in range(2021, 2025)])
                                                            / np.mean([tc_p["anual_mm"][a] for a in range(2021, 2025)])), 3),
        "razao_hs_terraclimate_jg_2021_2024": round(float(np.mean([anual[a] for a in range(2021, 2025)])
                                                         / np.mean([tc["anual_mm"][a] for a in range(2021, 2025)])), 3),
    }

    # gravacao
    INTER.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(INTER / "pet_horaria.npz", timestamps=ts, pet=peth.astype(np.float32), cobacia=np.array(ordem))
    tab = pd_ord.copy()
    tab.index = tab.index.strftime("%Y-%m-%d")
    tab.index.name = "dia_utc"
    tab.insert(0, "bacia_ponderada", bacia_d.values)
    tab.round(5).to_csv(fl.FORC / "pet_62776800_diaria.csv", encoding="utf-8")
    rel["fim"] = fl.agora()
    fl.grava_json(fl.FORC / "relatorio_f04_etp_jg.json", rel)
    print({k: rel[k] for k in ("4a", "4b", "4c", "diagnostico_temperatura_jg", "informativo_preto")})


if __name__ == "__main__":
    main()
