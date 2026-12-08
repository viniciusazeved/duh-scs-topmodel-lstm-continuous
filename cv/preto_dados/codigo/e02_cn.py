"""Etapa 1 do Preto, passo 2 (criterios 2a a 2c): CN por unidade, pela regra do j02 da JG (copia em
origem/jg_j02_cn.py): media de CN2.ANA_med do BHAE_CN2022 ponderada pela area recortada das pecas de cada unidade.
No Preto a area e a da peca do P1 em EPSG:31983 (as unidades sao a uniao das pecas do P1, criterio 1d).
O portao (2a) roda a mesma funcao com cada peca como unidade e compara com o cn_2022 do h5 do P1."""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402  (antes de geopandas: corrige o PROJ_LIB)

import geopandas as gpd  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore", category=UserWarning)
t0 = time.time()
EST = L.PRETO / "estaticos"
INS = EST / "insumos"
H5_P1 = L.PRETO / "dataset_58585000_telemqc.h5"
CSV_P1 = Path(r"D:\TTD_SCS_LSTM\data\processed\ottobacias_tc.csv")
rel: dict = {"criterios_sha256": L.sha256(EST / "CRITERIOS_ETAPA1.md"),
             "entradas": {str(p): L.sha256(p) for p in (H5_P1, CSV_P1, INS / "bhae_pecas_58585000.gpkg", EST / "mapa_pecas_unidades_58585000.csv")}}

with h5py.File(H5_P1, "r") as f:
    cn_h5 = f["ottobacia/cn_2022"][()].astype(np.float64)
    area_h5 = f["ottobacia/area_km2"][()].astype(np.float64)
mp = pd.read_csv(EST / "mapa_pecas_unidades_58585000.csv", dtype={"cobacia": str, "cobacia_merged": str})
pc = gpd.read_file(INS / "bhae_pecas_58585000.gpkg")
pc["cobacia"] = pc.cobacia.astype(str)
pecas = mp.merge(pc[["cobacia", "CN2.ANA_med", "nuareacont"]], on="cobacia", how="left")
assert list(pecas.cobacia) == list(mp.cobacia)
pecas["area_peso"] = pecas.area_p1_km2  # area da peca do P1 em EPSG:31983


def cn_por_unidade(df: pd.DataFrame, chave: str) -> pd.DataFrame:
    """Mesma regra do 2b do j02: media de CN2.ANA_med ponderada pela area; peca com CN ausente ou <= 0 sai da media."""
    linhas = []
    for k, g in df.groupby(chave, sort=True):
        v = g["CN2.ANA_med"].astype(float)
        ok = v.notna() & (v > 0)
        cn_a = float(np.average(v[ok], weights=g.area_peso[ok])) if ok.any() else np.nan
        cn_n = float(np.average(v[ok], weights=g.nuareacont[ok].where(g.nuareacont[ok] > 0, 1.0))) if ok.any() else np.nan
        linhas.append({chave: k, "cn_2022": cn_a, "cn_peso_nuareacont": cn_n, "n_pecas": len(g), "n_pecas_cn_valido": int(ok.sum()),
                       "area_km2": float(g.area_peso.sum())})
    return pd.DataFrame(linhas)


# --------------------------------------------------------------------------- 2a) portao nas 245 pecas
csv = pd.read_csv(CSV_P1, dtype={"cobacia": str})
assert list(csv.cobacia) == list(mp.cobacia), "ordem do csv do P1 difere da do h5"
c245 = cn_por_unidade(pecas, "cobacia").set_index("cobacia").loc[mp.cobacia]
d_h5 = np.abs(c245.cn_2022.values - cn_h5)
d_csv = np.abs(csv.cn_ana.values - pecas["CN2.ANA_med"].values)
c2a = {"n": int(len(c245)), "n_sem_bhae": int(pecas["CN2.ANA_med"].isna().sum()), "max_dif_pipeline_vs_h5": float(np.nanmax(d_h5)),
       "max_dif_csv_p1_vs_bhae": float(np.nanmax(d_csv)), "n_pecas_cn_invalido": int((~(pecas["CN2.ANA_med"].notna() & (pecas["CN2.ANA_med"] > 0))).sum())}
c2a["passa"] = bool(c2a["max_dif_pipeline_vs_h5"] <= 0.01 and c2a["max_dif_csv_p1_vs_bhae"] <= 0.01 and c2a["n_sem_bhae"] == 0)
rel["criterio_2a"] = c2a
print("2a", c2a, f"{time.time()-t0:.0f}s")
if not c2a["passa"]:
    L.salvar_json(EST / "relatorio_e02_cn.json", rel)
    raise SystemExit("2a nao passou; investigar antes de seguir")

# --------------------------------------------------------------------------- 2b) 182 unidades
un = gpd.read_file(EST / "ottobacias_58585000.gpkg")
un["cobacia_merged"] = un.cobacia_merged.astype(str)
t = cn_por_unidade(pecas, "cobacia_merged")
t = un[["cobacia_merged", "area_km2"]].rename(columns={"area_km2": "area_unidade_km2"}).merge(t, on="cobacia_merged", how="left")
assert list(t.cobacia_merged) == list(un.cobacia_merged)
sem = t.cn_2022.isna()
if sem.any():
    t.loc[sem, "cn_2022"] = float(np.average(t.cn_2022[~sem], weights=t.area_unidade_km2[~sem]))
w = t.area_unidade_km2.to_numpy()
c2b = {"n_unidades": int(len(t)), "n_sem_cn_valido_preenchidas": int(sem.sum()),
       "cn_media_ponderada_area": float(np.average(t.cn_2022, weights=w)), "cn_media_simples": float(t.cn_2022.mean()),
       "cn_min": float(t.cn_2022.min()), "cn_max": float(t.cn_2022.max()),
       "dif_max_peso_nuareacont": float((t.cn_2022 - t.cn_peso_nuareacont).abs().max()),
       "retencao_S_mm_do_cn_medio": float(25400 / np.average(t.cn_2022, weights=w) - 254),
       "max_dif_area_unidade_vs_soma_pecas_km2": float((t.area_unidade_km2 - t.area_km2).abs().max())}
rel["criterio_2b"] = c2b
print("2b", c2b)

# --------------------------------------------------------------------------- 2c) media da bacia igual a das 245 do h5
m245 = float(np.average(cn_h5, weights=area_h5))
c2c = {"cn_pond_245_h5": m245, "cn_pond_182": c2b["cn_media_ponderada_area"], "dif": c2b["cn_media_ponderada_area"] - m245}
c2c["passa"] = bool(abs(c2c["dif"]) <= 1e-3)
rel["criterio_2c"] = c2c
print("2c", c2c)
t[["cobacia_merged", "area_unidade_km2", "cn_2022", "cn_peso_nuareacont", "n_pecas", "n_pecas_cn_valido"]].to_csv(INS / "cn_58585000.csv", index=False)
rel["passa_todos"] = bool(c2a["passa"] and c2c["passa"])
L.salvar_json(EST / "relatorio_e02_cn.json", rel)
print("passa todos:", rel["passa_todos"])
print("ok", f"{time.time()-t0:.0f}s")
