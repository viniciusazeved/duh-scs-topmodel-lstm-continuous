"""Etapa 1, passo 2: CN por ottobacia. Primeiro a conferencia 2a no Preto (fonte do cn_2022 do P1), depois a JG
(criterio 2b): media de CN2.ANA_med ponderada pela area recortada (EPSG:31982) das pecas originais."""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import geopandas as gpd
import h5py
import numpy as np
import pandas as pd
import pyogrio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore", category=UserWarning)
t0 = time.time()
H5_P1 = Path(r"D:\Tese\experimentos\chuva_qc\saida\dataset_58585000_telemqc.h5")
CSV_P1 = Path(r"D:\TTD_SCS_LSTM\data\processed\ottobacias_tc.csv")
GPKG_P1 = Path(r"D:\TTD_SCS_LSTM\data\processed\ottobacias_tc.gpkg")
BHAE = Path(r"D:\Tensor_Hydro\Mapa_TTD_SCS_LSTM\BHAE_CN2022.gpkg")
EST = L.JG / "estaticos"
INS = L.JG / "insumos"
rel: dict = {"entradas": {str(p): L.sha256(p) for p in (H5_P1, CSV_P1, GPKG_P1)}}

# --------------------------------------------------------------------------- 2a) Preto
with h5py.File(H5_P1, "r") as f:
    cn_h5 = f["ottobacia/cn_2022"][()].astype(np.float64)
    area_h5 = f["ottobacia/area_km2"][()].astype(np.float64)
csv = pd.read_csv(CSV_P1, dtype={"cobacia": str})
gp = gpd.read_file(GPKG_P1)
print("csv", csv.shape, "gpkg", gp.shape, list(gp.columns))
ordem_ok = len(csv) == len(cn_h5) and np.allclose(csv.area_km2.values, area_h5, atol=1e-4)
print("ordem csv == h5 (area):", ordem_ok, "max|darea|", np.abs(csv.area_km2.values - area_h5).max())
# BHAE das mesmas cobacias
bb = tuple(gp.to_crs(4674).total_bounds)
bh = pyogrio.read_dataframe(BHAE, bbox=bb, columns=["cobacia", "CN2.ANA_med", "CN2.Glo_med", "nuareacont"], read_geometry=False)
bh["cobacia"] = bh.cobacia.astype(str)
m = csv.merge(bh, on="cobacia", how="left")
d_h5_csv = np.abs(cn_h5 - csv.cn_ana.values)
d_csv_bhae = np.abs(m["cn_ana"].values - m["CN2.ANA_med"].values)
c2a = {"n": int(len(csv)), "ordem_csv_igual_h5": bool(ordem_ok), "max_dif_h5_csv": float(np.nanmax(d_h5_csv)),
       "n_cobacia_sem_bhae": int(m["CN2.ANA_med"].isna().sum()), "max_dif_csv_bhae_ANA_med": float(np.nanmax(d_csv_bhae)),
       "max_dif_csv_bhae_Glo_med": float(np.nanmax(np.abs(m["cn_global"].values - m["CN2.Glo_med"].values)))}
c2a["passa"] = bool(c2a["max_dif_h5_csv"] <= 0.01 and c2a["max_dif_csv_bhae_ANA_med"] <= 0.01 and c2a["n_cobacia_sem_bhae"] == 0)
w = area_h5 / area_h5.sum()
c2a["cn_media_ponderada_area_preto"] = float((cn_h5 * w).sum())
c2a["cn_media_simples_preto"] = float(cn_h5.mean())
rel["criterio_2a"] = c2a
print("2a", c2a, f"{time.time()-t0:.0f}s")
if not c2a["passa"]:
    L.salvar_json(EST / "relatorio_j02_cn.json", rel)
    raise SystemExit("2a nao passou; investigar antes de seguir")

# --------------------------------------------------------------------------- 2b) JG
pecas = gpd.read_file(INS / "bhae_pecas_62776800.gpkg")
pecas["cobacia"] = pecas.cobacia.astype(str)
pecas["area_31982"] = pecas.to_crs(31982).area / 1e6
ot = gpd.read_file(EST / "ottobacias_62776800.gpkg")
cn = pecas["CN2.ANA_med"].astype(float)
ok = cn.notna() & (cn > 0)
rel["pecas_cn_invalido"] = int((~ok).sum())
linhas = []
for cm, g in pecas.groupby("cobacia_merged"):
    v = g["CN2.ANA_med"].astype(float)
    k = v.notna() & (v > 0)
    cn_a = float(np.average(v[k], weights=g.area_31982[k])) if k.any() else np.nan
    cn_n = float(np.average(v[k], weights=g.nuareacont[k].where(g.nuareacont[k] > 0, 1.0))) if k.any() else np.nan
    linhas.append({"cobacia_merged": cm, "cn_2022": cn_a, "cn_peso_nuareacont": cn_n, "n_pecas": len(g), "n_pecas_cn_valido": int(k.sum())})
t = pd.DataFrame(linhas)
t = ot[["cobacia_merged", "area_km2_31982"]].merge(t, on="cobacia_merged", how="left")
sem = t.cn_2022.isna()
cn_bacia = float(np.average(t.cn_2022[~sem], weights=t.area_km2_31982[~sem]))
t.loc[sem, "cn_2022"] = cn_bacia
rel["criterio_2b"] = {"n_unidades": int(len(t)), "n_sem_cn_valido_preenchidas": int(sem.sum()),
                      "cn_media_ponderada_area": float(np.average(t.cn_2022, weights=t.area_km2_31982)),
                      "cn_media_simples": float(t.cn_2022.mean()), "cn_min": float(t.cn_2022.min()), "cn_max": float(t.cn_2022.max()),
                      "dif_max_peso_nuareacont": float((t.cn_2022 - t.cn_peso_nuareacont).abs().max()),
                      "retencao_S_mm_do_cn_medio": float(25400 / np.average(t.cn_2022, weights=t.area_km2_31982) - 254)}
print("2b", rel["criterio_2b"])
t.to_csv(INS / "cn_62776800.csv", index=False)
L.salvar_json(EST / "relatorio_j02_cn.json", rel)
print("ok", f"{time.time()-t0:.0f}s")
