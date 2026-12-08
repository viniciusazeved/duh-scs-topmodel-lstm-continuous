"""Etapa 1, passo 8: conferencias finais.
(a) leitura do h5 da JG com a mesma logica do AblationDataset do P1 (train.py L80 a L92);
(b) candidata M2 (raster tc_seconds do CABra-H, ADR 0007) contra o P1 no Preto, por ottobacia, e o Tc do CABra-H
    da JG (tt_exut_bm_mean_h da tabela ottobacias_tc) contra o Tc calculado aqui;
(c) distribuicao do erro da reimplementacao da receita do P1 (3a-bis), a partir dos rasters do ArcGIS."""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402

import geopandas as gpd  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from rasterio.warp import Resampling, reproject  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore")
t0 = time.time()
EST = L.JG / "estaticos"
rel: dict = {}

# (a)
with h5py.File(EST / "estaticos_62776800.h5", "r") as f:
    chaves = {k: (f[f"ottobacia/{k}"].shape, str(f[f"ottobacia/{k}"].dtype)) for k in f["ottobacia"].keys()}
    tem_twi = "twi_dist" in f["ottobacia"]
    n = len(f["ottobacia/cn_2022"][:])
    ok = (f["ottobacia/twi_dist"].shape == (n, 20)) and (f["ottobacia/twi_centers"].shape == (20,)) and (f["ottobacia/twi_mean"].shape == (n,))
    soma = f["ottobacia/twi_dist"][()].sum(axis=1)
rel["a_h5"] = {"chaves": chaves, "tem_twi": tem_twi, "formas_ok": bool(ok), "soma_twi_dist_min": float(soma.min()), "soma_twi_dist_max": float(soma.max())}
print("(a)", rel["a_h5"])

# (b) M2 no Preto e Tc do CABra-H na JG
H5_P1 = Path(r"D:\Tese\experimentos\chuva_qc\saida\dataset_58585000_telemqc.h5")
with h5py.File(H5_P1, "r") as f:
    tcb = f["ottobacia/tc_base_h"][()].astype(np.float64)
    ap = f["ottobacia/area_km2"][()].astype(np.float64)
otto = gpd.read_file(Path(r"D:\TTD_SCS_LSTM\data\processed\ottobacias_tc.gpkg")).to_crs("EPSG:31983")
m2, _, tr2, _, _ = L.ler_raster(Path(r"<CABRA_H_ROOT>\data\raw\rasters\tc_seconds_58585000.tif"))
m2 = m2.astype(np.float64)
idx = L.rasterizar_indices(otto, m2.shape, tr2)
med, cont = L.media_zonal(m2, idx, len(otto), np.isfinite(m2) & (m2 > 0))
th = med / 3600
okk = np.isfinite(th)
rel["b_M2_preto"] = {"n": int(okk.sum()), "pearson": float(np.corrcoef(th[okk], tcb[okk])[0, 1]),
                     "razao_media_ponderada": float(np.average(th[okk], weights=ap[okk]) / np.average(tcb[okk], weights=ap[okk])),
                     "media_pond_h": float(np.average(th[okk], weights=ap[okk]))}
print("(b) M2 Preto", rel["b_M2_preto"])
tab = pd.read_parquet(Path(r"<TEMP>\scratchpad\bacia2\cabrah_copia\ottobacias_tc.parquet"))
tab = tab[tab.bacia_mae_codigo.astype(str) == L.COD_JG][["cobacia_merged", "tt_exut_bm_mean_h"]]
tab["cobacia_merged"] = tab.cobacia_merged.astype(str)
est = pd.read_csv(EST / "estaticos_62776800.csv", dtype={"cobacia": str}).merge(tab, left_on="cobacia", right_on="cobacia_merged")
rel["b_cabrah_jg"] = {"n": int(len(est)), "pearson": float(np.corrcoef(est.tt_exut_bm_mean_h, est.tc_base_h)[0, 1]),
                      "media_pond_cabrah_h": float(np.average(est.tt_exut_bm_mean_h, weights=est.area_km2)),
                      "media_pond_aqui_h": float(np.average(est.tc_base_h, weights=est.area_km2))}
print("(b) CABra-H JG", rel["b_cabrah_jg"])

# (c) erro da reimplementacao com os rasters do ArcGIS
GDB = r"<USER_HOME>\Doutorado\Disciplinas\Simulação Hidrológica\Teste_Projeto_Raster\Teste_Projeto_Raster.gdb"


def ler(nm):
    with rasterio.open(f'OpenFileGDB:"{GDB}":{nm}') as s:
        return s.read(1), s.transform


fd, tr = ler("FlowDir_Fil39")
fa, _ = ler("FlowAcc_Flo38")
ws, _ = ler("Watersh_Flo40")
fl, _ = ler("FlowLen_xefd1")
H, W = fd.shape
with rasterio.open(Path(r"D:\Tensor_Hydro\Mapa_TTD_SCS_LSTM\anadem_v1_23K.tif")) as s:
    br = np.full((H, W), np.nan)
    reproject(source=s.read(1).astype(np.float64), destination=br, src_transform=s.transform, src_crs="EPSG:31983", dst_transform=tr,
              dst_crs="EPSG:31983", resampling=Resampling.bilinear, src_nodata=s.nodata, dst_nodata=np.nan)
fa = np.where(fa < 1e30, fa, -1.0).astype(np.float64)
bac = (ws == 1) & (fa >= 0)
T, _ = L.tc_p1(br, fd.astype(np.float64), fa, bac, tr.a, "esri")
d = np.abs(T[bac] - fl[bac])
rel["c_erro_reimplementacao_s"] = {"p50": float(np.median(d)), "p99": float(np.percentile(d, 99)), "p999": float(np.percentile(d, 99.9)),
                                   "max": float(d.max()), "frac_ate_1s": float(np.mean(d <= 1)), "frac_ate_10s": float(np.mean(d <= 10)),
                                   "max_relativo": float(np.max(d / np.maximum(fl[bac], 1)))}
print("(c)", rel["c_erro_reimplementacao_s"], f"{time.time()-t0:.0f}s")
L.salvar_json(EST / "relatorio_j08_conferencias.json", rel)
print("ok")
