"""Etapa 1, passo 3b: conferencia formal da receita do P1 (candidata M4, criterios 3a e 3a-bis).
(1) M4 reimplementada (estaticos_lib.tc_p1) com os rasters do proprio ArcGIS do P1: tem de reproduzir o
    tc_seconds.tif (diferenca maxima <= 1 s).
(2) M4 com o roteamento do WhiteboxTools (rasters do CABra-H do 58585000: DEM bruto, pntr, facc), a forma que
    sera aplicada na JG: criterio 3a contra o raster do P1 (pixel) e contra o tc_base_h do h5 (245 ottobacias);
    tambem o tc_manning_h com o lulc do P1, so informativo.
So leitura nas fontes; saida em estaticos/relatorio_j03b_tc_p1_receita.json."""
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
import rasterio  # noqa: E402
from rasterio.warp import Resampling, reproject  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore")
t0 = time.time()
GDB = r"<USER_HOME>\Doutorado\Disciplinas\Simulação Hidrológica\Teste_Projeto_Raster\Teste_Projeto_Raster.gdb"
NB = Path(r"<USER_HOME>\Doutorado\Disciplinas\Simulação Hidrológica\Teste_Projeto_Raster\Modelagem_Inundacoes_bh_Manuel_Moraes.ipynb")
DEM_P1 = Path(r"D:\Tensor_Hydro\Mapa_TTD_SCS_LSTM\anadem_v1_23K.tif")
GOLD = Path(r"D:\TTD_SCS_LSTM\data\raw\rasters\tc_seconds.tif")
H5_P1 = Path(r"D:\Tese\experimentos\chuva_qc\saida\dataset_58585000_telemqc.h5")
GPKG_P1 = Path(r"D:\TTD_SCS_LSTM\data\processed\ottobacias_tc.gpkg")
LULC_P1 = Path(r"D:\Tensor_Hydro\ttd_scs_lstm\data\processed\lulc\lulc_2022.tif")
CAB = Path(r"<CABRA_H_ROOT>\data\interim\tc_base\58585000")
EST = L.JG / "estaticos"
EPSG23 = "EPSG:31983"
rel: dict = {"entradas": {str(p): L.sha256(p) for p in (NB, DEM_P1, GOLD, H5_P1, GPKG_P1, LULC_P1)}}

with h5py.File(H5_P1, "r") as f:
    tcb_h5 = f["ottobacia/tc_base_h"][()].astype(np.float64)
    tcm_h5 = f["ottobacia/tc_manning_h"][()].astype(np.float64)
    area_h5 = f["ottobacia/area_km2"][()].astype(np.float64)
otto = gpd.read_file(GPKG_P1).to_crs(EPSG23)
N = len(otto)
with rasterio.open(GOLD) as s:
    gold = s.read(1).astype(np.float64)
    g_tr = s.transform
gold[gold <= 0] = np.nan


def ler_gdb(n):
    with rasterio.open(f'OpenFileGDB:"{GDB}":{n}') as s:
        return s.read(1), s.transform


# --------------------------------------------------------------------------- (1) rasters do ArcGIS
fd, tr = ler_gdb("FlowDir_Fil39")
fa, _ = ler_gdb("FlowAcc_Flo38")
ws, _ = ler_gdb("Watersh_Flo40")
fl, _ = ler_gdb("FlowLen_xefd1")
H, W = fd.shape
with rasterio.open(DEM_P1) as s:
    bruto = np.full((H, W), np.nan, dtype=np.float64)
    reproject(source=s.read(1).astype(np.float64), destination=bruto, src_transform=s.transform, src_crs=EPSG23,
              dst_transform=tr, dst_crs=EPSG23, resampling=Resampling.bilinear, src_nodata=s.nodata, dst_nodata=np.nan)
fa = np.where(fa < 1e30, fa, -1.0).astype(np.float64)
bac = (ws == 1) & (fa >= 0)
T1, info1 = L.tc_p1(bruto, fd.astype(np.float64), fa, bac, tr.a, "esri")
ok = bac & (fl < 1e30)
d = np.abs(T1[ok] - fl[ok])
rel["criterio_3a_bis"] = {"info": info1, "max_abs_s": float(d.max()), "media_abs_s": float(d.mean()),
                          "pearson": float(np.corrcoef(T1[ok], fl[ok])[0, 1]), "passa": bool(d.max() <= 1.0)}
print("(1) reimplementacao com os rasters do ArcGIS:", rel["criterio_3a_bis"], f"{time.time()-t0:.0f}s")
del fd, fa, ws, fl, bruto, T1


# --------------------------------------------------------------------------- (2) roteamento do WhiteboxTools (CABra-H)
def zonal_h(arr_s, transform):
    idx = L.rasterizar_indices(otto, arr_s.shape, transform)
    med, cont = L.media_zonal(arr_s, idx, N, np.isfinite(arr_s) & (arr_s > 0))
    return med / 3600.0, cont


dem_c, _, c_tr, _, c_dnd = L.ler_raster(CAB / "58585000_dem.tif")
pn_c, _, _, _, _ = L.ler_raster(CAB / "pntr.tif")
fa_c, _, _, _, fa_nd = L.ler_raster(CAB / "facc.tif")
print("rasters CABra-H lidos", dem_c.shape, f"{time.time()-t0:.0f}s")
dem_c = dem_c.astype(np.float64)
if c_dnd is not None:
    dem_c[dem_c == c_dnd] = np.nan
fa_c = fa_c.astype(np.float64)
valido = np.isfinite(dem_c) & np.isfinite(fa_c) & (fa_c != fa_nd) & (fa_c > 0)
pol = gpd.read_file(Path(r"<TEMP>\scratchpad\bacia2\cabrah_copia\bacias_anadem_424.gpkg"))
pol["codigo"] = pol.codigo.astype(str).str.zfill(8)
pol = pol[pol.codigo == "58585000"].to_crs(EPSG23)
dentro = L.rasterizar_indices(pol, dem_c.shape, c_tr) >= 0
fa_in = np.where(dentro & valido, fa_c, -1)
ex = np.unravel_index(np.argmax(fa_in), fa_in.shape)
bacia = L.bacia_d8(pn_c.astype(np.float64), valido, ex, fa_c, "wbt")
print("bacia D8", int(bacia.sum()), f"{bacia.sum()*abs(c_tr.a*c_tr.e)/1e6:.1f} km2", f"{time.time()-t0:.0f}s")
T2, info2 = L.tc_p1(dem_c, pn_c.astype(np.float64), fa_c - 1.0, bacia, abs(c_tr.a), "wbt")
print("(2) info", info2, f"{time.time()-t0:.0f}s")
g2 = np.zeros(T2.shape, dtype=np.float32)
reproject(source=np.nan_to_num(gold, nan=0).astype(np.float32), destination=g2, src_transform=g_tr, src_crs=EPSG23, dst_transform=c_tr,
          dst_crs=EPSG23, resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
okp = np.isfinite(T2) & (T2 > 0) & (g2 > 0)
pix = {"n": int(okp.sum()), "pearson": float(np.corrcoef(T2[okp], g2[okp])[0, 1]), "razao_medias": float(T2[okp].mean() / g2[okp].mean()),
       "media_h": float(T2[okp].mean() / 3600), "media_p1_h": float(g2[okp].mean() / 3600)}
th, cont = zonal_h(T2, c_tr)
okk = np.isfinite(th)
ott = {"n": int(okk.sum()), "pearson": float(np.corrcoef(th[okk], tcb_h5[okk])[0, 1]),
       "razao_media_ponderada": float(np.average(th[okk], weights=area_h5[okk]) / np.average(tcb_h5[okk], weights=area_h5[okk])),
       "dif_rel_mediana": float(np.median(np.abs(th[okk] - tcb_h5[okk]) / tcb_h5[okk])),
       "media_pond_h": float(np.average(th[okk], weights=area_h5[okk])), "n_sem_celula": int((cont == 0).sum())}
# Manning com o lulc do P1 (informativo)
lu, _, lu_tr, _, _ = L.ler_raster(LULC_P1)
lu2 = np.zeros(T2.shape, dtype=np.uint8)
reproject(source=lu, destination=lu2, src_transform=lu_tr, src_crs=EPSG23, dst_transform=c_tr, dst_crs=EPSG23,
          resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
tm, _ = zonal_h(T2 * L.fator_manning(lu2), c_tr)
okm = np.isfinite(tm)
man = {"pearson": float(np.corrcoef(tm[okm], tcm_h5[okm])[0, 1]),
       "razao_media_ponderada": float(np.average(tm[okm], weights=area_h5[okm]) / np.average(tcm_h5[okm], weights=area_h5[okm]))}
passa = bool(pix["pearson"] >= 0.95 and 0.95 <= pix["razao_medias"] <= 1.05 and ott["pearson"] >= 0.98 and 0.95 <= ott["razao_media_ponderada"] <= 1.05)
rel["criterio_3a_M4_wbt"] = {"info": info2, "pixel": pix, "ottobacia": ott, "manning_informativo": man, "passa": passa,
                             "bacia_d8_celulas": int(bacia.sum()), "celulas_poligono_fora_da_bacia_d8": int((dentro & ~bacia).sum())}
print("(2)", rel["criterio_3a_M4_wbt"], f"{time.time()-t0:.0f}s")
L.salvar_json(EST / "relatorio_j03b_tc_p1_receita.json", rel)
print("ok", f"{time.time()-t0:.0f}s")
