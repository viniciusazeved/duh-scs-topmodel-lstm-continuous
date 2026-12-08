"""Etapa 1, passo 5: Tc da JG pela receita do P1 (candidata M4, criterio 3d) com o roteamento do WhiteboxTools
dos rasters do CABra-H do 62776800 (o mesmo com que M4 passou no 3a no Preto), e Tc com Manning pelo MapBiomas
Colecao 9 de 2022 (GEE, projeto <GEE_PROJECT>), com as classes e os coeficientes do P1."""
from __future__ import annotations

import shutil
import sys
import time
import urllib.request
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from rasterio.features import rasterize  # noqa: E402
from rasterio.warp import Resampling, reproject  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore")
t0 = time.time()
CAB = Path(r"<CABRA_H_ROOT>\data\interim\tc_base\62776800")
INS = L.JG / "insumos"
EST = L.JG / "estaticos"
TRAB = L.JG / "trabalho" / "jg_tc"
TRAB.mkdir(parents=True, exist_ok=True)
CRS = "EPSG:31983"
ASSET = "projects/mapbiomas-public/assets/brazil/lulc/collection9/mapbiomas_collection90_integration_v1"
rel: dict = {"entradas": {}}

# 1) copias dos rasters do CABra-H (o DEM ja foi copiado no j04)
for n in ("pntr.tif", "facc.tif"):
    dst = INS / f"62776800_{n.replace('.tif', '')}_cabrah.tif"
    if not dst.exists():
        shutil.copy2(CAB / n, dst)
    rel["entradas"][n] = {"origem": str(CAB / n), "sha256_origem": L.sha256(CAB / n), "copia": str(dst), "sha256_copia": L.sha256(dst)}
dem_p = INS / "62776800_dem_cabrah.tif"
rel["entradas"]["dem"] = {"copia": str(dem_p), "sha256": L.sha256(dem_p)}
dem, prof, tr, _, dnd = L.ler_raster(dem_p)
pn, _, tr2, _, _ = L.ler_raster(INS / "62776800_pntr_cabrah.tif")
fa, _, tr3, _, fand = L.ler_raster(INS / "62776800_facc_cabrah.tif")
assert tr == tr2 == tr3 and dem.shape == pn.shape == fa.shape, "grades diferentes"
dem = dem.astype(np.float64)
dem[dem == dnd] = np.nan
fa = fa.astype(np.float64)
valido = np.isfinite(dem) & np.isfinite(fa) & (fa != fand) & (fa > 0)
pol = gpd.read_file(INS / "poligono_62776800_anadem.gpkg").to_crs(CRS)
dentro = L.rasterizar_indices(pol, dem.shape, tr) >= 0
ex = np.unravel_index(np.argmax(np.where(dentro & valido, fa, -1)), fa.shape)
bacia = L.bacia_d8(pn.astype(np.float64), valido, ex, fa, "wbt")
x, y = rasterio.transform.xy(tr, ex[0], ex[1])
rel["bacia_d8"] = {"exutorio_xy_31983": [x, y], "celulas": int(bacia.sum()), "area_km2": float(bacia.sum() * 900 / 1e6),
                   "celulas_poligono": int(dentro.sum()), "frac_poligono_fora_da_bacia_d8": float((dentro & ~bacia).sum() / dentro.sum()),
                   "frac_bacia_d8_fora_do_poligono": float((bacia & ~dentro).sum() / bacia.sum()), "cota_exutorio_m": float(dem[ex])}
print("bacia D8", rel["bacia_d8"], f"{time.time()-t0:.0f}s")

# 2) Tc base
T, info = L.tc_p1(dem, pn.astype(np.float64), fa - 1.0, bacia, abs(tr.a), "wbt")
rel["tc_base_raster"] = {**info, "media_h": float(np.nanmean(T[bacia]) / 3600), "max_h": float(np.nanmax(T[bacia]) / 3600),
                         "p50_h": float(np.nanmedian(T[bacia]) / 3600)}
print("Tc base", rel["tc_base_raster"], f"{time.time()-t0:.0f}s")
pr = dict(prof)
pr.update(dtype="float32", nodata=0.0, count=1, compress="deflate", crs=rasterio.crs.CRS.from_string(CRS))
with rasterio.open(TRAB / "tc_base_62776800.tif", "w", **pr) as d:
    d.write(np.where(bacia, T, 0).astype(np.float32), 1)

# 3) LULC MapBiomas C9 2022 pelo GEE (como download_lulc_mapbiomas.py do P1: bbox + 500 m, 30 m, EPSG:31983)
lulc_bruto = INS / "lulc_mapbiomas_c9_2022_62776800.tif"
if not lulc_bruto.exists():
    import ee
    ee.Initialize(project="<GEE_PROJECT>")
    b = pol.to_crs(4326).total_bounds
    buf = 500 / 111000
    region = ee.Geometry.Rectangle([b[0] - buf, b[1] - buf, b[2] + buf, b[3] + buf])
    img = ee.Image(ASSET).select("classification_2022").clip(region)
    url = img.getDownloadURL({"scale": 30, "crs": CRS, "region": region, "format": "GEO_TIFF"})
    tmp = INS / "lulc_tmp.tif"
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(lulc_bruto)
rel["lulc"] = {"asset": ASSET, "banda": "classification_2022", "arquivo": str(lulc_bruto), "sha256": L.sha256(lulc_bruto)}
lu, lu_prof, lu_tr, lu_crs, lu_nd = L.ler_raster(lulc_bruto)
print("LULC", lu.shape, lu_crs, lu_nd, "classes", np.unique(lu)[:30], f"{time.time()-t0:.0f}s")
lu7 = L.reclassificar_p1(lu)
lu7g = np.zeros(dem.shape, dtype=np.uint8)
reproject(source=lu7, destination=lu7g, src_transform=lu_tr, src_crs=lu_crs, dst_transform=tr, dst_crs=CRS,
          resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
cl, ct = np.unique(lu7g[bacia], return_counts=True)
rel["lulc"]["fracoes_7_classes_na_bacia"] = {int(c): float(n / bacia.sum()) for c, n in zip(cl, ct)}
codigos_sem_classe = sorted(set(np.unique(lu[lu > 0]).tolist()) - set(L.RECLASS_P1))
rel["lulc"]["codigos_mapbiomas_sem_classe_no_p1"] = codigos_sem_classe
print("frações", rel["lulc"]["fracoes_7_classes_na_bacia"], "codigos sem classe:", codigos_sem_classe)
fat = L.fator_manning(lu7g)
TM = T * fat
rel["tc_manning_raster"] = {"media_h": float(np.nanmean(TM[bacia]) / 3600), "fator_medio": float(fat[bacia].mean())}
with rasterio.open(TRAB / "tc_manning_2022_62776800.tif", "w", **pr) as d:
    d.write(np.where(bacia, TM, 0).astype(np.float32), 1)
lp = dict(pr)
lp.update(dtype="uint8", nodata=0)
with rasterio.open(TRAB / "lulc7_2022_62776800.tif", "w", **lp) as d:
    d.write(lu7g, 1)

# 4) media por ottobacia (centro da celula; sem celula -> all_touched so para ela)
ot = gpd.read_file(EST / "ottobacias_62776800.gpkg").sort_values("cobacia_merged").reset_index(drop=True)
otp = ot.to_crs(CRS)
N = len(otp)
idx = L.rasterizar_indices(otp, dem.shape, tr)
vb = np.isfinite(T) & (T > 0)
mb, cb = L.media_zonal(T, idx, N, vb)
mm, cm = L.media_zonal(TM, idx, N, vb)
sem = np.where(cb == 0)[0]
fallback = []
for k in sem:
    m1 = rasterize([(otp.geometry.iloc[k], 1)], out_shape=dem.shape, transform=tr, fill=0, all_touched=True, dtype=np.uint8).astype(bool) & vb
    mb[k], mm[k], cb[k] = T[m1].mean() if m1.any() else np.nan, TM[m1].mean() if m1.any() else np.nan, int(m1.sum())
    fallback.append({"cobacia_merged": ot.cobacia_merged.iloc[k], "area_km2": float(ot.area_km2_31982.iloc[k]), "celulas_all_touched": int(m1.sum())})
tab = pd.DataFrame({"cobacia_merged": ot.cobacia_merged, "area_km2": ot.area_km2_31982, "tc_base_h": mb / 3600, "tc_manning_h": mm / 3600,
                    "n_celulas": cb})
tab["tc_factor"] = tab.tc_manning_h / tab.tc_base_h
# celulas do poligono fora da bacia D8 por ottobacia (informativo)
fora = np.bincount(idx[(idx >= 0) & ~bacia], minlength=N)
tab["frac_celulas_fora_bacia_d8"] = fora / np.maximum(np.bincount(idx[idx >= 0], minlength=N), 1)
w = tab.area_km2
rel["por_ottobacia"] = {"n": N, "sem_centro_de_celula_all_touched": fallback, "n_nan": int(tab.tc_base_h.isna().sum()),
                        "tc_base_h": {"media_pond": float(np.average(tab.tc_base_h, weights=w)), "min": float(tab.tc_base_h.min()),
                                      "mediana": float(tab.tc_base_h.median()), "max": float(tab.tc_base_h.max())},
                        "tc_manning_h": {"media_pond": float(np.average(tab.tc_manning_h, weights=w)), "min": float(tab.tc_manning_h.min()),
                                         "mediana": float(tab.tc_manning_h.median()), "max": float(tab.tc_manning_h.max())},
                        "tc_factor": {"min": float(tab.tc_factor.min()), "mediana": float(tab.tc_factor.median()), "max": float(tab.tc_factor.max())},
                        "max_frac_celulas_fora_bacia_d8": float(tab.frac_celulas_fora_bacia_d8.max())}
print("por ottobacia", rel["por_ottobacia"])
tab.to_csv(INS / "tc_62776800.csv", index=False)
L.salvar_json(EST / "relatorio_j05_tc_jg.json", rel)
print("ok", f"{time.time()-t0:.0f}s")
