"""Etapa 1, passo 4: rasters de relevo da JG pela rota dos rasters do TWI do P1 (criterio 4d): DEM ANADEM do
CABra-H (62776800_dem.tif, 30 m, EPSG:31983) recortado pelo poligono, e WhiteboxTools fill_depressions,
d8_pointer, slope (percent) e d8_flow_accumulation (cells), com os padroes, como o preparar_terreno do P1.
Tambem a bacia D8 do exutorio, a posicao do exutorio contra a estacao da ANA e o tamanho do preenchimento,
com a mesma conta no Preto (rasters do P1) para comparacao."""
from __future__ import annotations

import shutil
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from rasterio.mask import mask as rio_mask  # noqa: E402
from pyproj import Transformer  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore", category=UserWarning)
t0 = time.time()
DEM_G = Path(r"<CABRA_H_ROOT>\data\interim\tc_base\62776800\62776800_dem.tif")
INS = L.JG / "insumos"
TRAB = L.JG / "trabalho" / "jg_rota_p1"
TRAB.mkdir(parents=True, exist_ok=True)
EST = L.JG / "estaticos"
EST_ANA = (-48.4917, -21.8494)  # inventario da ANA (lon, lat), portao_JG/dados/inventario
rel: dict = {}

# 1) copia do DEM
dem_c = INS / "62776800_dem_cabrah.tif"
if not dem_c.exists():
    shutil.copy2(DEM_G, dem_c)
rel["dem"] = {"origem": str(DEM_G), "sha256_origem": L.sha256(DEM_G), "copia": str(dem_c), "sha256_copia": L.sha256(dem_c)}
with rasterio.open(dem_c) as s:
    prof = s.profile.copy()
    print("DEM", s.crs, s.res, s.shape, s.nodata, s.bounds)
    rel["dem"].update({"crs": str(s.crs), "res": list(s.res), "shape": list(s.shape), "nodata": s.nodata, "bounds": list(s.bounds)})
    b = s.bounds
# CRS real: compara o centro dos limites com o poligono em 31982 e 31983
pol = gpd.read_file(INS / "poligono_62776800_anadem.gpkg")
for epsg in (31982, 31983):
    pb = pol.to_crs(epsg).total_bounds
    d = abs((pb[0] + pb[2]) / 2 - (b.left + b.right) / 2) + abs((pb[1] + pb[3]) / 2 - (b.bottom + b.top) / 2)
    rel["dem"][f"dist_centro_poligono_epsg{epsg}_m"] = float(d)
print("distancias de centro:", {k: v for k, v in rel["dem"].items() if k.startswith("dist")})
CRS = "EPSG:31983"
assert rel["dem"]["dist_centro_poligono_epsg31983_m"] < 1000, "DEM nao esta em 31983"

# 2) recorte pelo poligono (nodata fora), como o dem.tif do P1
with rasterio.open(dem_c) as s:
    arr, tr = rio_mask(s, list(pol.to_crs(CRS).geometry), crop=True, nodata=s.nodata if s.nodata is not None else -9999.0, filled=True)
    p2 = s.profile.copy()
nd = p2["nodata"] if p2["nodata"] is not None else -9999.0
p2.update(height=arr.shape[1], width=arr.shape[2], transform=tr, nodata=nd, crs=rasterio.crs.CRS.from_string(CRS), compress="deflate", tiled=False)
p2.pop("blockxsize", None)
p2.pop("blockysize", None)
dem_rec = TRAB / "dem_recortado.tif"
with rasterio.open(dem_rec, "w", **p2) as d:
    d.write(arr)
v = arr[0][arr[0] != nd]
rel["dem_recortado"] = {"celulas": int(v.size), "area_km2": float(v.size * 900 / 1e6), "min": float(v.min()), "max": float(v.max())}
print("DEM recortado", rel["dem_recortado"], f"{time.time()-t0:.0f}s")

# 3) WhiteboxTools, rota do P1
r = L.terreno_rota_p1(dem_rec, TRAB)
print("WBT ok", f"{time.time()-t0:.0f}s")
dem, _, dtr, _, dnd = L.ler_raster(dem_rec)
fil, _, _, _, fnd = L.ler_raster(r["dem_filled"])
sl, _, _, _, snd = L.ler_raster(r["slope"])
fa, _, _, _, and_ = L.ler_raster(r["flow_accumulation"])
pn, _, _, _, pnd = L.ler_raster(r["d8_pointer"])
val = (dem != dnd) & np.isfinite(dem)
dif = np.where(val, fil.astype(np.float64) - dem, np.nan)
rel["wbt"] = {"nodata": {"filled": fnd, "slope": snd, "facc": and_, "pntr": pnd},
              "preenchimento": {"frac_celulas_mais_0_1m": float(np.nanmean(dif > 0.1)), "frac_celulas_mais_1m": float(np.nanmean(dif > 1)),
                                "max_m": float(np.nanmax(dif)), "min_dem": float(dem[val].min()), "min_filled": float(fil[val].min())},
              "slope_percent": {"min": float(sl[val].min()), "p50": float(np.median(sl[val])), "max": float(sl[val].max()),
                                "frac_zero": float(np.mean(sl[val] == 0))},
              "facc_max": float(fa[val].max())}
print("WBT stats", rel["wbt"])

# 4) exutorio e bacia D8
fa_v = np.where(val, fa, -1)
orc = np.unravel_index(np.argmax(fa_v), fa_v.shape)
x, y = rasterio.transform.xy(dtr, orc[0], orc[1])
lon, lat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(x, y)
xe, ye = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(*EST_ANA)
rel["exutorio"] = {"linha_coluna": [int(orc[0]), int(orc[1])], "lon": lon, "lat": lat, "facc_celulas": float(fa_v[orc]),
                   "area_drenagem_d8_km2": float(fa_v[orc] * 900 / 1e6), "dist_estacao_ana_m": float(np.hypot(x - xe, y - ye))}
print("exutorio", rel["exutorio"])
L.salvar_json(EST / "relatorio_j04_terreno_jg.json", rel)

# 5) mesma conta de preenchimento no Preto (rasters do P1), so para comparar
dem_p1, _, _, _, ndp = L.ler_raster(Path(r"D:\TTD_SCS_LSTM\data\raw\rasters\dem.tif"))
fil_p1, _, _, _, ndf = L.ler_raster(Path(r"D:\TopModel_HUD_LSTM\data\raw\dem_filled.tif"))
vp = (dem_p1 != ndp) & (fil_p1 != ndf)
dp = fil_p1[vp].astype(np.float64) - dem_p1[vp]
rel["preto_p1_preenchimento"] = {"frac_celulas_mais_0_1m": float(np.mean(dp > 0.1)), "frac_celulas_mais_1m": float(np.mean(dp > 1)),
                                 "frac_celulas_mais_10m": float(np.mean(dp > 10)), "max_m": float(dp.max()),
                                 "min_dem": float(dem_p1[vp].min()), "min_filled": float(fil_p1[vp].min())}
print("Preto P1 preenchimento", rel["preto_p1_preenchimento"])
L.salvar_json(EST / "relatorio_j04_terreno_jg.json", rel)
print("ok", f"{time.time()-t0:.0f}s")
