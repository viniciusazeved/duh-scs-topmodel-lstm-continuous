"""Etapa 1 do Preto, passo 3 (criterios 3a a 3e): Tc base e Tc com Manning pela implementacao da JG.
(3a) Portao: a receita do P1 (tc_p1) com o roteamento D8 do WhiteboxTools dos rasters do CABra-H do 58585000 e as
     mesmas entradas do j03b da JG (copia em origem/jg_j03b_tc_p1_receita.py; esta parte repete o bloco (2) dele,
     linha a linha) tem de reproduzir os numeros do relatorio_j03b nas 245 pecas do P1.
(3b) Conferencia da agregacao: o raster do P1 agregado nas 245 pecas reproduz o tc_base_h do h5 (como o 3b do j03).
(3c) Manning com o MapBiomas Colecao 9 de 2022 baixado pelo GEE (como o j05, copia em origem/jg_j05_tc_jg.py).
(3d) Agregacao nas 182 unidades (centro da celula; sem centro, all_touched; sem celula valida, a mais proxima).
(3e) Cauda do Tc no Preto e na JG.
So leitura nas fontes; rasters de trabalho em estaticos/trabalho; tabelas em estaticos/insumos."""
from __future__ import annotations

import json
import sys
import time
import urllib.request
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402  (antes de rasterio: corrige o PROJ_LIB)

import geopandas as gpd  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from rasterio.features import rasterize  # noqa: E402
from rasterio.warp import Resampling, reproject  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore")
t0 = time.time()
EST = L.PRETO / "estaticos"
INS = EST / "insumos"
TRAB = EST / "trabalho"
TRAB.mkdir(parents=True, exist_ok=True)
EPSG23 = "EPSG:31983"
GOLD = Path(r"D:\TTD_SCS_LSTM\data\raw\rasters\tc_seconds.tif")
H5_P1 = L.PRETO / "dataset_58585000_telemqc.h5"
GPKG_P1 = Path(r"D:\TTD_SCS_LSTM\data\processed\ottobacias_tc.gpkg")
LULC_P1 = Path(r"D:\Tensor_Hydro\ttd_scs_lstm\data\processed\lulc\lulc_2022.tif")
REL_J03B = L.RAIZ / "jg_dados" / "estaticos" / "relatorio_j03b_tc_p1_receita.json"
JG_CSV = L.RAIZ / "jg_dados" / "estaticos" / "estaticos_62776800.csv"
JG_TCB = L.RAIZ / "jg_dados" / "trabalho" / "jg_tc" / "tc_base_62776800.tif"
JG_TCM = L.RAIZ / "jg_dados" / "trabalho" / "jg_tc" / "tc_manning_2022_62776800.tif"
ASSET = "projects/mapbiomas-public/assets/brazil/lulc/collection9/mapbiomas_collection90_integration_v1"
DEM_P, PNTR_P, FACC_P = INS / "58585000_dem_cabrah.tif", INS / "58585000_pntr_cabrah.tif", INS / "58585000_facc_cabrah.tif"
POL = INS / "poligono_58585000_anadem.gpkg"
rel: dict = {"criterios_sha256": L.sha256(EST / "CRITERIOS_ETAPA1.md"),
             "entradas": {str(p): L.sha256(p) for p in (GOLD, H5_P1, GPKG_P1, LULC_P1, REL_J03B, DEM_P, PNTR_P, FACC_P, POL)}}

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


def zonal_h(arr_s, transform):
    idx = L.rasterizar_indices(otto, arr_s.shape, transform)
    med, cont = L.media_zonal(arr_s, idx, N, np.isfinite(arr_s) & (arr_s > 0))
    return med / 3600.0, cont


# =========================================================================== 3a) portao: bloco (2) do j03b
dem_c, prof_c, c_tr, _, c_dnd = L.ler_raster(DEM_P)
pn_c, _, tr2, _, _ = L.ler_raster(PNTR_P)
fa_c, _, tr3, _, fa_nd = L.ler_raster(FACC_P)
assert c_tr == tr2 == tr3 and dem_c.shape == pn_c.shape == fa_c.shape, "grades diferentes"
print("rasters CABra-H lidos", dem_c.shape, f"{time.time()-t0:.0f}s")
dem_c = dem_c.astype(np.float64)
if c_dnd is not None:
    dem_c[dem_c == c_dnd] = np.nan
fa_c = fa_c.astype(np.float64)
valido = np.isfinite(dem_c) & np.isfinite(fa_c) & (fa_c != fa_nd) & (fa_c > 0)
pol = gpd.read_file(POL).to_crs(EPSG23)
dentro = L.rasterizar_indices(pol, dem_c.shape, c_tr) >= 0
fa_in = np.where(dentro & valido, fa_c, -1)
ex = np.unravel_index(np.argmax(fa_in), fa_in.shape)
bacia = L.bacia_d8(pn_c.astype(np.float64), valido, ex, fa_c, "wbt")
print("bacia D8", int(bacia.sum()), f"{bacia.sum()*abs(c_tr.a*c_tr.e)/1e6:.1f} km2", f"{time.time()-t0:.0f}s")
T2, info2 = L.tc_p1(dem_c, pn_c.astype(np.float64), fa_c - 1.0, bacia, abs(c_tr.a), "wbt")
print("info", info2, f"{time.time()-t0:.0f}s")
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
lu_p1, _, lu_p1_tr, _, _ = L.ler_raster(LULC_P1)
lu2 = np.zeros(T2.shape, dtype=np.uint8)
reproject(source=lu_p1, destination=lu2, src_transform=lu_p1_tr, src_crs=EPSG23, dst_transform=c_tr, dst_crs=EPSG23,
          resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
tm_p1, _ = zonal_h(T2 * L.fator_manning(lu2), c_tr)
okm = np.isfinite(tm_p1)
man = {"pearson": float(np.corrcoef(tm_p1[okm], tcm_h5[okm])[0, 1]),
       "razao_media_ponderada": float(np.average(tm_p1[okm], weights=area_h5[okm]) / np.average(tcm_h5[okm], weights=area_h5[okm]))}
limiares = bool(pix["pearson"] >= 0.95 and 0.95 <= pix["razao_medias"] <= 1.05 and ott["pearson"] >= 0.98 and 0.95 <= ott["razao_media_ponderada"] <= 1.05)
aqui = {"info": info2, "pixel": pix, "ottobacia": ott, "manning_informativo": man, "bacia_d8_celulas": int(bacia.sum()),
        "celulas_poligono_fora_da_bacia_d8": int((dentro & ~bacia).sum())}
ref = json.loads(REL_J03B.read_text(encoding="utf-8"))["criterio_3a_M4_wbt"]


def plano(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(plano(v, f"{pre}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{pre}{k}"] = float(v)
    return out


pa, pr_ = plano(aqui), plano({k: ref[k] for k in aqui})
dif = {k: abs(pa[k] - pr_[k]) for k in pr_}
nomeados = ["ottobacia.n", "ottobacia.pearson", "ottobacia.razao_media_ponderada", "pixel.n", "pixel.pearson", "pixel.razao_medias", "info.media_termo_area"]
c3a = {"aqui": aqui, "dif_abs_contra_j03b": dif, "max_dif_abs_todos": float(max(dif.values())),
       "reproduz_numeros_nomeados_1e-9": bool(all(dif[k] <= 1e-9 for k in nomeados)), "passa_limiares_3a": limiares,
       "manning_p1_reproduz_1e-9": bool(dif["manning_informativo.pearson"] <= 1e-9 and dif["manning_informativo.razao_media_ponderada"] <= 1e-9)}
c3a["passa"] = bool(c3a["reproduz_numeros_nomeados_1e-9"] and limiares)
rel["criterio_3a"] = c3a
print("3a", {k: v for k, v in c3a.items() if k != "aqui"}, f"{time.time()-t0:.0f}s")
print("   ottobacia", ott, "| pixel", pix)
if not c3a["passa"]:
    L.salvar_json(EST / "relatorio_e03_tc.json", rel)
    raise SystemExit("3a nao reproduziu; investigar antes de aplicar as 182")

# =========================================================================== 3b) agregacao com o raster do P1
tg_h, cg = zonal_h(gold, g_tr)
okg = np.isfinite(tg_h)
c3b = {"n_validas": int(okg.sum()), "n_sem_celula": int((cg == 0).sum()), "pearson": float(np.corrcoef(tg_h[okg], tcb_h5[okg])[0, 1]),
       "dif_rel_mediana": float(np.median(np.abs(tg_h[okg] - tcb_h5[okg]) / tcb_h5[okg])),
       "razao_media_ponderada": float(np.average(tg_h[okg], weights=area_h5[okg]) / np.average(tcb_h5[okg], weights=area_h5[okg]))}
c3b["passa"] = bool(c3b["dif_rel_mediana"] <= 0.01 and c3b["pearson"] >= 0.999)
rel["criterio_3b"] = c3b
print("3b", c3b)

# =========================================================================== 3c) Manning (MapBiomas C9 2022 pelo GEE, como o j05)
lulc_bruto = INS / "lulc_mapbiomas_c9_2022_58585000.tif"
if not lulc_bruto.exists():
    try:
        import ee
        ee.Initialize(project="<GEE_PROJECT>")
    except Exception as e:  # noqa: BLE001
        rel["gee_erro"] = repr(e)
        L.salvar_json(EST / "relatorio_e03_tc.json", rel)
        raise SystemExit(f"GEE nao autenticou ({e!r}); parte do Manning parada, relatar ao Vinicius")
    b = pol.to_crs(4326).total_bounds
    buf = 500 / 111000
    region = ee.Geometry.Rectangle([b[0] - buf, b[1] - buf, b[2] + buf, b[3] + buf])
    img = ee.Image(ASSET).select("classification_2022").clip(region)
    url = img.getDownloadURL({"scale": 30, "crs": EPSG23, "region": region, "format": "GEO_TIFF"})
    tmp = INS / "lulc_tmp.tif"
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(lulc_bruto)
rel["lulc"] = {"asset": ASSET, "banda": "classification_2022", "arquivo": str(lulc_bruto), "sha256": L.sha256(lulc_bruto)}
lu, lu_prof, lu_tr, lu_crs, lu_nd = L.ler_raster(lulc_bruto)
print("LULC", lu.shape, lu_crs, lu_nd, "classes", np.unique(lu)[:40], f"{time.time()-t0:.0f}s")
lu7 = L.reclassificar_p1(lu)
lu7g = np.zeros(dem_c.shape, dtype=np.uint8)
reproject(source=lu7, destination=lu7g, src_transform=lu_tr, src_crs=lu_crs, dst_transform=c_tr, dst_crs=EPSG23,
          resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
cl, ct = np.unique(lu7g[bacia], return_counts=True)
rel["lulc"]["fracoes_7_classes_na_bacia"] = {int(c): float(n / bacia.sum()) for c, n in zip(cl, ct)}
cl1, ct1 = np.unique(lu2[bacia], return_counts=True)
rel["lulc"]["fracoes_7_classes_na_bacia_lulc_p1"] = {int(c): float(n / bacia.sum()) for c, n in zip(cl1, ct1)}
rel["lulc"]["codigos_mapbiomas_sem_classe_no_p1"] = sorted(set(np.unique(lu[lu > 0]).tolist()) - set(L.RECLASS_P1))
fat = L.fator_manning(lu7g)
fat_p1 = L.fator_manning(lu2)
rel["lulc"]["concordancia_classe_vs_lulc_p1_na_bacia"] = float(np.mean(lu7g[bacia] == lu2[bacia]))
rel["lulc"]["concordancia_fator_vs_lulc_p1_na_bacia"] = float(np.mean(np.abs(fat[bacia] - fat_p1[bacia]) < 1e-6))
print("lulc", rel["lulc"])
TM = T2 * fat
tm_g, _ = zonal_h(TM, c_tr)
okg2 = np.isfinite(tm_g)
c3c = {"i_lulc_p1": {**man, "reproduz_j03b_1e-9": c3a["manning_p1_reproduz_1e-9"]},
       "ii_mapbiomas_gee": {"n": int(okg2.sum()), "pearson": float(np.corrcoef(tm_g[okg2], tcm_h5[okg2])[0, 1]),
                            "razao_media_ponderada": float(np.average(tm_g[okg2], weights=area_h5[okg2]) / np.average(tcm_h5[okg2], weights=area_h5[okg2])),
                            "dif_rel_mediana": float(np.median(np.abs(tm_g[okg2] - tcm_h5[okg2]) / tcm_h5[okg2])),
                            "max_dif_rel_vs_lulc_p1": float(np.nanmax(np.abs(tm_g - tm_p1) / tm_p1))},
       "iii_concordancia_classe": rel["lulc"]["concordancia_classe_vs_lulc_p1_na_bacia"]}
c3c["passa"] = bool(c3c["ii_mapbiomas_gee"]["pearson"] >= 0.98 and 0.95 <= c3c["ii_mapbiomas_gee"]["razao_media_ponderada"] <= 1.05)
if not c3c["passa"]:
    # Investigado em explora/x04 (registro de 02:28 no CRITERIOS_ETAPA1.md): o MapBiomas baixado e o mesmo dado do P1
    # (100% de concordancia); a diferenca vem das celulas que o lulc_2022.tif do P1 mascarou (classe 0) e dos restos de
    # borda minusculos. Sem mudar limiar nem fonte, segue com o MapBiomas baixado e grava o 3c com passa = false.
    c3c["investigacao"] = "explora/x04_lulc.py e x04_saida.txt; CRITERIOS_ETAPA1.md, registro de 2026-11-22 02:28"
rel["criterio_3c"] = c3c
print("3c", c3c, f"{time.time()-t0:.0f}s")

# rasters de trabalho (como o j05)
pr = dict(prof_c)
pr.update(dtype="float32", nodata=0.0, count=1, compress="deflate", crs=rasterio.crs.CRS.from_string(EPSG23))
with rasterio.open(TRAB / "tc_base_58585000.tif", "w", **pr) as d:
    d.write(np.where(bacia, np.nan_to_num(T2, nan=0.0), 0).astype(np.float32), 1)
with rasterio.open(TRAB / "tc_manning_2022_58585000.tif", "w", **pr) as d:
    d.write(np.where(bacia, np.nan_to_num(TM, nan=0.0), 0).astype(np.float32), 1)
lp = dict(pr)
lp.update(dtype="uint8", nodata=0)
with rasterio.open(TRAB / "lulc7_2022_58585000.tif", "w", **lp) as d:
    d.write(lu7g, 1)


# =========================================================================== 3d) agregacao nas unidades
def agrega(gdf: gpd.GeoDataFrame, rotulo: str) -> tuple[pd.DataFrame, list]:
    gp = gdf.to_crs(EPSG23).reset_index(drop=True)
    n = len(gp)
    idx = L.rasterizar_indices(gp, dem_c.shape, c_tr)
    vb = np.isfinite(T2) & (T2 > 0)
    mb, cb = L.media_zonal(T2, idx, n, vb)
    mm, _ = L.media_zonal(TM, idx, n, vb)
    fb = []
    for k in np.where(cb == 0)[0]:
        m1 = rasterize([(gp.geometry.iloc[k], 1)], out_shape=dem_c.shape, transform=c_tr, fill=0, all_touched=True, dtype=np.uint8).astype(bool) & vb
        if m1.any():
            mb[k], mm[k], cb[k], regra = T2[m1].mean(), TM[m1].mean(), int(m1.sum()), "all_touched"
        else:
            rp = gp.geometry.iloc[k].representative_point()
            r0, c0 = rasterio.transform.rowcol(c_tr, rp.x, rp.y)
            rr, cc = np.nonzero(vb)
            j = int(np.argmin((rr - r0) ** 2 + (cc - c0) ** 2))
            mb[k], mm[k], cb[k], regra = T2[rr[j], cc[j]], TM[rr[j], cc[j]], 1, "celula_mais_proxima"
        fb.append({"posicao": int(k), "regra": regra, "celulas": int(cb[k]), "area_km2": float(gp.geometry.iloc[k].area / 1e6)})
    fora = np.bincount(idx[(idx >= 0) & ~bacia], minlength=n)
    tot = np.bincount(idx[idx >= 0], minlength=n)
    tab = pd.DataFrame({"tc_base_h": mb / 3600, "tc_manning_h": mm / 3600, "n_celulas": cb,
                        "frac_celulas_fora_bacia_d8": fora / np.maximum(tot, 1)})
    tab["tc_factor"] = tab.tc_manning_h / tab.tc_base_h
    print(f"[{rotulo}] sem centro de celula valida: {fb}")
    return tab, fb


un = gpd.read_file(EST / "ottobacias_58585000.gpkg")
un["cobacia_merged"] = un.cobacia_merged.astype(str)
assert list(un.cobacia_merged) == sorted(un.cobacia_merged), "unidades fora da ordem crescente"
t182, fb182 = agrega(un, "182 unidades")
t182.insert(0, "area_km2", un.area_km2.values)
t182.insert(0, "cobacia_merged", un.cobacia_merged.values)
t245, fb245 = agrega(otto, "245 pecas")
t245.insert(0, "area_km2", area_h5)
t245.insert(0, "cobacia", otto.cobacia.astype(str).values)
t245["tc_base_h_h5"] = tcb_h5
t245["tc_manning_h_h5"] = tcm_h5
for c in ("tc_base_h", "tc_manning_h"):
    assert t182[c].notna().all(), f"NaN em {c}"
t182.to_csv(INS / "tc_58585000.csv", index=False)
t245.to_csv(INS / "tc_245_pecas_58585000.csv", index=False)
# consistencia: unidade contra a media das pecas ponderada pela area (as pecas sao as do P1)
mp = pd.read_csv(EST / "mapa_pecas_unidades_58585000.csv", dtype={"cobacia": str, "cobacia_merged": str})
mp = mp.merge(t245[["cobacia", "tc_base_h", "tc_manning_h"]], on="cobacia")
mp["wb"] = mp.tc_base_h * mp.area_p1_km2
mp["wm"] = mp.tc_manning_h * mp.area_p1_km2
gs = mp.groupby("cobacia_merged")[["wb", "wm", "area_p1_km2"]].sum().loc[t182.cobacia_merged]
agg = pd.DataFrame({"tcb": (gs.wb / gs.area_p1_km2).values, "tcm": (gs.wm / gs.area_p1_km2).values})
w = t182.area_km2.to_numpy()
rel["criterio_3d"] = {"n": int(len(t182)), "sem_centro_de_celula": fb182, "sem_centro_de_celula_245": fb245,
                      "tc_base_h": {"media_pond": float(np.average(t182.tc_base_h, weights=w)), "min": float(t182.tc_base_h.min()),
                                    "mediana": float(t182.tc_base_h.median()), "max": float(t182.tc_base_h.max())},
                      "tc_manning_h": {"media_pond": float(np.average(t182.tc_manning_h, weights=w)), "min": float(t182.tc_manning_h.min()),
                                       "mediana": float(t182.tc_manning_h.median()), "max": float(t182.tc_manning_h.max())},
                      "tc_factor": {"min": float(t182.tc_factor.min()), "mediana": float(t182.tc_factor.median()), "max": float(t182.tc_factor.max())},
                      "max_frac_celulas_fora_bacia_d8": float(t182.frac_celulas_fora_bacia_d8.max()),
                      "unidade_vs_media_das_pecas_ponderada_area": {
                          "tc_base_max_dif_rel": float(np.max(np.abs(t182.tc_base_h.values - agg.tcb.values) / agg.tcb.values)),
                          "tc_base_mediana_dif_rel": float(np.median(np.abs(t182.tc_base_h.values - agg.tcb.values) / agg.tcb.values)),
                          "tc_manning_max_dif_rel": float(np.max(np.abs(t182.tc_manning_h.values - agg.tcm.values) / agg.tcm.values))},
                      "media_pond_245_aqui_h": float(np.average(t245.tc_base_h, weights=area_h5)),
                      "media_pond_245_h5_h": float(np.average(tcb_h5, weights=area_h5)),
                      "media_pond_manning_245_h5_h": float(np.average(tcm_h5, weights=area_h5))}
print("3d", rel["criterio_3d"], f"{time.time()-t0:.0f}s")


# =========================================================================== 3e) cauda
def cauda(tc_u: np.ndarray, area: np.ndarray, pix_h: np.ndarray) -> dict:
    o = np.argsort(tc_u, kind="stable")
    cw = np.cumsum(area[o]) / area.sum()
    p95w = float(tc_u[o][np.searchsorted(cw, 0.95)])
    return {"max_unidade_h": float(tc_u.max()), "p95_unidade_simples_h": float(np.percentile(tc_u, 95)), "p95_unidade_ponderado_area_h": p95w,
            "frac_area_unidades_acima_48h": float(area[tc_u > 48].sum() / area.sum()), "n_unidades_acima_48h": int((tc_u > 48).sum()),
            "max_pixel_h": float(pix_h.max()), "p95_pixel_h": float(np.percentile(pix_h, 95)), "frac_celulas_acima_48h": float(np.mean(pix_h > 48)),
            "n_unidades": int(len(tc_u))}


TCM_P1 = Path(r"D:\Tensor_Hydro\ttd_scs_lstm\data\processed\tc\tc_manning_2022.tif")
rel["entradas"][str(TCM_P1)] = L.sha256(TCM_P1)
for p in (JG_CSV, JG_TCB, JG_TCM):
    rel["entradas"][str(p)] = L.sha256(p)
vb_ = np.isfinite(T2) & (T2 > 0) & bacia
jg = pd.read_csv(JG_CSV, dtype={"cobacia": str})
with rasterio.open(JG_TCB) as s:
    jb = s.read(1).astype(np.float64)
with rasterio.open(JG_TCM) as s:
    jm = s.read(1).astype(np.float64)
with rasterio.open(TCM_P1) as s:
    pm = s.read(1).astype(np.float64)
pm = pm[np.isfinite(pm) & (pm > 0)]
rel["criterio_3e"] = {
    "definicoes": "por unidade: maximo, percentil 95 simples (numpy, linear) e ponderado por area (menor valor com area acumulada >= 95%), fracao da area "
                  "das unidades com Tc > 48 h; por pixel: celulas com Tc > 0 (no Preto novo, as da bacia D8)",
    "preto_182_tc_base": cauda(t182.tc_base_h.to_numpy(), w, T2[vb_] / 3600),
    "preto_182_tc_manning": cauda(t182.tc_manning_h.to_numpy(), w, TM[vb_] / 3600),
    "preto_245_h5_p1_tc_base": cauda(tcb_h5, area_h5, gold[np.isfinite(gold)] / 3600),
    "preto_245_h5_p1_tc_manning": cauda(tcm_h5, area_h5, pm / 3600),
    "jg_137_tc_base": cauda(jg.tc_base_h.to_numpy(), jg.area_km2.to_numpy(), jb[jb > 0] / 3600),
    "jg_137_tc_manning": cauda(jg.tc_manning_h.to_numpy(), jg.area_km2.to_numpy(), jm[jm > 0] / 3600)}
for k, v in rel["criterio_3e"].items():
    print("3e", k, v)
rel["passa_todos"] = bool(c3a["passa"] and c3b["passa"] and c3c["passa"])
L.salvar_json(EST / "relatorio_e03_tc.json", rel)
print("passa todos:", rel["passa_todos"])
print("ok", f"{time.time()-t0:.0f}s")
