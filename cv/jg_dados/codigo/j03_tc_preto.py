"""Etapa 1, passo 3: identificacao do metodo de Tc do P1 no Preto (criterios 3a, 3b e 3c), antes de qualquer
calculo de Tc na JG. So leitura nas fontes; intermediarios em jg_dados/trabalho/preto."""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402  (antes de rasterio: corrige o PROJ_LIB)

import geopandas as gpd  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from rasterio.warp import Resampling, reproject  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore", category=UserWarning)
t0 = time.time()
H5_P1 = Path(r"D:\Tese\experimentos\chuva_qc\saida\dataset_58585000_telemqc.h5")
GPKG_P1 = Path(r"D:\TTD_SCS_LSTM\data\processed\ottobacias_tc.gpkg")
GOLD = Path(r"D:\TTD_SCS_LSTM\data\raw\rasters\tc_seconds.tif")
LULC_P1 = Path(r"D:\Tensor_Hydro\ttd_scs_lstm\data\processed\lulc\lulc_2022.tif")
TCM_P1 = Path(r"D:\Tensor_Hydro\ttd_scs_lstm\data\processed\tc\tc_manning_2022.tif")
RAW = Path(r"D:\TopModel_HUD_LSTM\data\raw")
CAB = Path(r"<CABRA_H_ROOT>\data\interim\tc_base\58585000")
CAB_TC = Path(r"<CABRA_H_ROOT>\data\raw\rasters\tc_seconds_58585000.tif")
POL424 = L.JG / "insumos" / "bacias_anadem_424_copia.gpkg"
SCR424 = Path(r"<TEMP>\scratchpad\bacia2\cabrah_copia\bacias_anadem_424.gpkg")
TRAB = L.JG / "trabalho" / "preto"
TRAB.mkdir(parents=True, exist_ok=True)
EST = L.JG / "estaticos"
EPSG23 = "EPSG:31983"
rel: dict = {"entradas": {}}
for p in (H5_P1, GPKG_P1, GOLD, LULC_P1, TCM_P1, RAW / "dem_filled.tif", RAW / "slope.tif", RAW / "flow_accumulation.tif"):
    rel["entradas"][str(p)] = L.sha256(p)

with h5py.File(H5_P1, "r") as f:
    tcb_h5 = f["ottobacia/tc_base_h"][()].astype(np.float64)
    tcm_h5 = f["ottobacia/tc_manning_h"][()].astype(np.float64)
    area_h5 = f["ottobacia/area_km2"][()].astype(np.float64)
otto = gpd.read_file(GPKG_P1)
print("ottobacias P1", len(otto), otto.crs)
otto = otto.to_crs(EPSG23)
assert np.allclose(otto.area_km2.values, area_h5, atol=1e-4)
N = len(otto)


def comp_otto(tc_h: np.ndarray, ref: np.ndarray, nome: str) -> dict:
    ok = np.isfinite(tc_h) & np.isfinite(ref)
    r = float(np.corrcoef(tc_h[ok], ref[ok])[0, 1])
    wr = float(np.average(tc_h[ok], weights=area_h5[ok]) / np.average(ref[ok], weights=area_h5[ok]))
    rel_d = np.abs(tc_h[ok] - ref[ok]) / ref[ok]
    out = {"n_validas": int(ok.sum()), "pearson": r, "razao_media_ponderada": wr, "dif_rel_mediana": float(np.median(rel_d)),
           "dif_rel_p90": float(np.percentile(rel_d, 90)), "media_pond_h": float(np.average(tc_h[ok], weights=area_h5[ok]))}
    print(f"   [{nome}] por ottobacia: {out}")
    return out


def zonal_h(arr_s: np.ndarray, transform, todas=False) -> tuple[np.ndarray, np.ndarray]:
    idx = L.rasterizar_indices(otto, arr_s.shape, transform)
    med, cont = L.media_zonal(arr_s, idx, N, np.isfinite(arr_s) & (arr_s > 0))
    return med / 3600.0, cont


def comp_pixel(a: np.ndarray, a_tr, a_crs, nome: str) -> dict:
    """Compara com o raster do P1 reprojetado (vizinho) para a grade de a, dentro do suporte comum."""
    g = np.zeros(a.shape, dtype=np.float32)
    reproject(source=gold, destination=g, src_transform=g_tr, src_crs=EPSG23, dst_transform=a_tr, dst_crs=a_crs,
              resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
    ok = np.isfinite(a) & (a > 0) & (g > 0)
    x, y = a[ok].astype(np.float64), g[ok].astype(np.float64)
    out = {"n_pixels": int(ok.sum()), "pearson": float(np.corrcoef(x, y)[0, 1]), "razao_medias": float(x.mean() / y.mean()),
           "media_h": float(x.mean() / 3600), "media_p1_h": float(y.mean() / 3600), "max_h": float(x.max() / 3600)}
    print(f"   [{nome}] por pixel: {out}")
    return out


# --------------------------------------------------------------------------- raster do P1
gold, g_prof, g_tr, g_crs, g_nd = L.ler_raster(GOLD)
gold = gold.astype(np.float64)
gold[(gold == 0) | ~np.isfinite(gold)] = np.nan

# 3b) agregacao
tc_gold_h, cont_gold = zonal_h(gold, g_tr)
c3b = comp_otto(tc_gold_h, tcb_h5, "3b raster do P1, centro da celula")
c3b["n_ottobacias_sem_celula"] = int((cont_gold == 0).sum())
c3b["passa"] = bool(c3b["dif_rel_mediana"] <= 0.01 and c3b["pearson"] >= 0.999)
rel["criterio_3b"] = c3b

# 3c) Manning com o lulc do P1
lu, lu_prof, lu_tr, lu_crs, _ = L.ler_raster(LULC_P1)
lu_g = np.zeros(gold.shape, dtype=np.uint8)
reproject(source=lu, destination=lu_g, src_transform=lu_tr, src_crs=EPSG23, dst_transform=g_tr, dst_crs=EPSG23,
          resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
tcm_r = gold * L.fator_manning(lu_g)
tcm_p1r, _, _, _, _ = L.ler_raster(TCM_P1)
okm = np.isfinite(tcm_r) & (tcm_p1r > 0)
rel["manning_raster_vs_p1"] = {"n": int(okm.sum()), "max_dif_rel": float(np.nanmax(np.abs(tcm_r[okm] - tcm_p1r[okm]) / tcm_p1r[okm])),
                               "frac_iguais_1e-4": float(np.mean(np.abs(tcm_r[okm] - tcm_p1r[okm]) / tcm_p1r[okm] < 1e-4))}
print("   Manning raster x tc_manning_2022.tif do P1:", rel["manning_raster_vs_p1"])
tcm_h, _ = zonal_h(tcm_r, g_tr)
c3c = comp_otto(tcm_h, tcm_h5, "3c Manning, lulc do P1")
c3c["passa"] = bool(c3c["dif_rel_mediana"] <= 0.01)
rel["criterio_3c"] = c3c
print(f"3b/3c feitos {time.time()-t0:.0f}s")

# --------------------------------------------------------------------------- 3a) candidatas
rel["candidatas"] = {}

# M1 com os rasters do P1 (D:\TopModel_HUD_LSTM\data\raw)
w = L.wbt(TRAB)
p1_pntr = TRAB / "p1_d8_pointer.tif"
if not p1_pntr.exists():
    import shutil
    shutil.copy2(RAW / "dem_filled.tif", TRAB / "p1_dem_filled.tif")
    rc = w.d8_pointer("p1_dem_filled.tif", p1_pntr.name)
    assert rc == 0
sl, sl_prof, sl_tr, _, sl_nd = L.ler_raster(RAW / "slope.tif")
fa, _, _, _, fa_nd = L.ler_raster(RAW / "flow_accumulation.tif")
sl = sl.astype(np.float64)
fa = fa.astype(np.float64)
val = np.isfinite(sl) & (sl != sl_nd) & np.isfinite(fa) & (fa != fa_nd) & (fa > 0)
sl_graus = np.degrees(np.arctan(sl / 100.0))  # o raster do P1 esta em porcentagem
prof = dict(sl_prof)
prof["crs"] = rasterio.crs.CRS.from_string(EPSG23)
for nome, slope_in in (("M1_p1rasters", sl_graus), ("M1_p1rasters_termo_em_graus", None)):
    if slope_in is None:
        # variante: termo de area com a declividade em graus (como se o ArcGIS usasse graus direto)
        def vel_graus(s_g, f_c, v):
            at = np.zeros(s_g.shape, dtype=np.float32)
            at[v] = np.sqrt(np.clip(s_g[v], 0.01, None)) * np.sqrt(f_c[v])
            m = np.mean(at[v])
            vel = np.zeros(s_g.shape, dtype=np.float32)
            vel[v] = np.clip(L.V_BASE * (at[v] ** L.B_EXP) / (m ** L.B_EXP), L.V_MIN, L.V_MAX)
            return vel
        orig = L.velocidade_m1
        L.velocidade_m1 = vel_graus
        tc = L.tc_m1(p1_pntr, sl_graus, fa, val, prof, TRAB, nome)
        L.velocidade_m1 = orig
    else:
        tc = L.tc_m1(p1_pntr, slope_in, fa, val, prof, TRAB, nome)
    print(nome, f"{time.time()-t0:.0f}s")
    th, cont = zonal_h(tc, sl_tr)
    rel["candidatas"][nome] = {"pixel": comp_pixel(tc, sl_tr, EPSG23, nome), "ottobacia": comp_otto(th, tcb_h5, nome),
                               "n_ottobacias_sem_celula": int((cont == 0).sum())}

# rasters do CABra-H para o 58585000
pol = gpd.read_file(SCR424)
pol["codigo"] = pol.codigo.astype(str).str.zfill(8)
pol = pol[pol.codigo == "58585000"].to_crs(EPSG23)
print("poligono CABra-H do 58585000:", len(pol), f"{pol.area.sum()/1e6:.1f} km2")
c_pntr, c_prof, c_tr, c_crs, c_pnd = L.ler_raster(CAB / "pntr.tif")
c_sl, _, _, _, c_snd = L.ler_raster(CAB / "slope.tif")
c_fa, _, _, _, c_fnd = L.ler_raster(CAB / "facc.tif")
print("CABra-H rasters lidos", c_pntr.shape, c_crs, f"{time.time()-t0:.0f}s")
c_sl = c_sl.astype(np.float64)
c_fa = c_fa.astype(np.float64)
dentro = L.rasterizar_indices(pol, c_pntr.shape, c_tr) >= 0
fa_in = np.where(dentro & np.isfinite(c_fa) & (c_fa != c_fnd), c_fa, -1)
out_rc = np.unravel_index(np.argmax(fa_in), fa_in.shape)
# bacia D8 do exutorio (descendente de acumulacao: o vizinho de jusante sempre vem antes)
OFF = {1: (-1, 1), 2: (0, 1), 4: (1, 1), 8: (1, 0), 16: (1, -1), 32: (0, -1), 64: (-1, -1), 128: (-1, 0)}
H, W = c_pntr.shape
pn = c_pntr.astype(np.int64)
jus = np.full(H * W, -1, dtype=np.int64)
rr, cc = np.indices((H, W))
for code, (dy, dx) in OFF.items():
    m = pn == code
    ny, nx = rr[m] + dy, cc[m] + dx
    ok = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
    flat = (rr[m] * W + cc[m])[ok]
    jus[flat] = (ny[ok] * W + nx[ok])
valido_c = np.isfinite(c_fa) & (c_fa != c_fnd) & (c_fa > 0) & np.isfinite(c_sl) & (c_sl != c_snd)
ordem = np.argsort(-np.where(valido_c, c_fa, -1).ravel(), kind="stable")
ordem = ordem[valido_c.ravel()[ordem]]
ws = np.zeros(H * W, dtype=bool)
o_flat = out_rc[0] * W + out_rc[1]
ws[o_flat] = True
jl = jus.tolist()
wl = ws.tolist()
for i in ordem.tolist():
    j = jl[i]
    if j >= 0 and wl[j]:
        wl[i] = True
ws = np.array(wl, dtype=bool).reshape(H, W)
rel["cabrah_58585000_bacia_d8"] = {"celulas": int(ws.sum()), "area_km2": float(ws.sum() * abs(c_tr.a * c_tr.e) / 1e6),
                                   "celulas_poligono": int(dentro.sum()), "frac_poligono_fora_da_bacia_d8": float((dentro & ~ws).sum() / dentro.sum())}
print("bacia D8 CABra-H", rel["cabrah_58585000_bacia_d8"], f"{time.time()-t0:.0f}s")
pm = np.where(ws, c_pntr, 0).astype(np.float32)
pprof = dict(c_prof)
pprof.update(dtype="float32", nodata=-32768.0, crs=rasterio.crs.CRS.from_string(EPSG23), compress="deflate")
pm[~ws] = -32768.0
pm_path = TRAB / "cabrah_pntr_bacia.tif"
with rasterio.open(pm_path, "w", **pprof) as d:
    d.write(pm, 1)
cprof = dict(c_prof)
cprof["crs"] = rasterio.crs.CRS.from_string(EPSG23)
tc = L.tc_m1(pm_path, c_sl, c_fa, ws, cprof, TRAB, "M1_cabrah")
th, cont = zonal_h(tc, c_tr)
rel["candidatas"]["M1_cabrah"] = {"pixel": comp_pixel(tc, c_tr, EPSG23, "M1_cabrah"), "ottobacia": comp_otto(th, tcb_h5, "M1_cabrah"),
                                  "n_ottobacias_sem_celula": int((cont == 0).sum())}

# M3: sem termo de area, V_m 10,75, sem limite (inversao do CABra-H)
s_tan = np.clip(np.tan(np.deg2rad(c_sl)), 1e-4, None)
sb = np.sqrt(s_tan)
vel3 = np.zeros(c_sl.shape, dtype=np.float32)
vel3[ws] = 10.75 * sb[ws] / sb[ws].mean()
peso = np.full(c_sl.shape, -9999.0, dtype=np.float32)
peso[ws] = 1.0 / vel3[ws]
pp = dict(cprof)
pp.update(dtype="float32", nodata=-9999.0, count=1)
with rasterio.open(TRAB / "M3_peso.tif", "w", **pp) as d:
    d.write(peso, 1)
rc = L.wbt(TRAB).downslope_flowpath_length(d8_pntr=str(pm_path), output="M3.tif", weights="M3_peso.tif")
with rasterio.open(TRAB / "M3.tif") as s:
    tc3 = s.read(1).astype(np.float64)
tc3[~ws] = np.nan
th3, _ = zonal_h(tc3, c_tr)
rel["candidatas"]["M3_cabrah_inversao"] = {"pixel": comp_pixel(tc3, c_tr, EPSG23, "M3"), "ottobacia": comp_otto(th3, tcb_h5, "M3")}

# M2: raster do CABra-H (ADR 0007)
m2, m2_prof, m2_tr, _, _ = L.ler_raster(CAB_TC)
m2 = m2.astype(np.float64)
m2[m2 <= 0] = np.nan
th2_, _ = zonal_h(m2, m2_tr)
rel["candidatas"]["M2_cabrah_adr0007"] = {"pixel": comp_pixel(m2, m2_tr, EPSG23, "M2"), "ottobacia": comp_otto(th2_, tcb_h5, "M2")}

# veredito 3a
ver = {}
for k, v in rel["candidatas"].items():
    p, o = v["pixel"], v["ottobacia"]
    ver[k] = bool(p["pearson"] >= 0.95 and 0.95 <= p["razao_medias"] <= 1.05 and o["pearson"] >= 0.98 and 0.95 <= o["razao_media_ponderada"] <= 1.05)
rel["criterio_3a"] = {"passa_por_candidata": ver, "melhor_pearson_ottobacia": max(rel["candidatas"], key=lambda k: rel["candidatas"][k]["ottobacia"]["pearson"])}
print("3a", rel["criterio_3a"])
L.salvar_json(EST / "relatorio_j03_tc_preto.json", rel)
print("ok", f"{time.time()-t0:.0f}s")
