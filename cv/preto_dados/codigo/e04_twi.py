"""Etapa 1 do Preto, passo 4 (criterios 4a a 4d): TWI pelo twi.py do P1 copiado sem edicao (origem/01_twi.py), pela
twi_por_ottobacia da biblioteca (a mesma chamada do j07 da JG, copia em origem/jg_j07_monta.py), com os rasters do
CABra-H do 58585000 (slope em graus, facc em celulas), 20 classes fixas de -5 a 25 e tan beta minima de 1e-3.
(4b) Portao: nas 245 pecas do P1, igual ao alternativas/twi_attrs_58585000_rasters_cabrah_wangliu.npz.
(4c, 4d) 182 unidades: npz no formato do P1, cobertura, piso de declividade e classes ocupadas (como o twi_bacia do j06)."""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402  (antes de geopandas: corrige o PROJ_LIB)

import geopandas as gpd  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore")
t0 = time.time()
EST = L.PRETO / "estaticos"
INS = EST / "insumos"
SLOPE = INS / "58585000_slope_graus_cabrah.tif"
FACC = INS / "58585000_facc_cabrah.tif"
GPKG_TWI = Path(r"D:\TopModel_HUD_LSTM\data\processed\ottobacias.gpkg")
ALT = L.PRETO / "alternativas" / "twi_attrs_58585000_rasters_cabrah_wangliu.npz"
CENTROS, BINS = L.CENTROS_TWI, L.BINS_TWI
rel: dict = {"criterios_sha256": L.sha256(EST / "CRITERIOS_ETAPA1.md"),
             "entradas": {str(p): L.sha256(p) for p in (SLOPE, FACC, GPKG_TWI, ALT, L.ORIGEM / "01_twi.py", EST / "ottobacias_58585000.gpkg")}}

# TWI por celula (o mesmo raster que a twi_por_ottobacia calcula por dentro) e declividade, para as estatisticas
twi_mod = L.twi_p1()
tw_r, prof = twi_mod.compute_twi_raster(slope_path=SLOPE, flow_acc_path=FACC, cell_size_m=30.0, slope_unit="degrees")
with rasterio.open(SLOPE) as s:
    tanb = np.tan(np.deg2rad(s.read(1).astype(np.float64)))
val = np.isfinite(tw_r)


def estatisticas(gdf: gpd.GeoDataFrame, out: dict, area_km2: np.ndarray) -> dict:
    """Como o 'est' do twi_bacia do j06: cobertura, piso, ocupacao das classes e TWI medio (celulas pelo centro)."""
    op = gdf.to_crs(L.crs_real(prof["crs"])).reset_index(drop=True)
    idx = L.rasterizar_indices(op, tw_r.shape, prof["transform"])
    m = (idx >= 0) & val
    n_cel = np.bincount(idx[m], minlength=len(op))
    fora = np.bincount(idx[m & ((tw_r < -5) | (tw_r > 25))], minlength=len(op))
    n_piso = np.bincount(idx[m & (tanb <= 1e-3)], minlength=len(op))
    ocup = np.bincount(np.clip(np.digitize(tw_r[m], BINS) - 1, 0, 19), minlength=20) / m.sum()
    tm = out["twi_mean"].astype(np.float64)
    return {"n_unidades": int(len(op)), "sem_centro_de_celula_all_touched": [int(k) for k in np.where(n_cel == 0)[0]],
            "celulas_validas_nas_unidades": int(m.sum()), "frac_fora_de_menos5_a_25": float(fora.sum() / max(m.sum(), 1)),
            "max_frac_fora_por_unidade": float(np.max(fora / np.maximum(n_cel, 1))),
            "frac_no_piso_tanb_1e-3": float(n_piso.sum() / max(m.sum(), 1)),
            "max_frac_no_piso_por_unidade": float(np.max(n_piso / np.maximum(n_cel, 1))),
            "frac_area_no_piso_ponderada": float(np.average(n_piso / np.maximum(n_cel, 1), weights=area_km2)),
            "twi_celula": {"min": float(np.nanmin(tw_r[m])), "p01": float(np.nanpercentile(tw_r[m], 1)), "p50": float(np.nanpercentile(tw_r[m], 50)),
                           "p99": float(np.nanpercentile(tw_r[m], 99)), "max": float(np.nanmax(tw_r[m])), "media": float(np.nanmean(tw_r[m]))},
            "ocupacao_classes_celulas": [float(x) for x in ocup],
            "classes_ocupadas_centros": [float(c) for c, f in zip(CENTROS, ocup) if f > 0],
            "n_classes_ocupadas": int((ocup > 0).sum()),
            "twi_mean_unidade": {"media_simples": float(tm.mean()), "media_pond_area": float(np.average(tm, weights=area_km2)),
                                 "min": float(tm.min()), "max": float(tm.max())}}


# --------------------------------------------------------------------------- 4b) portao nas 245 pecas
otp = gpd.read_file(GPKG_TWI)
pc, nc_p, piso_p, fora_p = L.twi_por_ottobacia(SLOPE, FACC, "degrees", otp)
z = np.load(ALT)
alt = {k: z[k] for k in z.files}
oa, ob = np.argsort(pc["ottobacia_idx"]), np.argsort(alt["ottobacia_idx"])
c4b = {"n": int(len(pc["ottobacia_idx"])), "chaves_iguais": sorted(alt) == sorted(pc),
       "idx_iguais": bool(np.array_equal(pc["ottobacia_idx"][oa], alt["ottobacia_idx"][ob])),
       "centros_iguais": bool(np.array_equal(pc["twi_centers"], alt["twi_centers"])),
       "max_abs_dist": float(np.abs(pc["twi_dist"][oa].astype(np.float64) - alt["twi_dist"][ob]).max()),
       "max_abs_mean": float(np.abs(pc["twi_mean"][oa].astype(np.float64) - alt["twi_mean"][ob]).max()),
       "dtypes_iguais": all(pc[k].dtype == alt[k].dtype for k in alt)}
c4b["passa"] = bool(c4b["idx_iguais"] and c4b["centros_iguais"] and c4b["max_abs_dist"] <= 1e-6 and c4b["max_abs_mean"] <= 1e-6)
area_245 = otp.to_crs(L.EPSG_BACIA).area.values / 1e6
rel["criterio_4b"] = c4b
rel["estatisticas_245"] = estatisticas(otp, pc, area_245)
print("4b", c4b, f"{time.time()-t0:.0f}s")
if not c4b["passa"]:
    L.salvar_json(EST / "relatorio_e04_twi.json", rel)
    raise SystemExit("4b nao reproduziu; investigar antes de aplicar as 182")

# --------------------------------------------------------------------------- 4c e 4d) 182 unidades
un = gpd.read_file(EST / "ottobacias_58585000.gpkg")
un["cobacia_merged"] = un.cobacia_merged.astype(str)
assert list(un.cobacia_merged) == sorted(un.cobacia_merged)
tw, ncel, piso, fora = L.twi_por_ottobacia(SLOPE, FACC, "degrees", un)
assert np.array_equal(tw["ottobacia_idx"], np.arange(len(un)))
est = estatisticas(un, tw, un.area_km2.to_numpy())
c4c = {"frac_fora": est["frac_fora_de_menos5_a_25"], "max_frac_fora_unidade": est["max_frac_fora_por_unidade"]}
c4c["passa"] = bool(c4c["frac_fora"] <= 0.005 and c4c["max_frac_fora_unidade"] <= 0.02)
rel["criterio_4c"] = c4c
rel["criterio_4d"] = est
print("4c", c4c)
print("4d", {k: v for k, v in est.items() if k != "ocupacao_classes_celulas"}, f"{time.time()-t0:.0f}s")

# consistencia: unidade contra a mistura das pecas ponderada pelo numero de celulas
mp = pd.read_csv(EST / "mapa_pecas_unidades_58585000.csv", dtype={"cobacia": str, "cobacia_merged": str})
assert list(mp.cobacia) == list(otp.cobacia.astype(str))
hd = pc["twi_dist"][np.argsort(pc["ottobacia_idx"])].astype(np.float64)
hm = pc["twi_mean"][np.argsort(pc["ottobacia_idx"])].astype(np.float64)
mix_d = np.zeros((len(un), 20))
mix_m = np.zeros(len(un))
mix_n = np.zeros(len(un))
for i, (u, n) in enumerate(zip(mp.idx_unidade.to_numpy(), nc_p)):
    mix_d[u] += hd[i] * n
    mix_m[u] += hm[i] * n
    mix_n[u] += n
mix_d /= mix_n[:, None]
mix_m /= mix_n
rel["consistencia_182_vs_pecas"] = {"max_abs_dist": float(np.abs(mix_d - tw["twi_dist"]).max()), "max_abs_mean": float(np.abs(mix_m - tw["twi_mean"]).max()),
                                    "max_dif_celulas": int(np.abs(mix_n - ncel).max()),
                                    "obs": "as pecas 57 e 109 (sem centro de celula) entram com as celulas tocadas; a diferenca vem delas e das celulas de borda entre pecas"}
print("consistencia", rel["consistencia_182_vs_pecas"])
np.savez_compressed(EST / "twi_attrs_58585000.npz", **tw)
pd.DataFrame({"cobacia_merged": un.cobacia_merged, "area_km2": un.area_km2, "twi_mean": tw["twi_mean"], "n_celulas_twi": ncel,
              "frac_piso_declividade": piso, "frac_twi_fora_intervalo": fora}).to_csv(INS / "twi_58585000_unidades.csv", index=False)
rel["npz_sha256"] = L.sha256(EST / "twi_attrs_58585000.npz")
rel["passa_todos"] = bool(c4b["passa"] and c4c["passa"])
L.salvar_json(EST / "relatorio_e04_twi.json", rel)
print("passa todos:", rel["passa_todos"])
print("ok", f"{time.time()-t0:.0f}s")
