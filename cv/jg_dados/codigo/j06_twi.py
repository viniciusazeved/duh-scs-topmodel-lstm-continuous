"""Etapa 1, passo 6: TWI com o codigo do P1 (twi.py, copia identica) nas duas bacias.
(4b) Preto com os rasters do P1: tem de reproduzir o npz corrigido d2082522.
(4d) Rota B (mudanca de 21:45): fill_depressions, d8_pointer, slope (percent) e d8_flow_accumulation (cells) do
     WhiteboxTools sobre o DEM ANADEM do CABra-H com faixa de 500 m, recorte so na agregacao. JG (137 ottobacias)
     e Preto (245 ottobacias do P1).
Rota A (DEM recortado antes, rasters do j04) na JG, como alternativa; sensibilidade com os rasters do CABra-H
(declividade em graus) nas duas bacias. Cobertura das classes (4c) e fracao no piso de declividade."""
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
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from rasterio.features import rasterize  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore")
t0 = time.time()
twi = L.twi_p1()
RAW = Path(r"D:\TopModel_HUD_LSTM\data\raw")
OTTO_P1_TWI = Path(r"D:\TopModel_HUD_LSTM\data\processed\ottobacias.gpkg")
NPZ_COR = Path(r"D:\Artigo_JOH\artigo_simulacao\zenodo_v110\_inventario_2026-10-14\lacuna_2\twi_attrs_corrigido_percentual.npz")
CAB = Path(r"<CABRA_H_ROOT>\data\interim\tc_base")
INS = L.JG / "insumos"
EST = L.JG / "estaticos"
TR = L.JG / "trabalho"
ALT = EST / "alternativas"
ALT.mkdir(parents=True, exist_ok=True)
CENTROS = np.linspace(-5.0 + 30.0 / 40, 25.0 - 30.0 / 40, 20).astype(np.float32)  # como 01_compute_twi.py L128
BINS = np.linspace(-5.0, 25.0, 21)
rel: dict = {"entradas": {str(p): L.sha256(p) for p in (RAW / "slope.tif", RAW / "flow_accumulation.tif", OTTO_P1_TWI, NPZ_COR)}}


def npz_do_df(df: pd.DataFrame) -> dict:
    """Mesma montagem do 01_compute_twi.py (L121 a L129)."""
    cols = sorted([c for c in df.columns if c.startswith("twi_bin_")])
    return {"ottobacia_idx": df["ottobacia_idx"].to_numpy(dtype=np.int64), "twi_dist": df[cols].to_numpy(dtype=np.float32),
            "twi_mean": df["twi_mean"].to_numpy(dtype=np.float32), "twi_centers": CENTROS}


def twi_bacia(slope_p: Path, facc_p: Path, unidade: str, otto: gpd.GeoDataFrame, nome: str, epsg_area: int = 31982) -> tuple[dict, dict]:
    """TWI pelo twi.py do P1 (compute_twi_raster + zonal_stats_twi) e estatisticas de cobertura.
    Ottobacia sem centro de celula recebe as celulas tocadas (regra de 21:45)."""
    tw, prof = twi.compute_twi_raster(slope_path=slope_p, flow_acc_path=facc_p, cell_size_m=30.0, slope_unit=unidade)
    otto = otto.reset_index(drop=True)
    df = twi.zonal_stats_twi(twi_raster=tw, profile=prof, ottobacias_gdf=otto, n_bins=20, bin_range=(-5.0, 25.0), id_col=None)
    out = npz_do_df(df)
    # cobertura e piso, com a mesma rasterizacao do twi.py
    from pyproj import CRS as PCRS
    rcrs = prof["crs"]
    rcrs = PCRS.from_string("EPSG:31983") if (rcrs is None or "LOCAL_CS" in str(rcrs.to_wkt())) else rcrs
    op = otto.to_crs(rcrs)
    idx = L.rasterizar_indices(op, tw.shape, prof["transform"])
    val = np.isfinite(tw)
    with rasterio.open(slope_p) as s:
        sl = s.read(1).astype(np.float64)
    tanb = sl / 100.0 if unidade == "percent" else np.tan(np.deg2rad(sl))
    piso = val & (tanb <= 1e-3)
    m = (idx >= 0) & val
    n_cel = np.bincount(idx[m], minlength=len(op))
    fora = np.bincount(idx[m & ((tw < -5) | (tw > 25))], minlength=len(op))
    n_piso = np.bincount(idx[m & piso], minlength=len(op))
    faltam = sorted(set(range(len(op))) - set(out["ottobacia_idx"].tolist()))
    extra = []
    for k in faltam:
        mk = rasterize([(op.geometry.iloc[k], 1)], out_shape=tw.shape, transform=prof["transform"], fill=0, all_touched=True,
                       dtype=np.uint8).astype(bool) & val
        v = tw[mk]
        h, _ = np.histogram(v, bins=BINS)
        extra.append((k, (h / h.sum()).astype(np.float32) if h.sum() > 0 else np.zeros(20, np.float32), np.float32(v.mean()), int(v.size)))
    if extra:
        idxs = np.concatenate([out["ottobacia_idx"], np.array([e[0] for e in extra], np.int64)])
        dist = np.vstack([out["twi_dist"], np.stack([e[1] for e in extra])])
        mean = np.concatenate([out["twi_mean"], np.array([e[2] for e in extra], np.float32)])
        o = np.argsort(idxs)
        out = {"ottobacia_idx": idxs[o], "twi_dist": dist[o], "twi_mean": mean[o], "twi_centers": CENTROS}
    est = {"n_ottobacias": len(op), "n_no_npz": int(len(out["ottobacia_idx"])), "sem_centro_all_touched": [{"idx": e[0], "celulas": e[3]} for e in extra],
           "celulas_validas_nas_ottobacias": int(m.sum()), "frac_fora_de_menos5_a_25": float((fora.sum()) / max(m.sum(), 1)),
           "max_frac_fora_por_ottobacia": float(np.max(fora / np.maximum(n_cel, 1))),
           "frac_no_piso_tanb_1e-3": float(n_piso.sum() / max(m.sum(), 1)), "max_frac_no_piso_por_ottobacia": float(np.max(n_piso / np.maximum(n_cel, 1))),
           "twi_celula": {"min": float(np.nanmin(tw[m])), "p01": float(np.nanpercentile(tw[m], 1)), "p50": float(np.nanpercentile(tw[m], 50)),
                          "p99": float(np.nanpercentile(tw[m], 99)), "max": float(np.nanmax(tw[m])), "media": float(np.nanmean(tw[m]))},
           "ocupacao_classes_area": [float(x) for x in np.bincount(np.clip(np.digitize(tw[m], BINS) - 1, 0, 19), minlength=20) / m.sum()]}
    area = op.to_crs(epsg_area).area.values / 1e6
    tm = out["twi_mean"]
    est["twi_mean_ottobacia"] = {"media_simples": float(tm.mean()), "media_pond_area": float(np.average(tm, weights=area)),
                                 "min": float(tm.min()), "max": float(tm.max())}
    est["classes_ocupadas_centros"] = [float(c) for c, f in zip(CENTROS, est["ocupacao_classes_area"]) if f > 0]
    print(f"[{nome}]", {k: v for k, v in est.items() if k != "ocupacao_classes_area"}, f"{time.time()-t0:.0f}s")
    return out, est


def compara(a: dict, b: dict) -> dict:
    oa, ob = np.argsort(a["ottobacia_idx"]), np.argsort(b["ottobacia_idx"])
    da, db = a["twi_dist"][oa], b["twi_dist"][ob]
    ma, mb = a["twi_mean"][oa].astype(np.float64), b["twi_mean"][ob].astype(np.float64)
    tv = 0.5 * np.abs(da.astype(np.float64) - db).sum(axis=1)
    return {"n": int(len(ma)), "dif_media_twi_mean": float((ma - mb).mean()), "dif_abs_media": float(np.abs(ma - mb).mean()),
            "dif_abs_max": float(np.abs(ma - mb).max()), "tv_mediana": float(np.median(tv)), "tv_p90": float(np.percentile(tv, 90)),
            "tv_max": float(tv.max()), "pearson_twi_mean": float(np.corrcoef(ma, mb)[0, 1]),
            "max_abs_dist": float(np.abs(da - db).max()), "max_abs_mean": float(np.abs(ma - mb).max())}


# --------------------------------------------------------------------------- (4b) Preto, rasters do P1
otto_p1 = gpd.read_file(OTTO_P1_TWI)
print("ottobacias do TWI do P1:", len(otto_p1), otto_p1.crs)
p1, est_p1 = twi_bacia(RAW / "slope.tif", RAW / "flow_accumulation.tif", "percent", otto_p1, "Preto rasters do P1", 31983)
z = np.load(NPZ_COR)
cor = {k: z[k] for k in z.files}
c4b = compara(p1, cor)
c4b["centros_iguais"] = bool(np.array_equal(cor["twi_centers"], CENTROS))
c4b["idx_iguais"] = bool(np.array_equal(np.sort(p1["ottobacia_idx"]), np.sort(cor["ottobacia_idx"])))
c4b["passa"] = bool(c4b["max_abs_dist"] <= 1e-6 and c4b["max_abs_mean"] <= 1e-6 and c4b["centros_iguais"] and c4b["idx_iguais"])
rel["criterio_4b"] = c4b
rel["preto_rasters_p1"] = est_p1
print("4b", c4b)


# --------------------------------------------------------------------------- rota B (DEM com faixa, recorte depois)
def rota_b(dem_origem: Path, pasta: Path) -> dict[str, Path]:
    pasta.mkdir(parents=True, exist_ok=True)
    loc = pasta / "dem_faixa.tif"
    if not loc.exists():
        shutil.copy2(dem_origem, loc)
    if not (pasta / "flow_accumulation.tif").exists():
        return L.terreno_rota_p1(loc, pasta)
    return {k: pasta / f"{k}.tif" for k in ("dem_filled", "d8_pointer", "slope", "flow_accumulation")}


ot_jg = gpd.read_file(EST / "ottobacias_62776800.gpkg").sort_values("cobacia_merged").reset_index(drop=True)
rb_jg = rota_b(INS / "62776800_dem_cabrah.tif", TR / "jg_rota_b")
jg_b, est_jg_b = twi_bacia(rb_jg["slope"], rb_jg["flow_accumulation"], "percent", ot_jg, "JG rota B")
dem58 = INS / "58585000_dem_cabrah.tif"
if not dem58.exists():
    shutil.copy2(CAB / "58585000" / "58585000_dem.tif", dem58)
rel["entradas"][str(dem58)] = L.sha256(dem58)
rb_p = rota_b(dem58, TR / "preto_rota_b")
pr_b, est_pr_b = twi_bacia(rb_p["slope"], rb_p["flow_accumulation"], "percent", otto_p1, "Preto rota B", 31983)
rel["jg_rota_b"] = est_jg_b
rel["preto_rota_b"] = est_pr_b
rel["preto_rota_b_vs_npz_corrigido"] = compara(pr_b, cor)
print("Preto rota B x d2082522:", rel["preto_rota_b_vs_npz_corrigido"])

# rota A na JG (rasters do j04)
ra = TR / "jg_rota_p1"
jg_a, est_jg_a = twi_bacia(ra / "slope.tif", ra / "flow_accumulation.tif", "percent", ot_jg, "JG rota A")
rel["jg_rota_a"] = est_jg_a
rel["jg_rota_a_vs_b"] = compara(jg_a, jg_b)
print("JG rota A x B:", rel["jg_rota_a_vs_b"])

# sensibilidade: rasters do CABra-H (graus), mesmo codigo
jg_c, est_jg_c = twi_bacia(CAB / "62776800" / "slope.tif", CAB / "62776800" / "facc.tif", "degrees", ot_jg, "JG rasters CABra-H")
pr_c, est_pr_c = twi_bacia(CAB / "58585000" / "slope.tif", CAB / "58585000" / "facc.tif", "degrees", otto_p1, "Preto rasters CABra-H", 31983)
rel["sensibilidade_cabrah"] = {"jg": est_jg_c, "preto": est_pr_c, "jg_vs_rota_b": compara(jg_c, jg_b), "preto_vs_rota_b": compara(pr_c, pr_b),
                               "preto_vs_npz_corrigido": compara(pr_c, cor)}
print("sensibilidade", {k: v for k, v in rel["sensibilidade_cabrah"].items() if "vs" in k})

# criterio 4c na rota principal da JG
c4c = {"frac_fora": est_jg_b["frac_fora_de_menos5_a_25"], "max_frac_fora_ottobacia": est_jg_b["max_frac_fora_por_ottobacia"]}
c4c["passa"] = bool(c4c["frac_fora"] <= 0.005 and c4c["max_frac_fora_ottobacia"] <= 0.02)
rel["criterio_4c_jg_rota_b"] = c4c
print("4c", c4c)

np.savez_compressed(ALT / "twi_attrs_62776800_rotaA.npz", **jg_a)
np.savez_compressed(ALT / "twi_attrs_62776800_cabrah_graus.npz", **jg_c)
np.savez_compressed(TR / "twi_attrs_62776800_rotaB.npz", **jg_b)
np.savez_compressed(TR / "twi_attrs_58585000_rotaB.npz", **pr_b)
np.savez_compressed(TR / "twi_attrs_58585000_reproduzido_rasters_p1.npz", **p1)
L.salvar_json(EST / "relatorio_j06_twi.json", rel)
print("ok", f"{time.time()-t0:.0f}s")
