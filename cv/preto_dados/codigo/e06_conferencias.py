"""Etapa 1 do Preto, passo 6: conferencias finais, como o j08 da JG (copia em origem/jg_j08_conferencias.py).
(a) leitura do h5 com as linhas do AblationDataset do treinador do P1 (origem/21_train.py, L78 a L90) e chaves, tipos
    HDF5 e atributos contra o estaticos_62776800.h5 da JG;
(b) mapa peca para unidade: cada peca uma vez, cada unidade com pecas, areas;
(c) sensibilidade ao contorno (registro de 02:20 no CRITERIOS_ETAPA1.md): os mesmos estaticos com a geometria das
    unidades do recorte do CABra-H (poligono do bacias_anadem_424), so informativo, sem trocar a geometria."""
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
import rasterio  # noqa: E402
import torch  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore")
t0 = time.time()
EST = L.PRETO / "estaticos"
INS = EST / "insumos"
TRAB = EST / "trabalho"
H5 = EST / "estaticos_58585000.h5"
H5_JG = L.RAIZ / "jg_dados" / "estaticos" / "estaticos_62776800.h5"
rel: dict = {"criterios_sha256": L.sha256(EST / "CRITERIOS_ETAPA1.md"), "entradas": {str(p): L.sha256(p) for p in (H5, H5_JG)}}


def tipo(d: h5py.Dataset) -> dict:
    t = d.id.get_type()
    out = {"shape_rank": len(d.shape), "dtype": str(d.dtype), "classe": type(t).__name__, "tamanho": int(t.get_size())}
    if isinstance(t, h5py.h5t.TypeStringID):
        out["vlen"] = bool(t.is_variable_str())
        out["cset"] = int(t.get_cset())
    return out


# --------------------------------------------------------------------------- (a)
with h5py.File(H5, "r") as f, h5py.File(H5_JG, "r") as fj:
    cn_2022 = torch.tensor(f["ottobacia/cn_2022"][:], dtype=torch.float32)
    tc_base_h = torch.tensor(f["ottobacia/tc_base_h"][:], dtype=torch.float32)
    tc_manning_h = torch.tensor(f["ottobacia/tc_manning_h"][:], dtype=torch.float32)
    area_km2 = torch.tensor(f["ottobacia/area_km2"][:], dtype=torch.float32)
    tem_twi = "twi_dist" in f["ottobacia"]
    twi_dist = torch.tensor(f["ottobacia/twi_dist"][:], dtype=torch.float32)
    twi_centers = torch.tensor(f["ottobacia/twi_centers"][:], dtype=torch.float32)
    twi_mean = torch.tensor(f["ottobacia/twi_mean"][:], dtype=torch.float32)
    chaves, chaves_jg = sorted(f["ottobacia"].keys()), sorted(fj["ottobacia"].keys())
    tipos = {k: tipo(f[f"ottobacia/{k}"]) for k in chaves}
    tipos_jg = {k: tipo(fj[f"ottobacia/{k}"]) for k in chaves_jg}
    attrs_g, attrs_g_jg = sorted(f["ottobacia"].attrs.keys()), sorted(fj["ottobacia"].attrs.keys())
    attrs_r, attrs_r_jg = sorted(f.attrs.keys()), sorted(fj.attrs.keys())
    tipos_attrs = {k: type(f.attrs[k]).__name__ for k in attrs_r}
    tipos_attrs_jg = {k: type(fj.attrs[k]).__name__ for k in attrs_r_jg}
    cob = [c.decode() if isinstance(c, bytes) else str(c) for c in f["ottobacia/cobacia"][()]]
n = len(cn_2022)
formas = (twi_dist.shape == (n, 20) and twi_centers.shape == (20,) and twi_mean.shape == (n,) and tc_base_h.shape == (n,)
          and tc_manning_h.shape == (n,) and area_km2.shape == (n,))
sem_nan = all(bool(torch.isfinite(x).all()) for x in (cn_2022, tc_base_h, tc_manning_h, area_km2, twi_dist, twi_centers, twi_mean))
dif_tipos = {k: (tipos.get(k), tipos_jg.get(k)) for k in set(chaves) | set(chaves_jg)
             if {a: b for a, b in (tipos.get(k) or {}).items() if a != "tamanho" or k != "cobacia"}
             != {a: b for a, b in (tipos_jg.get(k) or {}).items() if a != "tamanho" or k != "cobacia"}}
rel["a_h5"] = {"n": n, "chaves": chaves, "chaves_iguais_jg": chaves == chaves_jg, "tipos": tipos, "tipos_diferentes_da_jg": dif_tipos,
               "attrs_grupo_iguais_jg": attrs_g == attrs_g_jg, "attrs_raiz_iguais_jg": attrs_r == attrs_r_jg,
               "tipos_attrs_raiz_iguais_jg": tipos_attrs == tipos_attrs_jg, "tem_twi": tem_twi, "formas_ok": bool(formas), "sem_nan": sem_nan,
               "soma_twi_dist_min": float(twi_dist.sum(1).min()), "soma_twi_dist_max": float(twi_dist.sum(1).max()),
               "cobacia_ordem_crescente": cob == sorted(cob), "cobacia_unicas": len(set(cob)) == n,
               "centros": [float(x) for x in twi_centers]}
rel["a_h5"]["passa"] = bool(rel["a_h5"]["chaves_iguais_jg"] and not dif_tipos and rel["a_h5"]["attrs_grupo_iguais_jg"] and rel["a_h5"]["attrs_raiz_iguais_jg"]
                            and formas and sem_nan and rel["a_h5"]["cobacia_ordem_crescente"] and rel["a_h5"]["cobacia_unicas"]
                            and abs(rel["a_h5"]["soma_twi_dist_min"] - 1) <= 1e-5 and abs(rel["a_h5"]["soma_twi_dist_max"] - 1) <= 1e-5)
print("(a)", rel["a_h5"])

# --------------------------------------------------------------------------- (b)
mp = pd.read_csv(EST / "mapa_pecas_unidades_58585000.csv", dtype={"cobacia": str, "cobacia_merged": str})
un = gpd.read_file(EST / "ottobacias_58585000.gpkg")
un["cobacia_merged"] = un.cobacia_merged.astype(str)
cont = mp.groupby("idx_unidade").size()
rel["b_mapa"] = {"n_pecas": int(len(mp)), "pecas_unicas": bool(mp.cobacia.is_unique), "n_unidades_no_mapa": int(mp.idx_unidade.nunique()),
                 "todas_as_unidades_tem_peca": bool(set(cont.index) == set(range(len(un)))),
                 "indice_aponta_para_a_cobacia_certa": bool((un.cobacia_merged.values[mp.idx_unidade.values] == mp.cobacia_merged.values).all()),
                 "n_pecas_por_unidade_igual_gpkg": bool((cont.loc[range(len(un))].values == un.n_originais.values).all()),
                 "soma_area_pecas_km2": float(mp.area_p1_km2.sum()), "soma_area_unidades_km2": float(un.area_km2.sum()),
                 "por_passada": mp.passada.value_counts().to_dict(), "por_classe": mp.grupo.value_counts().to_dict()}
rel["b_mapa"]["passa"] = bool(rel["b_mapa"]["pecas_unicas"] and rel["b_mapa"]["todas_as_unidades_tem_peca"] and rel["b_mapa"]["indice_aponta_para_a_cobacia_certa"]
                              and rel["b_mapa"]["n_pecas_por_unidade_igual_gpkg"] and abs(rel["b_mapa"]["soma_area_pecas_km2"] - rel["b_mapa"]["soma_area_unidades_km2"]) <= 1e-6)
print("(b)", rel["b_mapa"])

# --------------------------------------------------------------------------- (c) sensibilidade ao contorno
pc = gpd.read_file(INS / "bhae_pecas_58585000.gpkg").to_crs(L.EPSG_BACIA)
pc["cobacia_merged"] = pc.cobacia_merged.astype(str)
pc["a"] = pc.area.values / 1e6
lin = []
for cm, g in pc.groupby("cobacia_merged"):
    v = g["CN2.ANA_med"].astype(float)
    ok = v.notna() & (v > 0)
    lin.append({"cobacia_merged": cm, "cn_2022": float(np.average(v[ok], weights=g.a[ok])), "area_km2": float(g.a.sum()),
                "geometry": unary_union(g.geometry.values)})
uc = gpd.GeoDataFrame(lin, crs=pc.crs).sort_values("cobacia_merged").reset_index(drop=True)
assert list(uc.cobacia_merged) == list(un.cobacia_merged)
est = pd.read_csv(EST / "estaticos_58585000.csv", dtype={"cobacia": str})
with rasterio.open(TRAB / "tc_base_58585000.tif") as s:
    tb = s.read(1).astype(np.float64)
    ttr = s.transform
with rasterio.open(TRAB / "tc_manning_2022_58585000.tif") as s:
    tm = s.read(1).astype(np.float64)
idx = L.rasterizar_indices(uc, tb.shape, ttr)
mb, cb = L.media_zonal(tb, idx, len(uc), tb > 0)
mm, _ = L.media_zonal(tm, idx, len(uc), tb > 0)
twc, _, _, _ = L.twi_por_ottobacia(INS / "58585000_slope_graus_cabrah.tif", INS / "58585000_facc_cabrah.tif", "degrees", uc)


def dif(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    r = np.abs(a - b) / np.abs(b)
    return {"max_abs": float(np.nanmax(np.abs(a - b))), "max_rel": float(np.nanmax(r)), "mediana_rel": float(np.nanmedian(r)),
            "n_rel_acima_1pct": int(np.nansum(r > 0.01))}


rel["c_sensibilidade_contorno"] = {
    "descricao": "unidades do recorte do CABra-H (mesma pertenca) contra as unidades da uniao das pecas do P1 (as do h5)",
    "area_total_cabrah_km2": float(uc.area_km2.sum()), "area_total_h5_km2": float(est.area_km2.sum()),
    "area": dif(uc.area_km2, est.area_km2), "cn_2022": dif(uc.cn_2022, est.cn_2022),
    "tc_base_h": dif(mb / 3600, est.tc_base_h), "tc_manning_h": dif(mm / 3600, est.tc_manning_h),
    "twi_mean": dif(twc["twi_mean"], est.twi_mean), "twi_dist_max_abs": float(np.abs(twc["twi_dist"].astype(np.float64) - np.load(EST / "twi_attrs_58585000.npz")["twi_dist"]).max()),
    "unidades_sem_celula_tc": int((cb == 0).sum()),
    "cn_pond_cabrah": float(np.average(uc.cn_2022, weights=uc.area_km2)), "cn_pond_h5": float(np.average(est.cn_2022, weights=est.area_km2)),
    "tc_base_pond_cabrah_h": float(np.nansum(mb / 3600 * uc.area_km2) / uc.area_km2[np.isfinite(mb)].sum()),
    "tc_base_pond_h5_h": float(np.average(est.tc_base_h, weights=est.area_km2)),
    "twi_mean_pond_cabrah": float(np.average(twc["twi_mean"], weights=uc.area_km2)), "twi_mean_pond_h5": float(np.average(est.twi_mean, weights=est.area_km2))}
print("(c)", rel["c_sensibilidade_contorno"], f"{time.time()-t0:.0f}s")

# --------------------------------------------------------------------------- (d) 182 contra o P1 agregado (informativo)
with h5py.File(L.PRETO / "dataset_58585000_telemqc.h5", "r") as f:
    p1 = pd.DataFrame({"cn": f["ottobacia/cn_2022"][()].astype(np.float64), "tcb": f["ottobacia/tc_base_h"][()].astype(np.float64),
                       "tcm": f["ottobacia/tc_manning_h"][()].astype(np.float64), "a": f["ottobacia/area_km2"][()].astype(np.float64)})
p1["u"] = mp.idx_unidade.values
ag = {}
for c in ("cn", "tcb", "tcm"):
    ag[c] = (p1[c] * p1.a).groupby(p1.u).sum() / p1.a.groupby(p1.u).sum()
wu = est.area_km2.to_numpy()


def comp(novo, ref):
    novo, ref = np.asarray(novo, np.float64), np.asarray(ref, np.float64)
    return {"pearson": float(np.corrcoef(novo, ref)[0, 1]), "razao_media_ponderada": float(np.average(novo, weights=wu) / np.average(ref, weights=wu)),
            "max_dif_rel": float(np.max(np.abs(novo - ref) / ref)), "mediana_dif_rel": float(np.median(np.abs(novo - ref) / ref))}


rel["d_182_contra_p1_agregado"] = {"descricao": "valor da unidade contra a media, ponderada pela area, do valor do h5 do P1 nas suas pecas",
                                   "cn_2022": comp(est.cn_2022, ag["cn"].loc[range(len(est))]),
                                   "tc_base_h": comp(est.tc_base_h, ag["tcb"].loc[range(len(est))]),
                                   "tc_manning_h": comp(est.tc_manning_h, ag["tcm"].loc[range(len(est))])}
print("(d)", rel["d_182_contra_p1_agregado"])
L.salvar_json(EST / "relatorio_e06_conferencias.json", rel)
print("ok", f"{time.time()-t0:.0f}s")
