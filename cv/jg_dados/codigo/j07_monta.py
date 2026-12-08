"""Etapa 1, passo 7: monta os estaticos da JG no formato do P1 (grupo ottobacia do h5) e as alternativas do Preto.
- estaticos/estaticos_62776800.h5: area_km2, cn_2022, tc_base_h, tc_manning_h, twi_dist, twi_centers, twi_mean, cobacia;
- estaticos/twi_attrs_62776800.npz (formato do npz do P1), estaticos_62776800.csv e o gpkg com atributos;
- preto_dados/alternativas: TWI do Preto pela rota dos rasters do CABra-H (mesmo codigo) e pela rota B, com a
  comparacao por ottobacia contra o npz d2082522 e o tamanho do preenchimento nos rasters do P1."""
from __future__ import annotations

import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402

import geopandas as gpd  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore")
t0 = time.time()
EST = L.JG / "estaticos"
INS = L.JG / "insumos"
ALT = EST / "alternativas"
TR = L.JG / "trabalho"
PRETO_ALT = L.RAIZ / "preto_dados" / "alternativas"
PRETO_ALT.mkdir(parents=True, exist_ok=True)
CAB = Path(r"<CABRA_H_ROOT>\data\interim\tc_base")
RAW = Path(r"D:\TopModel_HUD_LSTM\data\raw")
H5_P1 = Path(r"D:\Tese\experimentos\chuva_qc\saida\dataset_58585000_telemqc.h5")
NPZ_COR = L.RAIZ / "preto_dados" / "twi_attrs_58585000_corrigido_percentual.npz"
OTTO_P1_TWI = Path(r"D:\TopModel_HUD_LSTM\data\processed\ottobacias.gpkg")
rel: dict = {}

# --------------------------------------------------------------------------- JG
ot = gpd.read_file(EST / "ottobacias_62776800.gpkg").sort_values("cobacia_merged").reset_index(drop=True)
cn = pd.read_csv(INS / "cn_62776800.csv", dtype={"cobacia_merged": str})
tc = pd.read_csv(INS / "tc_62776800.csv", dtype={"cobacia_merged": str})
assert list(cn.cobacia_merged) == list(ot.cobacia_merged) == list(tc.cobacia_merged), "ordem das ottobacias difere"
tw, ncel, piso, fora = L.twi_por_ottobacia(CAB / "62776800" / "slope.tif", CAB / "62776800" / "facc.tif", "degrees", ot)
z = np.load(ALT / "twi_attrs_62776800_cabrah_graus.npz")
rel["consistencia_twi_jg_com_j06"] = {"max_abs_dist": float(np.abs(z["twi_dist"] - tw["twi_dist"]).max()),
                                      "max_abs_mean": float(np.abs(z["twi_mean"] - tw["twi_mean"]).max())}
assert np.array_equal(tw["ottobacia_idx"], np.arange(len(ot)))
area = ot.area_km2_31982.to_numpy(np.float64)
w = area / area.sum()
tab = pd.DataFrame({"cobacia": ot.cobacia_merged, "area_km2": area, "cn_2022": cn.cn_2022, "tc_base_h": tc.tc_base_h,
                    "tc_manning_h": tc.tc_manning_h, "tc_factor": tc.tc_factor, "twi_mean": tw["twi_mean"], "n_celulas_twi": ncel,
                    "frac_piso_declividade": piso, "frac_twi_fora_intervalo": fora, "n_pecas_bhae": ot.n_originais,
                    "cobacia_originais": ot.cobacia_originais})
for c in ("cn_2022", "tc_base_h", "tc_manning_h", "twi_mean"):
    assert tab[c].notna().all(), f"NaN em {c}"
tab.to_csv(EST / "estaticos_62776800.csv", index=False)
gg = ot[["cobacia_merged", "cobacia_originais", "n_originais", "geometry"]].copy()
for c in ("area_km2", "cn_2022", "tc_base_h", "tc_manning_h", "twi_mean"):
    gg[c] = tab[c].values
gg.to_file(EST / "ottobacias_62776800.gpkg", driver="GPKG", layer="ottobacias")
np.savez_compressed(EST / "twi_attrs_62776800.npz", **tw)

h5p = EST / "estaticos_62776800.h5"
with h5py.File(h5p, "w") as f:
    g = f.create_group("ottobacia")
    g.create_dataset("area_km2", data=area.astype(np.float32))
    g.create_dataset("cn_2022", data=tab.cn_2022.to_numpy(np.float32))
    g.create_dataset("tc_base_h", data=tab.tc_base_h.to_numpy(np.float32))
    g.create_dataset("tc_manning_h", data=tab.tc_manning_h.to_numpy(np.float32))
    g.create_dataset("twi_dist", data=tw["twi_dist"].astype(np.float32))
    g.create_dataset("twi_centers", data=tw["twi_centers"].astype(np.float32))
    g.create_dataset("twi_mean", data=tw["twi_mean"].astype(np.float32))
    g.create_dataset("cobacia", data=[c.encode("utf-8") for c in tab.cobacia])
    g.attrs["cn_source"] = "BHAE_CN-2022 ANA (CN2.ANA_med), media ponderada pela area recortada das pecas"
    g.attrs["tc_base_source"] = ("Maidment modificado do P1 (notebook ArcGIS Modelagem_Inundacoes_bh_Manuel_Moraes): V=0,2*(raiz(S%)*raiz(A))^0,8/"
                                 "media^0,8 limitada a [0,02;3] m/s, FlowLength a jusante; roteamento WhiteboxTools do CABra-H")
    g.attrs["tc_manning_source"] = "Tc base x n/0,035 por pixel, MapBiomas Colecao 9, 2022, 7 classes do P1"
    g.attrs["twi_source"] = "twi.py do P1 (unidade correta), rasters do CABra-H (Wang e Liu, D8), 20 classes fixas de -5 a 25"
    f.attrs["codigo"] = L.COD_JG
    f.attrs["n_ottobacias"] = len(tab)
    f.attrs["area_total_km2"] = float(area.sum())
    f.attrs["epsg_area"] = 31982
    f.attrs["criado"] = datetime.now().astimezone().isoformat(timespec="seconds")
    f.attrs["criterios"] = str(EST / "CRITERIOS_ETAPA1.md")
rel["jg"] = {"n": len(tab), "area_km2": float(area.sum()), "cn_pond": float((tab.cn_2022 * w).sum()), "cn_simples": float(tab.cn_2022.mean()),
             "tc_base_pond_h": float((tab.tc_base_h * w).sum()), "tc_base_mediana_h": float(tab.tc_base_h.median()), "tc_base_max_h": float(tab.tc_base_h.max()),
             "tc_manning_pond_h": float((tab.tc_manning_h * w).sum()), "twi_mean_pond": float((tab.twi_mean * w).sum()),
             "twi_mean_min": float(tab.twi_mean.min()), "twi_mean_max": float(tab.twi_mean.max()),
             "frac_area_piso": float((tab.frac_piso_declividade * w).sum()), "max_frac_twi_fora": float(tab.frac_twi_fora_intervalo.max()),
             "h5_sha256": L.sha256(h5p), "npz_sha256": L.sha256(EST / "twi_attrs_62776800.npz")}
print("JG", rel["jg"], f"{time.time()-t0:.0f}s")

# --------------------------------------------------------------------------- Preto: alternativas e comparacao
with h5py.File(H5_P1, "r") as f:
    a_p = f["ottobacia/area_km2"][()].astype(np.float64)
    cn_p = f["ottobacia/cn_2022"][()].astype(np.float64)
    tb_p = f["ottobacia/tc_base_h"][()].astype(np.float64)
    tm_p = f["ottobacia/tc_manning_h"][()].astype(np.float64)
otp = gpd.read_file(OTTO_P1_TWI)
zc = np.load(NPZ_COR)
o = np.argsort(zc["ottobacia_idx"])
cor_mean = zc["twi_mean"][o].astype(np.float64)
pc, nc_p, piso_c, fora_c = L.twi_por_ottobacia(CAB / "58585000" / "slope.tif", CAB / "58585000" / "facc.tif", "degrees", otp)
np.savez_compressed(PRETO_ALT / "twi_attrs_58585000_rasters_cabrah_wangliu.npz", **pc)
zb = np.load(TR / "twi_attrs_58585000_rotaB.npz")
np.savez_compressed(PRETO_ALT / "twi_attrs_58585000_rotaB.npz", **{k: zb[k] for k in zb.files})
# preenchimento e piso nos rasters do P1, por ottobacia
dem, _, trp, _, ndp = L.ler_raster(Path(r"D:\TTD_SCS_LSTM\data\raw\rasters\dem.tif"))
fil, _, _, _, ndf = L.ler_raster(RAW / "dem_filled.tif")
sl, _, _, _, snd = L.ler_raster(RAW / "slope.tif")
idx = L.rasterizar_indices(otp.to_crs("EPSG:31983").reset_index(drop=True), dem.shape, trp)
v = (idx >= 0) & (dem != ndp) & (fil != ndf)
dd = np.where(v, fil.astype(np.float64) - dem, 0)
n = np.bincount(idx[v], minlength=len(otp))
enc = np.bincount(idx[v], weights=dd[v], minlength=len(otp)) / np.maximum(n, 1)
f10 = np.bincount(idx[v & (dd > 10)], minlength=len(otp)) / np.maximum(n, 1)
pis1 = np.bincount(idx[v & (sl / 100.0 <= 1e-3)], minlength=len(otp)) / np.maximum(n, 1)
cmp = pd.DataFrame({"ottobacia_idx": np.arange(len(otp)), "area_km2": a_p, "twi_mean_d2082522": cor_mean, "twi_mean_cabrah": pc["twi_mean"],
                    "dif": pc["twi_mean"] - cor_mean, "enchimento_medio_m_rasters_p1": enc, "frac_enchida_mais_10m_rasters_p1": f10,
                    "frac_piso_rasters_p1": pis1, "frac_piso_cabrah": piso_c})
cmp.to_csv(PRETO_ALT / "comparacao_twi_58585000_d2082522_vs_cabrah.csv", index=False)
wp = a_p / a_p.sum()
grandes = cmp[cmp.dif.abs() > 1]
rel["preto"] = {"area_km2": float(a_p.sum()), "cn_pond": float((cn_p * wp).sum()), "tc_base_pond_h": float((tb_p * wp).sum()),
                "tc_manning_pond_h": float((tm_p * wp).sum()), "twi_mean_pond_d2082522": float((cor_mean * wp).sum()),
                "twi_mean_pond_cabrah": float((pc["twi_mean"] * wp).sum()),
                "twi_mean_pond_rotaB": float((zb["twi_mean"][np.argsort(zb["ottobacia_idx"])] * wp).sum()),
                "n_ottobacias_dif_maior_1": int(len(grandes)), "area_dessas_km2": float(grandes.area_km2.sum()),
                "frac_enchida_10m_media_nessas": float(np.average(grandes.frac_enchida_mais_10m_rasters_p1, weights=grandes.area_km2)) if len(grandes) else None,
                "frac_enchida_10m_media_nas_outras": float(np.average(cmp.frac_enchida_mais_10m_rasters_p1[cmp.dif.abs() <= 1], weights=cmp.area_km2[cmp.dif.abs() <= 1])),
                "corr_dif_vs_enchimento": float(np.corrcoef(cmp.dif, cmp.enchimento_medio_m_rasters_p1)[0, 1]),
                "frac_area_piso_d2082522_rasters": float((pis1 * wp).sum()), "frac_area_piso_cabrah": float((piso_c * wp).sum())}
print("Preto", rel["preto"], f"{time.time()-t0:.0f}s")
L.salvar_json(EST / "relatorio_j07_monta.json", rel)
print("ok", f"{time.time()-t0:.0f}s")
