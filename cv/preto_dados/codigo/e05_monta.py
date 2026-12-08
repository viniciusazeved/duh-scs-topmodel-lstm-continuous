"""Etapa 1 do Preto, passo 5 (criterio 5): monta os estaticos do Preto no formato do P1 e da JG, como o j07 da JG
(copia em origem/jg_j07_monta.py), com a mesma criacao de cada chave do grupo ottobacia:
- estaticos/estaticos_58585000.h5: area_km2, cn_2022, tc_base_h, tc_manning_h, twi_dist, twi_centers, twi_mean, cobacia;
- estaticos/estaticos_58585000.csv e o gpkg das 182 unidades com os atributos;
- o npz (twi_attrs_58585000.npz) ja foi gravado pelo e04 e aqui so e conferido contra o h5."""
from __future__ import annotations

import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402  (antes de geopandas: corrige o PROJ_LIB)

import geopandas as gpd  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore")
t0 = time.time()
EST = L.PRETO / "estaticos"
INS = EST / "insumos"
rel: dict = {"criterios_sha256": L.sha256(EST / "CRITERIOS_ETAPA1.md")}

ot = gpd.read_file(EST / "ottobacias_58585000.gpkg")
ot["cobacia_merged"] = ot.cobacia_merged.astype(str)
ot = ot.sort_values("cobacia_merged").reset_index(drop=True)
cn = pd.read_csv(INS / "cn_58585000.csv", dtype={"cobacia_merged": str})
tc = pd.read_csv(INS / "tc_58585000.csv", dtype={"cobacia_merged": str})
twc = pd.read_csv(INS / "twi_58585000_unidades.csv", dtype={"cobacia_merged": str})
z = np.load(EST / "twi_attrs_58585000.npz")
tw = {k: z[k] for k in z.files}
assert list(cn.cobacia_merged) == list(ot.cobacia_merged) == list(tc.cobacia_merged) == list(twc.cobacia_merged), "ordem das unidades difere"
assert np.array_equal(tw["ottobacia_idx"], np.arange(len(ot)))
assert np.allclose(twc.twi_mean.to_numpy(), tw["twi_mean"].astype(np.float64), atol=1e-6)
area = ot.area_km2.to_numpy(np.float64)
w = area / area.sum()
tab = pd.DataFrame({"cobacia": ot.cobacia_merged, "area_km2": area, "cn_2022": cn.cn_2022, "tc_base_h": tc.tc_base_h,
                    "tc_manning_h": tc.tc_manning_h, "tc_factor": tc.tc_factor, "twi_mean": tw["twi_mean"], "n_celulas_tc": tc.n_celulas,
                    "n_celulas_twi": twc.n_celulas_twi, "frac_piso_declividade": twc.frac_piso_declividade,
                    "frac_twi_fora_intervalo": twc.frac_twi_fora_intervalo, "frac_celulas_fora_bacia_d8": tc.frac_celulas_fora_bacia_d8,
                    "n_pecas_p1": ot.n_originais, "cobacia_originais": ot.cobacia_originais})
for c in ("area_km2", "cn_2022", "tc_base_h", "tc_manning_h", "twi_mean"):
    assert tab[c].notna().all(), f"NaN em {c}"
soma = tw["twi_dist"].astype(np.float64).sum(axis=1)
assert np.all(np.abs(soma - 1) <= 1e-5), "linha de twi_dist sem soma 1"
tab.to_csv(EST / "estaticos_58585000.csv", index=False)
gg = ot[["cobacia_merged", "cobacia_originais", "n_originais", "geometry"]].copy()
for c in ("area_km2", "cn_2022", "tc_base_h", "tc_manning_h", "twi_mean"):
    gg[c] = tab[c].values
gg.to_file(EST / "ottobacias_58585000.gpkg", driver="GPKG", layer="ottobacias")

h5p = EST / "estaticos_58585000.h5"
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
    g.attrs["cn_source"] = "BHAE_CN-2022 ANA (CN2.ANA_med), media ponderada pela area (EPSG:31983) das pecas do P1 de cada unidade"
    g.attrs["tc_base_source"] = ("Maidment modificado do P1 (notebook ArcGIS Modelagem_Inundacoes_bh_Manuel_Moraes): V=0,2*(raiz(S%)*raiz(A))^0,8/"
                                 "media^0,8 limitada a [0,02;3] m/s, FlowLength a jusante; roteamento WhiteboxTools do CABra-H")
    g.attrs["tc_manning_source"] = "Tc base x n/0,035 por pixel, MapBiomas Colecao 9, 2022, 7 classes do P1"
    g.attrs["twi_source"] = "twi.py do P1 (unidade correta), rasters do CABra-H (Wang e Liu, D8), 20 classes fixas de -5 a 25"
    f.attrs["codigo"] = L.COD
    f.attrs["n_ottobacias"] = len(tab)
    f.attrs["area_total_km2"] = float(area.sum())
    f.attrs["epsg_area"] = L.EPSG_BACIA
    f.attrs["criado"] = datetime.now().astimezone().isoformat(timespec="seconds")
    f.attrs["criterios"] = str(EST / "CRITERIOS_ETAPA1.md")

# o npz do e04 e o h5 tem de ter o mesmo TWI
with h5py.File(h5p, "r") as f:
    npz_igual = bool(np.array_equal(f["ottobacia/twi_dist"][()], tw["twi_dist"].astype(np.float32))
                     and np.array_equal(f["ottobacia/twi_mean"][()], tw["twi_mean"].astype(np.float32))
                     and np.array_equal(f["ottobacia/twi_centers"][()], tw["twi_centers"].astype(np.float32)))
rel["preto_182"] = {"n": len(tab), "area_km2": float(area.sum()), "cn_pond": float((tab.cn_2022 * w).sum()), "cn_simples": float(tab.cn_2022.mean()),
                    "cn_min": float(tab.cn_2022.min()), "cn_max": float(tab.cn_2022.max()),
                    "tc_base_pond_h": float((tab.tc_base_h * w).sum()), "tc_base_mediana_h": float(tab.tc_base_h.median()), "tc_base_max_h": float(tab.tc_base_h.max()),
                    "tc_manning_pond_h": float((tab.tc_manning_h * w).sum()), "tc_manning_max_h": float(tab.tc_manning_h.max()),
                    "twi_mean_pond": float((tab.twi_mean * w).sum()), "twi_mean_min": float(tab.twi_mean.min()), "twi_mean_max": float(tab.twi_mean.max()),
                    "frac_area_piso": float((tab.frac_piso_declividade * w).sum()), "max_frac_twi_fora": float(tab.frac_twi_fora_intervalo.max()),
                    "area_min_km2": float(area.min()), "area_mediana_km2": float(np.median(area)), "area_max_km2": float(area.max()),
                    "npz_igual_ao_h5": npz_igual, "soma_twi_dist_min": float(soma.min()), "soma_twi_dist_max": float(soma.max()),
                    "h5_sha256": L.sha256(h5p), "npz_sha256": L.sha256(EST / "twi_attrs_58585000.npz"),
                    "csv_sha256": L.sha256(EST / "estaticos_58585000.csv"), "gpkg_sha256": L.sha256(EST / "ottobacias_58585000.gpkg"),
                    "mapa_sha256": L.sha256(EST / "mapa_pecas_unidades_58585000.csv")}
print("Preto 182", rel["preto_182"], f"{time.time()-t0:.0f}s")
L.salvar_json(EST / "relatorio_e05_monta.json", rel)
print("ok", f"{time.time()-t0:.0f}s")
