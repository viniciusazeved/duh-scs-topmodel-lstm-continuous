"""Etapa 1 do Preto, passo 1 (criterios 0d e 1a a 1f): unidades do 58585000 pela regra do CABra-H (scripts 19 e 20,
copias em origem/09 e origem/10), pela mesma implementacao do j01 da JG (copia em origem/jg_j01_ottobacias.py), e o
mapa das 245 pecas do P1 para as 182 unidades.

O recorte e a fusao (passos 2 a 4) sao os do j01, linha a linha; muda so a bacia (58585000) e o EPSG da area (31983,
o fuso do centroide pelo area_em_utm do CABra-H). A geometria das unidades e a uniao das pecas do P1 (criterio 1d).

Entradas (so leitura): poligono e tabela guardados em estaticos/insumos pelo c01 (SHA-256 iguais aos da JG),
BHAE_CN2022.gpkg (D:\\Tensor_Hydro, leitura por bbox), as 245 pecas do P1 (ottobacias_tc.gpkg do TTD_SCS_LSTM e
ottobacias.gpkg do TopModel_HUD_LSTM) e o h5 do P1 (copia em preto_dados).
Saidas: estaticos/insumos (pecas e conferencia), estaticos/ottobacias_58585000.gpkg, o mapa e o relatorio json."""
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
import pyogrio  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore", category=UserWarning)
t0 = time.time()
COD = L.COD
EPSG = L.EPSG_BACIA
EST = L.PRETO / "estaticos"
INS = EST / "insumos"
POL = INS / "poligono_58585000_anadem.gpkg"
TAB = INS / "cabrah_ottobacias_tc_58585000.csv"
BHAE = Path(r"D:\Tensor_Hydro\Mapa_TTD_SCS_LSTM\BHAE_CN2022.gpkg")
GPKG_TC = Path(r"D:\TTD_SCS_LSTM\data\processed\ottobacias_tc.gpkg")
GPKG_TWI = Path(r"D:\TopModel_HUD_LSTM\data\processed\ottobacias.gpkg")
H5_P1 = L.PRETO / "dataset_58585000_telemqc.h5"
THR_FRAC_BORDA, THR_AREA_MIN_KM2 = 0.80, 0.5  # 19_ottobacias_clip.py L53 e L54
rel: dict = {"criterios_sha256": L.sha256(EST / "CRITERIOS_ETAPA1.md"),
             "entradas": {str(p): L.sha256(p) for p in (POL, TAB, GPKG_TC, GPKG_TWI, H5_P1)}}
rel["entradas"]["bhae"] = {"arquivo": str(BHAE), "tamanho": BHAE.stat().st_size, "mtime": BHAE.stat().st_mtime}

# --------------------------------------------------------------------------- 0d) pecas do P1
p1 = gpd.read_file(GPKG_TC)
p1["cobacia"] = p1["cobacia"].astype(str)
with h5py.File(H5_P1, "r") as f:
    area_h5 = f["ottobacia/area_km2"][()].astype(np.float64)
    area_tot_h5 = float(f.attrs["area_total_km2"])
p1["area_p1_km2"] = p1.to_crs(EPSG).area.values / 1e6
tw = gpd.read_file(GPKG_TWI)
tw["cobacia"] = tw["cobacia"].astype(str)
sd_tw = p1.to_crs(EPSG).geometry.symmetric_difference(tw.to_crs(EPSG).geometry).area.values / 1e6
c0d = {"n_p1": int(len(p1)), "crs_p1": str(p1.crs), "crs_gpkg_twi": str(tw.crs),
       "ordem_igual_h5": bool(len(p1) == len(area_h5) and np.allclose(p1.area_km2.values, area_h5, atol=1e-4)),
       "max_dif_area_coluna_vs_h5_km2": float(np.abs(p1.area_km2.values - area_h5).max()),
       "max_dif_area_geometrica_vs_h5_km2": float(np.abs(p1.area_p1_km2.values - area_h5).max()),
       "cobacias_unicas": bool(p1.cobacia.is_unique),
       "gpkg_twi_mesmas_cobacias_mesma_ordem": bool(len(tw) == len(p1) and list(tw.cobacia) == list(p1.cobacia)),
       "gpkg_twi_dif_simetrica_max_km2": float(sd_tw.max()), "gpkg_twi_dif_simetrica_soma_km2": float(sd_tw.sum()),
       "gpkg_twi_n_wkb_identico": int(sum(a.wkb == b.wkb for a, b in zip(p1.geometry, tw.geometry)))}
c0d["passa"] = bool(c0d["ordem_igual_h5"] and c0d["cobacias_unicas"] and c0d["gpkg_twi_mesmas_cobacias_mesma_ordem"]
                    and c0d["gpkg_twi_dif_simetrica_max_km2"] <= 1e-6)
rel["criterio_0d"] = c0d
print("0d", c0d, f"{time.time()-t0:.0f}s")

# --------------------------------------------------------------------------- 1) poligono
b = gpd.read_file(POL)
b["codigo"] = b["codigo"].astype(str).str.zfill(8)
assert len(b) == 1 and b.codigo.iloc[0] == COD
geom_4326 = b.geometry.iloc[0]
cu = L.crs_utils_cabrah()
area_pol = {"utm_centroide_cabrah": float(cu.area_em_utm(b).iloc[0]), f"epsg{EPSG}": float(b.to_crs(EPSG).area.iloc[0] / 1e6),
            "atributo_area_delin_km2": float(b["area_delin_km2"].iloc[0])}
rel["poligono"] = area_pol
print("area do poligono", area_pol)

# --------------------------------------------------------------------------- 2) BHAE por bbox (EPSG:4674), como no j01
info = pyogrio.read_info(BHAE)
campos = list(info["fields"])
cols = [c for c in ["cobacia", "cotrecho", "cocursodag", "nuareacont", "nuareamont", "RH", "CN.Glo_cont", "CN1.Glo_med",
                    "CN2.Glo_med", "CN3.Glo_med", "CN2.ANA_med"] if c in campos]
bb = tuple(gpd.GeoSeries([geom_4326], crs=b.crs).to_crs(info["crs"]).total_bounds)
bh = pyogrio.read_dataframe(BHAE, bbox=bb, columns=cols)
print("BHAE crs", info["crs"], "no bbox:", len(bh), f"{time.time()-t0:.0f}s")

# --------------------------------------------------------------------------- 3) recorte e classes (regra do 19)
# o 19 intersecta sem reprojetar (BHAE em 4674, bacia em 4326; diferenca submetrica)
cand = bh[bh.intersects(geom_4326)].copy()
cand["geom_original"] = cand.geometry
cand["geometry"] = cand.intersection(geom_4326)
cand = cand[~cand.geometry.is_empty].copy()
g_orig = gpd.GeoDataFrame(geometry=cand["geom_original"].values, crs=bh.crs, index=cand.index)
g_clip = gpd.GeoDataFrame(geometry=cand.geometry.values, crs=bh.crs, index=cand.index)
cand["area_original_km2"] = cu.area_em_utm(g_orig).values
cand["area_clipada_km2"] = cu.area_em_utm(g_clip).values
cand["frac_dentro"] = (cand["area_clipada_km2"] / cand["area_original_km2"]).clip(0, 1)


def classe(r):
    if r["frac_dentro"] >= 0.999:
        return "interna"
    if r["frac_dentro"] >= THR_FRAC_BORDA and r["area_clipada_km2"] >= THR_AREA_MIN_KM2:
        return "borda_ok"
    return "sliver"


cand["grupo"] = cand.apply(classe, axis=1)
cand["cobacia"] = cand["cobacia"].astype(str)
cand = cand.drop(columns=["geom_original"])
print("pecas:", len(cand), cand.grupo.value_counts().to_dict(), f"{time.time()-t0:.0f}s")

# --------------------------------------------------------------------------- 4) fusao (regra do 20), como no j01
by = {r.cobacia: r for r in cand.itertuples()}
dest_a: dict[str, str] = {}
for r in cand.itertuples():
    if r.grupo != "sliver":
        continue
    atual, depth = r.cobacia, 0
    while depth < 15:
        pai = atual[:-1] if len(atual) > 1 else ""
        if not pai or pai not in by:
            break
        if by[pai].grupo != "sliver":
            dest_a[r.cobacia] = pai
            break
        if pai in dest_a:
            dest_a[r.cobacia] = dest_a[pai]
            break
        atual = pai
        depth += 1
dest_b: dict[str, str] = {}
orf = cand[(cand.grupo == "sliver") & (~cand.cobacia.isin(dest_a))]
nao = cand[cand.grupo != "sliver"]
for s in orf.itertuples():
    best, share = None, 0.0
    for v in nao.itertuples():
        inter = s.geometry.intersection(v.geometry.boundary)
        sh = inter.length if not inter.is_empty else 0.0
        if sh > share:
            best, share = v.cobacia, sh
    if best is None and not nao.empty:
        best = nao.iloc[nao["area_clipada_km2"].argmax()].cobacia
    if best is not None:
        dest_b[s.cobacia] = best
mapa = {c: c for c in cand.cobacia}
mapa.update(dest_a)
mapa.update(dest_b)
cand["cobacia_merged"] = cand.cobacia.map(mapa)
cand["passada"] = np.where(cand.grupo != "sliver", "propria", np.where(cand.cobacia.isin(dest_a), "A", np.where(cand.cobacia.isin(dest_b), "B", "orfa")))
n_orf = int((cand.grupo == "sliver").sum()) - len(dest_a) - len(dest_b)
print("passada A", len(dest_a), "passada B", len(dest_b), "orfaos", n_orf)

linhas = []
for cm, g in cand.groupby("cobacia_merged"):
    linhas.append({"bacia_mae_codigo": COD, "cobacia_merged": cm, "cobacia_originais": ",".join(g.cobacia),
                   "n_originais": len(g), "area_clipada_km2": float(g.area_clipada_km2.sum()),
                   "flag_merge_borda": len(g) > 1, "geometry": unary_union(g.geometry.values)})
ot = gpd.GeoDataFrame(linhas, crs=bh.crs).sort_values("cobacia_merged").reset_index(drop=True)
print("unidades consolidadas (reconstrucao):", len(ot), f"{time.time()-t0:.0f}s")

# --------------------------------------------------------------------------- 1a) contra a tabela do CABra-H
tab = pd.read_csv(TAB, dtype={"bacia_mae_codigo": str, "cobacia_merged": str})
tab = tab[["cobacia_merged", "area_clipada_km2", "n_originais"]].copy()
s_rec, s_tab = set(ot.cobacia_merged), set(tab.cobacia_merged)
cmp = ot[["cobacia_merged", "area_clipada_km2", "n_originais"]].merge(tab, on="cobacia_merged", how="outer", suffixes=("_rec", "_tab"))
cmp["dif_km2"] = (cmp.area_clipada_km2_rec - cmp.area_clipada_km2_tab).abs()
tol = np.maximum(0.01 * cmp.area_clipada_km2_tab, 0.01)
cmp["dentro_tol"] = cmp.dif_km2 <= tol
c1a = {"n_reconstruidas": int(len(ot)), "n_tabela": int(len(tab)), "conjuntos_iguais": s_rec == s_tab,
       "so_na_reconstrucao": sorted(s_rec - s_tab), "so_na_tabela": sorted(s_tab - s_rec),
       "n_fora_da_tolerancia": int((~cmp.dentro_tol.fillna(False)).sum()), "dif_max_km2": float(cmp.dif_km2.max()),
       "n_originais_iguais": bool((cmp.n_originais_rec == cmp.n_originais_tab).all()),
       "soma_n_originais_tabela": int(tab.n_originais.sum())}
c1a["passa"] = bool(s_rec == s_tab and cmp.dentro_tol.all() and c1a["n_originais_iguais"])
rel["criterio_1a"] = c1a
print("1a", c1a)

# --------------------------------------------------------------------------- 1b) pecas do P1 = pecas da reconstrucao
s_p1, s_pc = set(p1.cobacia), set(cand.cobacia)
c1b = {"n_pecas_p1": int(len(p1)), "n_pecas_reconstrucao": int(len(cand)), "conjuntos_iguais": s_p1 == s_pc,
       "so_no_p1": sorted(s_p1 - s_pc), "so_na_reconstrucao": sorted(s_pc - s_p1),
       "duplicadas_p1": int(p1.cobacia.duplicated().sum()), "duplicadas_reconstrucao": int(cand.cobacia.duplicated().sum())}
c1b["passa"] = bool(c1b["conjuntos_iguais"] and c1b["duplicadas_p1"] == 0 and c1b["duplicadas_reconstrucao"] == 0)
rel["criterio_1b"] = c1b
print("1b", c1b)
if not (c1a["passa"] and c1b["passa"]):
    L.salvar_json(EST / "relatorio_e01_unidades.json", rel)
    raise SystemExit("1a ou 1b nao passou; investigar antes de seguir")

# --------------------------------------------------------------------------- 1c) area peca a peca (EPSG:31983)
rec = gpd.GeoDataFrame(cand[["cobacia", "grupo", "passada", "frac_dentro", "area_original_km2", "area_clipada_km2", "cobacia_merged"]],
                       geometry=cand.geometry.values, crs=bh.crs).to_crs(EPSG)
rec["area_rec_km2"] = rec.area.values / 1e6
rec_i = rec.set_index("cobacia")
p1e = p1.to_crs(EPSG)
sd_pc = np.array([p1e.geometry.iloc[i].symmetric_difference(rec_i.geometry.loc[c]).area / 1e6 for i, c in enumerate(p1e.cobacia)])
mp = pd.DataFrame({"idx_p1": np.arange(len(p1)), "cobacia": p1.cobacia.values, "area_p1_km2": p1.area_p1_km2.values, "area_h5_km2": area_h5})
mp = mp.merge(rec_i[["grupo", "passada", "frac_dentro", "area_clipada_km2", "area_rec_km2", "cobacia_merged"]].reset_index(), on="cobacia", how="left")
assert list(mp.cobacia) == list(p1.cobacia)
mp["dif_simetrica_km2"] = sd_pc
d_pc = (mp.area_p1_km2 - mp.area_rec_km2).abs()
tol_pc = np.maximum(0.01 * mp.area_rec_km2, 0.01)
c1c = {"n": int(len(mp)), "n_fora_da_tolerancia": int((d_pc > tol_pc).sum()), "dif_area_max_km2": float(d_pc.max()),
       "dif_area_rel_max": float((d_pc / mp.area_rec_km2).max()), "dif_area_soma_abs_km2": float(d_pc.sum()),
       "dif_simetrica_max_km2": float(sd_pc.max()), "dif_simetrica_soma_km2": float(sd_pc.sum()),
       "dif_area_p1_vs_area_clipada_cabrah_max_km2": float((mp.area_p1_km2 - mp.area_clipada_km2).abs().max())}
c1c["passa"] = bool(c1c["n_fora_da_tolerancia"] == 0)
rel["criterio_1c"] = c1c
print("1c", c1c, f"{time.time()-t0:.0f}s")

# --------------------------------------------------------------------------- 1d) unidades = uniao das pecas do P1
p1e["cobacia_merged"] = p1e.cobacia.map(mapa)
p1e["area_p1_km2"] = p1.area_p1_km2.values
lin_u = []
for cm, g in p1e.groupby("cobacia_merged"):
    lin_u.append({"cobacia_merged": cm, "cobacia_originais": ",".join(sorted(g.cobacia)), "n_originais": len(g),
                  "area_pecas_km2": float(g.area_p1_km2.sum()), "geometry": unary_union(g.geometry.values)})
un = gpd.GeoDataFrame(lin_u, crs=p1e.crs).sort_values("cobacia_merged").reset_index(drop=True)
un["area_km2"] = un.area.values / 1e6
un = un.merge(tab.rename(columns={"area_clipada_km2": "area_clipada_km2_tab", "n_originais": "n_originais_tab"}), on="cobacia_merged", how="left")
d_u1 = (un.area_km2 - un.area_pecas_km2).abs()
d_u2 = (un.area_km2 - un.area_clipada_km2_tab).abs()
tol_u2 = np.maximum(0.01 * un.area_clipada_km2_tab, 0.01)
c1d = {"n_unidades": int(len(un)), "conjunto_igual_tabela": set(un.cobacia_merged) == s_tab,
       "n_originais_iguais_tabela": bool((un.n_originais == un.n_originais_tab).all()),
       "max_dif_area_uniao_vs_soma_pecas_km2": float(d_u1.max()), "max_dif_area_vs_tabela_km2": float(d_u2.max()),
       "n_fora_tolerancia_tabela": int((d_u2 > tol_u2).sum()), "geometrias_validas": bool(un.is_valid.all()),
       "tipos_geometria": un.geom_type.value_counts().to_dict()}
c1d["passa"] = bool(c1d["conjunto_igual_tabela"] and c1d["n_originais_iguais_tabela"] and c1d["max_dif_area_uniao_vs_soma_pecas_km2"] <= 1e-6
                    and c1d["n_fora_tolerancia_tabela"] == 0)
rel["criterio_1d"] = c1d
print("1d", c1d, f"{time.time()-t0:.0f}s")

# --------------------------------------------------------------------------- 1e) areas totais
soma_182 = float(un.area_km2.sum())
soma_245 = float(p1.area_p1_km2.sum())
soma_rec = float(rec.area_rec_km2.sum())
uni_245 = float(unary_union(p1e.geometry.values).area / 1e6)
uni_182 = float(unary_union(un.geometry.values).area / 1e6)
inc_cabrah = (area_pol["utm_centroide_cabrah"] - float(cand.area_clipada_km2.sum())) / area_pol["utm_centroide_cabrah"] * 100
c1e = {"soma_182_km2": soma_182, "soma_245_p1_km2": soma_245, "area_total_km2_h5": area_tot_h5, "soma_245_h5_km2": float(area_h5.sum()),
       "uniao_245_km2": uni_245, "uniao_182_km2": uni_182, "soma_pecas_reconstruidas_31983_km2": soma_rec,
       "soma_area_clipada_cabrah_km2": float(cand.area_clipada_km2.sum()), "area_poligono": area_pol,
       "dif_182_vs_245_km2": soma_182 - soma_245, "dif_182_vs_h5_km2": soma_182 - area_tot_h5,
       "dif_reconstrucao_vs_p1_pct": (soma_rec - area_tot_h5) / area_tot_h5 * 100,
       "inconsistencia_borda_cabrah_pct": inc_cabrah,
       "sobreposicao_245_km2": soma_245 - uni_245, "sobreposicao_182_km2": soma_182 - uni_182}
c1e["passa"] = bool(abs(c1e["dif_182_vs_245_km2"]) <= 1e-6 and abs(c1e["dif_182_vs_h5_km2"]) <= 1e-3
                    and abs(c1e["dif_reconstrucao_vs_p1_pct"]) <= 0.1 and abs(inc_cabrah) <= 0.5)
rel["criterio_1e"] = c1e
print("1e", c1e)

# --------------------------------------------------------------------------- 1f) contagens
rel["criterio_1f"] = {"pecas_por_classe": cand.grupo.value_counts().to_dict(), "passada_a": len(dest_a), "passada_b": len(dest_b), "orfaos": n_orf,
                      "unidades_182": {"min_km2": float(un.area_km2.min()), "mediana_km2": float(un.area_km2.median()), "media_km2": float(un.area_km2.mean()),
                                       "max_km2": float(un.area_km2.max()), "n_abaixo_1km2": int((un.area_km2 < 1).sum()),
                                       "fracao_area_abaixo_1km2": float(un.area_km2[un.area_km2 < 1].sum() / soma_182),
                                       "n_com_fusao": int((un.n_originais > 1).sum()), "max_pecas_por_unidade": int(un.n_originais.max())},
                      "regra_p1_sem_fusao_245": {"n": int(len(p1)), "n_abaixo_1km2": int((p1.area_p1_km2 < 1).sum()),
                                                 "fracao_area_abaixo_1km2": float(p1.area_p1_km2[p1.area_p1_km2 < 1].sum() / soma_245)}}
print("1f", rel["criterio_1f"])

# --------------------------------------------------------------------------- gravar
idx_un = {c: i for i, c in enumerate(un.cobacia_merged)}
mp["idx_unidade"] = mp.cobacia_merged.map(idx_un).astype(int)
mp = mp[["idx_p1", "cobacia", "area_h5_km2", "area_p1_km2", "area_rec_km2", "area_clipada_km2", "dif_simetrica_km2", "frac_dentro",
         "grupo", "passada", "cobacia_merged", "idx_unidade"]]
mp.to_csv(EST / "mapa_pecas_unidades_58585000.csv", index=False)
cand.to_file(INS / "bhae_pecas_58585000.gpkg", driver="GPKG", layer="pecas")
cmp.to_csv(INS / "conferencia_unidades_vs_cabrah.csv", index=False)
un[["cobacia_merged", "cobacia_originais", "n_originais", "area_km2", "geometry"]].to_file(EST / "ottobacias_58585000.gpkg", driver="GPKG", layer="ottobacias")
rel["passa_todos"] = bool(c0d["passa"] and c1a["passa"] and c1b["passa"] and c1c["passa"] and c1d["passa"] and c1e["passa"])
L.salvar_json(EST / "relatorio_e01_unidades.json", rel)
print("passa todos:", rel["passa_todos"])
print("ok", f"{time.time()-t0:.0f}s")
