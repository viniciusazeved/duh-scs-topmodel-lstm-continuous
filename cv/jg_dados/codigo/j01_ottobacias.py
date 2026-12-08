"""Etapa 1, passo 1: ottobacias da area de drenagem do 62776800 pela regra do CABra-H (scripts 19 e 20, copiados
em origem/09 e origem/10), conferidas contra a tabela ottobacias_tc.parquet do CABra-H (criterios 1a a 1c).

Entradas (so leitura): poligono ANADEM em bacias_anadem_424.gpkg (copia do CABra-H; SHA conferido contra o
original no G:), BHAE_CN2022.gpkg (D:\\Tensor_Hydro, leitura por bbox), ottobacias_tc.parquet (copia).
Saidas: jg_dados/insumos/ (poligono e pecas) e jg_dados/estaticos/ottobacias_62776800.gpkg e relatorio json.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
warnings.filterwarnings("ignore", category=UserWarning)
t0 = time.time()
COD = L.COD_JG
SCR = Path(r"<TEMP>\scratchpad\bacia2\cabrah_copia")
POL_COPIA = SCR / "bacias_anadem_424.gpkg"
POL_ORIG = Path(r"<CABRA_H_ROOT>\data\processed\bacias_anadem_424.gpkg")
TAB_COPIA = SCR / "ottobacias_tc.parquet"
TAB_ORIG = Path(r"<CABRA_H_ROOT>\data\processed\ottobacias_tc.parquet")
BHAE = Path(r"D:\Tensor_Hydro\Mapa_TTD_SCS_LSTM\BHAE_CN2022.gpkg")
INS = L.JG / "insumos"
EST = L.JG / "estaticos"
INS.mkdir(parents=True, exist_ok=True)
AREA_ANA = 2430.0
THR_FRAC_BORDA, THR_AREA_MIN_KM2 = 0.80, 0.5  # 19_ottobacias_clip.py L55 e L56
rel: dict = {"entradas": {}}

# --------------------------------------------------------------------------- 0) proveniencia das entradas
for nome, c, o in (("poligono", POL_COPIA, POL_ORIG), ("tabela_tc", TAB_COPIA, TAB_ORIG)):
    hc, ho = L.sha256(c), L.sha256(o)
    rel["entradas"][nome] = {"copia": str(c), "original": str(o), "sha256": hc, "copia_igual_original": hc == ho}
    print(nome, hc[:16], "igual ao original:", hc == ho, f"{time.time()-t0:.0f}s")
rel["entradas"]["bhae"] = {"arquivo": str(BHAE), "tamanho": BHAE.stat().st_size, "mtime": BHAE.stat().st_mtime}

# --------------------------------------------------------------------------- 1) poligono
bac = gpd.read_file(POL_COPIA)
bac["codigo"] = bac["codigo"].astype(str).str.zfill(8)
b = bac[bac.codigo == COD].copy()
assert len(b) == 1, f"poligono {COD} ausente ou duplicado"
print("poligono crs", bac.crs, "colunas", list(bac.columns))
geom_4326 = b.geometry.iloc[0]
b.to_file(INS / "poligono_62776800_anadem.gpkg", driver="GPKG")
cu = L.crs_utils_cabrah()
area_pol = {"utm_centroide_cabrah": float(cu.area_em_utm(b).iloc[0]), "epsg31982": float(b.to_crs(31982).area.iloc[0] / 1e6),
            "epsg31983": float(b.to_crs(31983).area.iloc[0] / 1e6), "atributo_area_delin_km2": float(b["area_delin_km2"].iloc[0]) if "area_delin_km2" in b else None}
rel["poligono"] = area_pol
print("area do poligono", area_pol)

# --------------------------------------------------------------------------- 2) BHAE por bbox (EPSG:4674)
info = pyogrio.read_info(BHAE)
campos = list(info["fields"])
print("BHAE crs", info["crs"], "campos", campos)
cols = [c for c in ["cobacia", "cotrecho", "cocursodag", "nuareacont", "nuareamont", "RH", "CN.Glo_cont", "CN1.Glo_med",
                    "CN2.Glo_med", "CN3.Glo_med", "CN2.ANA_med"] if c in campos]
bb = tuple(gpd.GeoSeries([geom_4326], crs=bac.crs).to_crs(info["crs"]).total_bounds)
bh = pyogrio.read_dataframe(BHAE, bbox=bb, columns=cols)
print("BHAE no bbox:", len(bh), f"{time.time()-t0:.0f}s")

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

# --------------------------------------------------------------------------- 4) fusao (regra do 20)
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
print("passada A", len(dest_a), "passada B", len(dest_b), "orfaos", int((cand.grupo == "sliver").sum()) - len(dest_a) - len(dest_b))

linhas = []
for cm, g in cand.groupby("cobacia_merged"):
    linhas.append({"bacia_mae_codigo": COD, "cobacia_merged": cm, "cobacia_originais": ",".join(g.cobacia),
                   "n_originais": len(g), "area_clipada_km2": float(g.area_clipada_km2.sum()),
                   "flag_merge_borda": len(g) > 1, "geometry": unary_union(g.geometry.values)})
ot = gpd.GeoDataFrame(linhas, crs=bh.crs).sort_values("cobacia_merged").reset_index(drop=True)
print("unidades consolidadas:", len(ot), f"{time.time()-t0:.0f}s")

# --------------------------------------------------------------------------- 5) criterios 1a a 1c
tab = pd.read_parquet(TAB_COPIA)
tab = tab[tab.bacia_mae_codigo.astype(str) == COD][["cobacia_merged", "area_clipada_km2", "n_originais"]].copy()
tab["cobacia_merged"] = tab.cobacia_merged.astype(str)
s_rec, s_tab = set(ot.cobacia_merged), set(tab.cobacia_merged)
cmp = ot[["cobacia_merged", "area_clipada_km2", "n_originais"]].merge(tab, on="cobacia_merged", how="outer", suffixes=("_rec", "_tab"))
cmp["dif_km2"] = (cmp.area_clipada_km2_rec - cmp.area_clipada_km2_tab).abs()
tol = np.maximum(0.01 * cmp.area_clipada_km2_tab, 0.01)
cmp["dentro_tol"] = cmp.dif_km2 <= tol
c1a = {"n_reconstruidas": len(ot), "n_tabela": len(tab), "conjuntos_iguais": s_rec == s_tab,
       "so_na_reconstrucao": sorted(s_rec - s_tab), "so_na_tabela": sorted(s_tab - s_rec),
       "n_fora_da_tolerancia": int((~cmp.dentro_tol.fillna(False)).sum()), "dif_max_km2": float(cmp.dif_km2.max()),
       "n_originais_iguais": bool((cmp.n_originais_rec == cmp.n_originais_tab).all()),
       "passa": bool(s_rec == s_tab and cmp.dentro_tol.all())}
ot31982 = ot.to_crs(31982)
ot["area_km2_31982"] = ot31982.area.values / 1e6
soma = float(ot.area_km2_31982.sum())
d_ana = (soma - AREA_ANA) / AREA_ANA * 100
c1b = {"soma_31982_km2": soma, "area_ana_km2": AREA_ANA, "dif_pct": d_ana,
       "veredito": "passa" if abs(d_ana) <= 1 else ("passa com nota" if abs(d_ana) <= 3 else "reprova")}
d_pol = (area_pol["epsg31982"] - soma) / area_pol["epsg31982"] * 100
c1c = {"area_poligono_31982_km2": area_pol["epsg31982"], "dif_pct": d_pol, "passa": abs(d_pol) <= 0.5,
       "soma_area_clipada_utm_centroide_km2": float(ot.area_clipada_km2.sum())}
rel.update({"pecas": int(len(cand)), "grupos": cand.grupo.value_counts().to_dict(), "passada_a": len(dest_a), "passada_b": len(dest_b),
            "criterio_1a": c1a, "criterio_1b": c1b, "criterio_1c": c1c,
            "area_unidades_km2": {"min": float(ot.area_km2_31982.min()), "mediana": float(ot.area_km2_31982.median()),
                                  "media": float(ot.area_km2_31982.mean()), "max": float(ot.area_km2_31982.max()),
                                  "n_abaixo_1km2": int((ot.area_km2_31982 < 1).sum()),
                                  "fracao_area_abaixo_1km2": float(ot.area_km2_31982[ot.area_km2_31982 < 1].sum() / soma)}})
print("1a", c1a)
print("1b", c1b)
print("1c", c1c)
print("areas", rel["area_unidades_km2"])

# regra do P1 (sem fusao), so informativo
p1 = cand.copy()
p1["area_km2_31982"] = p1.to_crs(31982).area.values / 1e6
rel["regra_p1_sem_fusao"] = {"n_pecas": int(len(p1)), "n_abaixo_1km2": int((p1.area_km2_31982 < 1).sum()),
                             "fracao_area_abaixo_1km2": float(p1.area_km2_31982[p1.area_km2_31982 < 1].sum() / p1.area_km2_31982.sum())}
print("regra do P1 (sem fusao):", rel["regra_p1_sem_fusao"])

# --------------------------------------------------------------------------- 6) gravar
cand.to_file(INS / "bhae_pecas_62776800.gpkg", driver="GPKG", layer="pecas")
ot.to_crs(31982).to_file(EST / "ottobacias_62776800.gpkg", driver="GPKG", layer="ottobacias")
cmp.to_csv(INS / "conferencia_ottobacias_vs_cabrah.csv", index=False)
L.salvar_json(EST / "relatorio_j01_ottobacias.json", rel)
print("ok", f"{time.time()-t0:.0f}s")
