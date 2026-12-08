"""Fig. 1 (fig_area_estudo) da nova versao do Paper 1: Preto e Jacare-Guacu (JG).

Adaptado de D:/Artigo_JOH/scripts_revisao/figuras_rodada7/mapa_localizacao_rodada7.py (congelado,
nao editado). Mesmo padrao visual: hipsometria ANADEM com relevo sombreado (rampa 'terrain'
cortada em 0,25), unidades (halo branco + linha escura), rede de drenagem azul com espessura
pela area drenada, estacao como estrela vermelha, postos como triangulos azuis (escuro dentro,
claro fora do contorno), divisa RJ/MG tracejada (so no Preto), contorno da bacia em preto, ticks
em km sem titulo de eixo, legenda em duas colunas, largura de 345 pt (\\linewidth em modo review).

O que mudou em relacao a rodada 7 (ver LEIA-ME.md): duas bacias (painel a Preto, b JG) e
localizacao (c) na America do Sul com as duas; unidades = 182 (Preto) e 137 (JG) da nova versao;
relevo e drenagem das duas bacias vindos do mesmo insumo (ANADEM v1 do CABra-H, 30 m, com a
rede D8 a partir da acumulacao fluxo, area >= 60 km2); postos = os da rede que monta a chuva
V2c_P / V2c3 (volume diario), nao os pluviometros do IDW horario da submissao.

Rodar (de qualquer pasta; nada e gravado fora de ../saida):
  GDAL_PAM_ENABLED=NO uv run --no-project --with matplotlib --with geopandas --with rasterio \
     --with h5py --with numpy --with pandas --with pyarrow python fig1_area_estudo.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource, Normalize
from matplotlib.lines import Line2D
from rasterio.features import geometry_mask
from rasterio.transform import Affine

warnings.filterwarnings("ignore")
matplotlib.rcParams["lines.scale_dashes"] = False

NV = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
SAIDA = NV / "figuras" / "saida"
SAIDA.mkdir(parents=True, exist_ok=True)
RODADA7_ROOT = Path(r"D:\TTD_SCS_LSTM")  # so leitura: limites estaduais e contornos de pais
UF = RODADA7_ROOT / "data/raw/mapa_localizacao/BR_UF_2025/BR_UF_2025.shp"
NE_CANDIDATOS = [
    RODADA7_ROOT / ".venv/Lib/site-packages/pyogrio/tests/fixtures/naturalearth_lowres/naturalearth_lowres.shp",
]

CRS_UTM = 31983  # SIRGAS 2000 / UTM 23S, a zona dos rasters das duas bacias
CRS_GEO = 4326

BACIAS = {
    "preto": dict(
        codigo="58585000",
        gpkg=NV / "preto_dados/estaticos/ottobacias_58585000.gpkg",
        dem=NV / "jg_dados/insumos/58585000_dem_cabrah.tif",
        facc=NV / "jg_dados/insumos/58585000_facc_cabrah.tif",
        pntr=NV / "jg_dados/insumos/58585000_pntr_cabrah.tif",
        est=(-43.5589, -22.0844),  # estacao fluviometrica 58585000 (mesma da rodada 7)
        rede=NV / "preto_dados/chuva_v2c/rede_final_v2c_58585000.parquet",
        meta=NV / "preto_dados/chuva_v2c/fonte_universo_58585000.csv",
    ),
    "jg": dict(
        codigo="62776800",
        gpkg=NV / "jg_dados/estaticos/ottobacias_62776800.gpkg",
        dem=NV / "jg_dados/insumos/62776800_dem_cabrah.tif",
        facc=NV / "jg_dados/insumos/62776800_facc_cabrah.tif",
        pntr=NV / "jg_dados/insumos/62776800_pntr_cabrah.tif",
        est=(-48.4917, -21.8494),  # inventario da ANA (j04_terreno_jg.py, EST_ANA)
        rede=NV / "jg_dados/chuva/v2c3/rede_final_v2c3_62776800.parquet",
        meta=NV / "jg_dados/chuva/v2c3/meta_rede_v2c_62776800.parquet",
    ),
}
AREA_DREN_MIN_KM2 = 60.0  # mesmo corte da rodada 7 (nuareamont >= 60)

# Cores da rodada 7
C_BACIA = "#1a1a1a"
C_POSTO_IN = "#08519c"
C_POSTO_OUT = "#3182bd"
C_EST = "#d7191c"
C_RIO = "#2166ac"
C_DIVISA = "#333333"

FIG_W_IN = 345.0 / 72.0
TICK_FS = 7.5
LEG_FS = 7.5

# whitebox d8_pointer: valor -> (d_linha, d_coluna)
D8 = {1: (-1, 1), 2: (0, 1), 4: (1, 1), 8: (1, 0), 16: (1, -1), 32: (0, -1), 64: (-1, -1), 128: (-1, 0)}


def km_fmt(v, _):
    return f"{v / 1000:.0f}"


def carregar_bacia(cfg):
    """Unidades (UTM 23S), contorno dissolvido, postos da rede e estacao."""
    un = gpd.read_file(cfg["gpkg"]).to_crs(CRS_UTM)
    contorno = un.dissolve()
    contorno["geometry"] = contorno.geometry.buffer(0)
    est = gpd.GeoSeries(gpd.points_from_xy([cfg["est"][0]], [cfg["est"][1]]), crs=CRS_GEO).to_crs(CRS_UTM)
    # postos: colunas da rede final (volume diario da forcante), com coordenadas do cadastro
    rede = pd.read_parquet(cfg["rede"])
    cols = [str(c) for c in rede.columns]
    meta = pd.read_parquet(cfg["meta"]) if str(cfg["meta"]).endswith("parquet") else pd.read_csv(cfg["meta"])
    meta["codigo"] = meta["codigo"].astype(str).map(lambda c: c.zfill(8) if c.isdigit() else c)
    m = meta[meta["codigo"].isin(cols)].drop_duplicates("codigo")
    assert len(m) == len(cols), (cfg["codigo"], len(m), len(cols), set(cols) - set(m["codigo"]))
    g = gpd.GeoDataFrame(m[["codigo", "lat", "lon"]], geometry=gpd.points_from_xy(m["lon"], m["lat"]), crs=CRS_GEO).to_crs(CRS_UTM)
    g["dentro"] = g.within(contorno.geometry.iloc[0])
    return un, contorno, est, g


def hipsometria(ax, cfg, contorno, fator=2):
    """DEM recortado pelo contorno, bloco medio `fator` x `fator` (60 m) e relevo sombreado."""
    with rasterio.open(cfg["dem"]) as src:
        dem = src.read(1).astype("float64")
        nod = src.nodata
        tr = src.transform
    dem[dem == nod] = np.nan
    msk = geometry_mask([contorno.geometry.iloc[0]], out_shape=dem.shape, transform=tr, invert=True)
    dem[~msk] = np.nan
    # recorte ao retangulo util
    rr, cc = np.where(np.isfinite(dem))
    r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    dem = dem[r0:r1, c0:c1]
    left = tr.c + c0 * tr.a
    top = tr.f + r0 * tr.e
    # bloco medio
    nr, nc = (dem.shape[0] // fator) * fator, (dem.shape[1] // fator) * fator
    blk = dem[:nr, :nc].reshape(nr // fator, fator, nc // fator, fator)
    with np.errstate(all="ignore"):
        el = np.nanmean(blk, axis=(1, 3))
    dx = abs(tr.a) * fator
    valid = np.isfinite(el)
    vmin = float(np.nanpercentile(el, 1))
    vmax = float(np.nanmax(el))
    base = plt.get_cmap("terrain")
    cmap = mcolors.LinearSegmentedColormap.from_list("hypso", base(np.linspace(0.25, 1.0, 256)))
    norm = Normalize(vmin=vmin, vmax=vmax)
    ls = LightSource(azdeg=315, altdeg=45)
    filled = np.where(valid, el, vmin)
    rgb = ls.shade(filled, cmap=cmap, norm=norm, blend_mode="soft", vert_exag=3, dx=dx, dy=dx)
    if rgb.shape[-1] == 3:
        rgb = np.dstack([rgb, np.ones(rgb.shape[:2])])
    rgb[..., 3] = np.where(valid, 1.0, 0.0)
    right = left + el.shape[1] * dx
    bottom = top - el.shape[0] * dx
    ax.imshow(rgb, extent=[left, right, bottom, top], origin="upper", interpolation="bilinear", zorder=1)
    return norm, cmap, (vmin, vmax)


def drenagem(cfg, contorno):
    """Rede D8 (acumulacao >= 60 km2) dentro do contorno: segmentos centro a centro seguindo o ponteiro."""
    with rasterio.open(cfg["facc"]) as sf, rasterio.open(cfg["pntr"]) as sp:
        facc = sf.read(1).astype("float64")
        pntr = sp.read(1)
        tr = sf.transform
    facc[facc < 0] = np.nan
    dentro = geometry_mask([contorno.geometry.iloc[0]], out_shape=facc.shape, transform=tr, invert=True)
    cel = 900.0  # m2 por celula de 30 m
    area_km2 = (facc + 1.0) * cel / 1e6
    sel = np.isfinite(area_km2) & (area_km2 >= AREA_DREN_MIN_KM2) & dentro & (pntr > 0)
    rr, cc = np.where(sel)
    segs, areas = [], []
    for r, c in zip(rr, cc):
        d = D8.get(int(pntr[r, c]))
        if d is None:
            continue
        r2, c2 = r + d[0], c + d[1]
        if not (0 <= r2 < facc.shape[0] and 0 <= c2 < facc.shape[1]):
            continue
        x1, y1 = tr.c + (c + 0.5) * tr.a, tr.f + (r + 0.5) * tr.e
        x2, y2 = tr.c + (c2 + 0.5) * tr.a, tr.f + (r2 + 0.5) * tr.e
        segs.append([(x1, y1), (x2, y2)])
        areas.append(area_km2[r, c])
    areas = np.asarray(areas)
    # conferencia do ponteiro: a acumulacao a jusante tem de crescer
    cresce = np.mean([facc[r + D8[int(pntr[r, c])][0], c + D8[int(pntr[r, c])][1]] >= facc[r, c]
                      for r, c in list(zip(rr, cc))[:5000]
                      if 0 <= r + D8[int(pntr[r, c])][0] < facc.shape[0] and 0 <= c + D8[int(pntr[r, c])][1] < facc.shape[1]])
    print(f"  drenagem {cfg['codigo']}: {len(segs)} segmentos, area max {areas.max():.0f} km2, jusante >= montante em {cresce:.3f}")
    return segs, areas


def lw_area(area, amin, amax, lo, hi):
    a = (np.sqrt(np.clip(area, amin, amax)) - np.sqrt(amin)) / (np.sqrt(amax) - np.sqrt(amin))
    return lo + a * (hi - lo)


def divisa_rj_mg():
    uf = gpd.read_file(UF).to_crs(CRS_GEO)
    rj = uf[uf["SIGLA_UF"] == "RJ"].geometry.union_all()
    mg = uf[uf["SIGLA_UF"] == "MG"].geometry.union_all()
    return uf, gpd.GeoSeries([rj.boundary.intersection(mg.boundary)], crs=CRS_GEO)


def seta_norte(ax, x, y, tam, lw=1.3, fs=8):
    ax.annotate("", xy=(x, y + tam), xytext=(x, y), xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="k", lw=lw, mutation_scale=13), zorder=10)
    ax.text(x, y + tam + 0.012, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=fs, zorder=10)


def extensao(contorno, postos, pad_fx=0.012, pad_fy=0.04):
    b = contorno.total_bounds
    p = postos.total_bounds
    minx, miny = min(b[0], p[0]), min(b[1], p[1])
    maxx, maxy = max(b[2], p[2]), max(b[3], p[3])
    px, py = (maxx - minx) * pad_fx, (maxy - miny) * pad_fy
    return minx - px, maxx + px, miny - py, maxy + py


def painel_mapa(ax, nome, cfg, dados, extra_divisa=None, uf=None):
    un, contorno, est, postos = dados
    norm, cmap, rng = hipsometria(ax, cfg, contorno)
    un.boundary.plot(ax=ax, color="white", linewidth=0.55, alpha=0.40, zorder=1.9)
    un.boundary.plot(ax=ax, color="0.15", linewidth=0.22, alpha=0.72, zorder=2.0)
    segs, areas = drenagem(cfg, contorno)
    amax = float(areas.max())
    lws = lw_area(areas, AREA_DREN_MIN_KM2, amax, 0.30, 1.10)
    # classes de largura (4) para poucos LineCollections
    cls = np.digitize(lws, np.linspace(0.30, 1.10, 5)[1:-1])
    for k in range(4):
        idx = np.where(cls == k)[0]
        if len(idx):
            w = float(np.mean(lws[idx]))
            ax.add_collection(LineCollection([segs[i] for i in idx], colors=C_RIO, linewidths=w, alpha=0.85,
                                             capstyle="round", zorder=3))
    if extra_divisa is not None:
        d = extra_divisa.to_crs(CRS_UTM)
        # a divisa vem em muitas partes curtas, e cada parte reinicia o traco (sai como linha cheia):
        # funde as partes e desenha cada linha continua com ax.plot
        from shapely.ops import linemerge
        gm = linemerge(d.geometry.iloc[0])
        partes = list(gm.geoms) if hasattr(gm, "geoms") else [gm]
        # tracos em pontos (lines.scale_dashes=False): periodo de 7,5 pt; halo branco tracejado com o mesmo periodo
        for ln in partes:
            xs, ys = ln.xy
            ax.plot(xs, ys, color="white", lw=1.6, ls=(-0.5, (5.5, 2.0)), alpha=0.7, zorder=3.4)
            ax.plot(xs, ys, color=C_DIVISA, lw=1.0, ls=(0, (4.5, 3.0)), zorder=3.5)
        for sig in ("MG", "RJ"):
            porc = gpd.overlay(contorno[["geometry"]], uf.to_crs(CRS_UTM)[uf["SIGLA_UF"] == sig][["geometry"]], how="intersection")
            if len(porc):
                pt = porc.geometry.union_all().representative_point()
                ax.text(pt.x, pt.y, sig, fontsize=9, fontweight="bold", color="0.12", ha="center", va="center", zorder=8,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="0.5", alpha=0.72))
    contorno.boundary.plot(ax=ax, color=C_BACIA, linewidth=1.2, zorder=4)
    p_out, p_in = postos[~postos["dentro"]], postos[postos["dentro"]]
    p_out.plot(ax=ax, marker="^", color=C_POSTO_OUT, edgecolor="white", markersize=24, linewidth=0.45, zorder=5.5)
    est.plot(ax=ax, marker="*", color=C_EST, edgecolor="k", markersize=150, linewidth=0.6, zorder=7)
    p_in.plot(ax=ax, marker="^", color=C_POSTO_IN, edgecolor="white", markersize=36, linewidth=0.5, zorder=8)
    return norm, cmap, rng


def main():
    cfgs = BACIAS
    dados = {k: carregar_bacia(c) for k, c in cfgs.items()}
    for k, (un, ct, est, ps) in dados.items():
        print(f"{k}: {len(un)} unidades, area {un.geometry.area.sum() / 1e6:.1f} km2, postos {len(ps)} "
              f"(dentro {int(ps['dentro'].sum())}, fora {int((~ps['dentro']).sum())})")
    uf, divisa = divisa_rj_mg()

    ext = {k: extensao(d[1], d[3]) for k, d in dados.items()}
    razao = {k: (e[1] - e[0]) / (e[3] - e[2]) for k, e in ext.items()}

    # --- geometria (polegadas, 1:1 com o papel) ---
    ren_fig = plt.figure(figsize=(FIG_W_IN, 6))
    ren = ren_fig.canvas.get_renderer()
    tmp = [ren_fig.text(0, 0, "7580", fontsize=TICK_FS)]
    w_ytick = tmp[0].get_window_extent(ren).width / ren_fig.dpi
    plt.close(ren_fig)
    esq_in = w_ytick + (2.0 + 1.0 + 1.0) / 72.0
    dir_in = 0.03
    h_tit, h_gap, h_xt = 0.17, 0.10, 0.17
    w_a = FIG_W_IN - esq_in - dir_in
    h_a = w_a / razao["preto"]
    # linha de baixo: JG (b) a esquerda, America do Sul (c) a direita
    w_c = 1.62
    gap_bc = 0.32
    w_b = FIG_W_IN - esq_in - dir_in - w_c - gap_bc
    h_b = w_b / razao["jg"]
    h_row2 = max(h_b, 2.35)
    h_leg = 0.84
    H = h_tit + h_a + h_xt + h_gap + h_tit + h_row2 + h_xt + h_gap + h_leg + 0.03
    fig = plt.figure(figsize=(FIG_W_IN, H))

    def ax_in(x, y_top, w, h):
        return fig.add_axes([x / FIG_W_IN, 1 - (y_top + h) / H, w / FIG_W_IN, h / H])

    y = h_tit
    ax_a = ax_in(esq_in, y, w_a, h_a)
    y += h_a + h_xt + h_gap + h_tit
    ax_b = ax_in(esq_in, y, w_b, h_b)
    x_c = esq_in + w_b + gap_bc
    ax_c = ax_in(x_c, y, w_c, h_row2)
    y_leg = y + h_row2 + h_xt + h_gap
    ax_leg = fig.add_axes([0.01, 0.005, 0.98, h_leg / H])
    ax_leg.axis("off")

    # --- (a) Preto, (b) JG ---
    norm_a, cmap_a, rng_a = painel_mapa(ax_a, "preto", cfgs["preto"], dados["preto"], extra_divisa=divisa, uf=uf)
    norm_b, cmap_b, rng_b = painel_mapa(ax_b, "jg", cfgs["jg"], dados["jg"])
    for ax, k in ((ax_a, "preto"), (ax_b, "jg")):
        e = ext[k]
        ax.set_xlim(e[0], e[1])
        ax.set_ylim(e[2], e[3])
        ax.set_aspect("equal", adjustable="datalim")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(km_fmt))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(km_fmt))
        ax.tick_params(labelsize=TICK_FS, length=2.0, pad=1.0)
    ax_a.set_title("(a) Preto River basin upstream of Manuel Duarte", loc="left", fontsize=8.5, fontweight="bold", pad=3)
    ax_b.set_title("(b) Jacaré-Guaçu River basin upstream of\nGavião Peixoto", loc="left", fontsize=8.5,
                   fontweight="bold", pad=3, linespacing=1.05)
    seta_norte(ax_a, 0.972, 0.30, 0.11)
    seta_norte(ax_b, 0.93, 0.80, 0.11)

    # barras de cor (uma por bacia: as amplitudes de relevo diferem)
    for ax, norm, cmap, rect, ticks in (
        (ax_a, norm_a, cmap_a, (0.730, 0.19, 0.215, 0.032), [500, 1500, 2500]),
        (ax_b, norm_b, cmap_b, (0.04, 0.085, 0.30, 0.030), [500, 750, 1000]),
    ):
        cax = ax.inset_axes(list(rect))
        cb = plt.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
        cb.ax.xaxis.set_label_position("top")
        cb.set_label("Elevation (m)", fontsize=TICK_FS, labelpad=2)
        cb.set_ticks(ticks)
        cb.ax.tick_params(labelsize=TICK_FS, length=2, pad=1.2)
        cb.outline.set_linewidth(0.5)

    # --- (c) America do Sul ---
    ne = next((p for p in NE_CANDIDATOS if p.exists()), None)
    world = gpd.read_file(ne)
    sa = world[world["continent"] == "South America"].to_crs(CRS_GEO)
    br = world[world["name"] == "Brazil"].to_crs(CRS_GEO)
    sa.plot(ax=ax_c, color="#f2f2f2", edgecolor="#9a9a9a", linewidth=0.3)
    br.plot(ax=ax_c, color="#cfe0cf", edgecolor="#4d4d4d", linewidth=0.5)
    for k, lab, dx, dy in (("preto", "a", 4.2, 2.2), ("jg", "b", -4.2, 2.6)):
        lon, lat = cfgs[k]["est"]
        ax_c.plot(lon, lat, marker="o", color=C_EST, markersize=4.6, markeredgecolor="k", markeredgewidth=0.5, zorder=5)
        ax_c.text(lon + dx, lat + dy, lab, fontsize=8, fontweight="bold", ha="center", va="center", zorder=6)
    sb = sa.total_bounds
    ax_c.set_xlim(sb[0] - 1, sb[2] + 1)
    ax_c.set_ylim(sb[1] - 1, sb[3] + 1)
    ax_c.set_aspect(1.0 / np.cos(np.radians(20)), adjustable="datalim")
    ax_c.set_xticks([])
    ax_c.set_yticks([])
    for s in ax_c.spines.values():
        s.set_edgecolor("0.35")
        s.set_linewidth(0.7)
    ax_c.set_title("(c) South America", loc="left", fontsize=8.5, fontweight="bold", pad=3)

    for ax_ in (ax_a, ax_b, ax_c):  # geopandas poe rotulos de eixo da CRS; o datum vai na legenda do .tex
        ax_.set_xlabel("")
        ax_.set_ylabel("")

    # --- legenda ---
    handles = [
        Line2D([0], [0], marker="*", color="none", markerfacecolor=C_EST, markeredgecolor="k", markersize=11),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=C_POSTO_IN, markeredgecolor="white", markersize=7),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=C_POSTO_OUT, markeredgecolor="white", markersize=6),
        Line2D([0], [0], color=C_BACIA, lw=1.4),
        Line2D([0], [0], color=C_RIO, lw=1.4),
        Line2D([0], [0], color="0.15", lw=0.8),
        Line2D([0], [0], color=C_DIVISA, lw=1.0, linestyle=(0, (4.5, 3.0))),
    ]
    labels = [
        "Gauging station",
        "Rain gauge inside the catchment",
        "Rain gauge outside the catchment",
        "Catchment boundary",
        "Drainage network",
        "Sub-catchments (182 in a, 137 in b)",
        "RJ/MG state border (a)",
    ]
    ax_leg.legend(handles, labels, loc="center", ncol=2, fontsize=LEG_FS, framealpha=1.0, edgecolor="0.6",
                  borderpad=0.5, handletextpad=0.4, columnspacing=1.5, handlelength=2.0, labelspacing=0.45)

    for ext_ in ("png", "pdf"):
        kw = dict(dpi=600) if ext_ == "png" else {}
        fig.savefig(SAIDA / f"fig_area_estudo.{ext_}", bbox_inches="tight", pad_inches=0.01, facecolor="white", **kw)
    print(f"figura {FIG_W_IN:.2f} x {H:.2f} pol; razao a={razao['preto']:.2f} b={razao['jg']:.2f}")
    for k, d in dados.items():
        ps = d[3]
        print(k, "postos dentro:", int(ps["dentro"].sum()), "fora:", int((~ps["dentro"]).sum()))
    print(f"Salvo em {SAIDA}")


if __name__ == "__main__":
    main()
