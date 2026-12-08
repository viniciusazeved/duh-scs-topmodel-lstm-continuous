"""Funcoes comuns da etapa 1 do Preto (estaticos do 58585000 nas 182 unidades).

Copia da jg_dados/codigo/estaticos_lib.py (etapa 1 da JG) em que so mudam esta docstring e o bloco de constantes
(caminhos e codigo da bacia); o resto do modulo e igual ao da JG, conferido por AST no c00_copiar_origem.py.
As regras replicam, sem mudar parametro, o codigo de origem copiado em codigo/origem (ver ORIGEM.md):
- ottobacias: CABra-H 19_ottobacias_clip.py e 20_ottobacias_merge.py;
- TWI: o proprio twi.py do P1 (carregado da copia, mesmo SHA-256 do original);
- Tc: receita do P1 (notebook ArcGIS), funcao tc_p1, com o roteamento D8 do WhiteboxTools;
- Manning: process_lulc.py e calculate_tc_manning.py do P1.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
import sysconfig
from pathlib import Path

# O PostgreSQL/PostGIS desta maquina poe um PROJ_LIB global com proj.db antigo; aponta para o proj_data do
# rasterio do proprio ambiente (mesma correcao dos scripts do CABra-H), antes de importar rasterio/pyproj.
_site = Path(sysconfig.get_path("purelib"))
for _c in (_site / "rasterio" / "proj_data", _site / "pyproj" / "proj_dir" / "share" / "proj"):
    if (_c / "proj.db").exists():
        os.environ["PROJ_LIB"] = str(_c)
        os.environ["PROJ_DATA"] = str(_c)
        break

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize

RAIZ = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
PRETO = RAIZ / "preto_dados"
COD = "58585000"
EPSG_BACIA = 31983
ORIGEM = PRETO / "codigo" / "origem"


def sha256(p: Path | str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def carregar_modulo(nome: str, arquivo: Path):
    """Carrega um .py copiado em origem/ como modulo (o codigo usado e literalmente o da copia)."""
    spec = importlib.util.spec_from_file_location(nome, arquivo)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nome] = mod
    spec.loader.exec_module(mod)
    return mod


def twi_p1():
    """Modulo twi.py do P1 (copia identica ao original)."""
    return carregar_modulo("twi_p1", ORIGEM / "01_twi.py")


def crs_utils_cabrah():
    return carregar_modulo("crs_utils_cabrah", ORIGEM / "11_crs_utils.py")


# ----------------------------------------------------------------------------------------------- rasters
def ler_raster(p: Path):
    with rasterio.open(p) as s:
        return s.read(1), s.profile.copy(), s.transform, s.crs, s.nodata


def crs_real(perfil_crs, padrao: str = "EPSG:31983"):
    """Rasters do P1 e do CABra-H vem com LOCAL_CS rotulado UTM 23S, sem EPSG; assume o EPSG informado."""
    from pyproj import CRS as PCRS
    if perfil_crs is None or "LOCAL_CS" in perfil_crs.to_wkt():
        return PCRS.from_string(padrao)
    return PCRS.from_user_input(perfil_crs)


def rasterizar_indices(gdf: gpd.GeoDataFrame, forma, transform) -> np.ndarray:
    """Indice posicional da feicao por celula (centro da celula dentro), -1 fora. Mesma regra do twi.py."""
    return rasterize([(g, i) for i, g in enumerate(gdf.geometry)], out_shape=forma, transform=transform,
                     fill=-1, dtype=np.int32)


def media_zonal(valores: np.ndarray, idx: np.ndarray, n: int, valido: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Media e contagem por zona (idx 0..n-1) das celulas validas."""
    m = valido & (idx >= 0)
    soma = np.bincount(idx[m], weights=valores[m].astype(np.float64), minlength=n)
    cont = np.bincount(idx[m], minlength=n).astype(np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        med = soma / cont
    return med, cont


# ----------------------------------------------------------------------------------------------- WhiteboxTools
def wbt(dir_trab: Path):
    import whitebox
    w = whitebox.WhiteboxTools()
    w.set_working_dir(str(dir_trab))
    w.set_verbose_mode(False)
    return w


def terreno_rota_p1(dem_recortado: Path, saida: Path) -> dict[str, Path]:
    """Mesma sequencia do preparar_terreno do Neural-HBV-TTD (rasters do TWI do P1):
    fill_depressions -> d8_pointer -> slope (percent) -> d8_flow_accumulation (cells), com os padroes do WBT."""
    saida.mkdir(parents=True, exist_ok=True)
    local = saida / "dem_input.tif"
    if local.resolve() != dem_recortado.resolve():
        shutil.copy2(dem_recortado, local)
    w = wbt(saida)
    for nome, chamada in (
        ("dem_filled.tif", lambda: w.fill_depressions(local.name, "dem_filled.tif")),
        ("d8_pointer.tif", lambda: w.d8_pointer("dem_filled.tif", "d8_pointer.tif")),
        ("slope.tif", lambda: w.slope("dem_filled.tif", "slope.tif", units="percent")),
        ("flow_accumulation.tif", lambda: w.d8_flow_accumulation("dem_filled.tif", "flow_accumulation.tif", out_type="cells")),
    ):
        rc = chamada()
        if rc != 0 or not (saida / nome).exists():
            raise RuntimeError(f"WBT falhou em {nome} (rc={rc})")
    return {k: saida / f"{k}.tif" for k in ("dem_filled", "d8_pointer", "slope", "flow_accumulation")}


# ----------------------------------------------------------------------------------------------- Tc (M1)
V_BASE, B_EXP, V_MIN, V_MAX = 0.38, 0.8, 0.02, 3.0  # th2/06_calculate_tc.py


def velocidade_m1(slope_graus: np.ndarray, facc_cel: np.ndarray, valido: np.ndarray) -> np.ndarray:
    """Velocidade do Maidment modificado (th2/06_calculate_tc.py, linhas 172 a 199), mesma ordem de operacoes."""
    slope_percent = np.tan(np.radians(slope_graus.astype(np.float64))) * 100
    slope_percent = np.clip(slope_percent, 0.01, None)
    area_term = np.zeros(slope_graus.shape, dtype=np.float32)
    area_term[valido] = np.sqrt(slope_percent[valido]) * np.sqrt(facc_cel[valido])
    at_v = area_term[valido]
    mean_at = np.mean(at_v)
    vel = np.zeros(slope_graus.shape, dtype=np.float32)
    vel[valido] = V_BASE * (at_v ** B_EXP) / (mean_at ** B_EXP)
    vel[valido] = np.clip(vel[valido], V_MIN, V_MAX)
    return vel


def tc_m1(pntr_path: Path, slope_graus: np.ndarray, facc: np.ndarray, valido: np.ndarray, perfil: dict,
          dir_trab: Path, nome: str = "tc_m1") -> np.ndarray:
    """Tc = FlowLength a jusante ponderado por 1/V (WBT downslope_flowpath_length), como no th2."""
    vel = velocidade_m1(slope_graus, facc, valido)
    peso = np.zeros(vel.shape, dtype=np.float32)
    peso[valido] = 1.0 / vel[valido]
    nd = -9999.0
    peso[~valido] = nd
    prof = {"driver": "GTiff", "dtype": "float32", "width": perfil["width"], "height": perfil["height"], "count": 1,
            "crs": perfil["crs"], "transform": perfil["transform"], "nodata": nd}
    pw = dir_trab / f"{nome}_peso.tif"
    with rasterio.open(pw, "w", **prof) as d:
        d.write(peso, 1)
    w = wbt(dir_trab)
    rc = w.downslope_flowpath_length(d8_pntr=str(pntr_path), output=f"{nome}.tif", weights=pw.name)
    if rc != 0:
        raise RuntimeError(f"downslope_flowpath_length rc={rc}")
    with rasterio.open(dir_trab / f"{nome}.tif") as s:
        tc = s.read(1).astype(np.float64)
        ndo = s.nodata
    if ndo is not None:
        tc[tc == ndo] = np.nan
    tc[~valido] = np.nan
    return tc


# ----------------------------------------------------------------------------------------------- Tc do P1 (receita do notebook)
# Receita do Modelagem_Inundacoes_bh_Manuel_Moraes.ipynb (ArcGIS Pro, 18/01/2026), celulas 17 a 27, que gerou o
# tc_seconds.tif do P1 (FlowLen_xefd1, igual byte a byte) [V]: declividade em porcentagem (Horn, PLANAR) do DEM bruto;
# termo de area = raiz(S%) x raiz(FlowAccumulation do ArcGIS, sem a propria celula); V = 0,2 x termo^0,8 / media^0,8,
# com a media do termo na bacia; V limitada a [0,02; 3]; peso 1/V; FlowLength a jusante.
VM_P1, B_P1, VMIN_P1, VMAX_P1 = 0.2, 0.8, 0.02, 3.0
OFF_ESRI = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}
OFF_WBT = {1: (-1, 1), 2: (0, 1), 4: (1, 1), 8: (1, 0), 16: (1, -1), 32: (0, -1), 64: (-1, -1), 128: (-1, 0)}


def declividade_horn_pct(dem: np.ndarray, tam_celula: float) -> np.ndarray:
    """Declividade em porcentagem pelo metodo de Horn (ArcGIS Slope PLANAR): vizinho NoData ou fora da grade recebe
    o valor da celula central. dem com NaN fora."""
    H, W = dem.shape
    zp = np.pad(dem.astype(np.float64), 1, mode="constant", constant_values=np.nan)
    c = zp[1:-1, 1:-1]

    def viz(dy, dx):
        v = zp[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        return np.where(np.isnan(v), c, v)

    a, b, cc = viz(-1, -1), viz(-1, 0), viz(-1, 1)
    d, f = viz(0, -1), viz(0, 1)
    g, h, i = viz(1, -1), viz(1, 0), viz(1, 1)
    dzdx = ((cc + 2 * f + i) - (a + 2 * d + g)) / (8 * tam_celula)
    dzdy = ((g + 2 * h + i) - (a + 2 * b + cc)) / (8 * tam_celula)
    return 100 * np.sqrt(dzdx ** 2 + dzdy ** 2)


def jusante(pntr: np.ndarray, mascara: np.ndarray, tam_celula: float, codigos: str) -> tuple[np.ndarray, np.ndarray]:
    """Indice linear da celula de jusante (D8) e distancia entre centros; -1 se a jusante sai da mascara."""
    off = OFF_ESRI if codigos == "esri" else OFF_WBT
    H, W = pntr.shape
    jus = np.full(H * W, -1, dtype=np.int64)
    dist = np.zeros(H * W, dtype=np.float64)
    rr, cc = np.indices((H, W))
    p = np.where(mascara, np.nan_to_num(pntr, nan=0), 0).astype(np.int64)
    mflat = mascara.ravel()
    for code, (dy, dx) in off.items():
        m = p == code
        ny, nx = rr[m] + dy, cc[m] + dx
        ok = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
        s = (rr[m] * W + cc[m])[ok]
        t = ny[ok] * W + nx[ok]
        dentro = mflat[t]
        jus[s[dentro]] = t[dentro]
        dist[s[dentro]] = tam_celula * np.hypot(dy, dx)
    return jus, dist


def flowlength_arcgis(jus: np.ndarray, dist: np.ndarray, peso: np.ndarray, ordem: np.ndarray) -> np.ndarray:
    """FlowLength a jusante ponderado como o ArcGIS: trecho i->j custa d x (w_i + w_j)/2; exutorio (sem jusante) = 0.
    ordem: celulas da bacia com a de jusante sempre antes (acumulacao decrescente)."""
    T = [0.0] * jus.size
    jl, dl, pl = jus.tolist(), dist.tolist(), peso.ravel().tolist()
    for i in ordem.tolist():
        j = jl[i]
        if j >= 0:
            T[i] = dl[i] * 0.5 * (pl[i] + pl[j]) + T[j]
    return np.array(T)


def tc_p1(dem_bruto: np.ndarray, pntr: np.ndarray, facc_arcgis: np.ndarray, bacia: np.ndarray, tam_celula: float,
          codigos: str, media_termo: float | None = None) -> tuple[np.ndarray, dict]:
    """Tc (s) pela receita do P1. facc_arcgis: celulas a montante, sem a propria (WhiteboxTools 'cells' menos 1).
    media_termo: se None, media do termo de area na bacia (regra do notebook em todas as bacias em que foi usado)."""
    sp = declividade_horn_pct(np.where(np.isfinite(dem_bruto), dem_bruto, np.nan), tam_celula)
    termo = np.zeros(dem_bruto.shape, dtype=np.float64)
    termo[bacia] = np.sqrt(sp[bacia]) * np.sqrt(np.maximum(facc_arcgis[bacia], 0))
    m = float(termo[bacia].mean()) if media_termo is None else float(media_termo)
    vel = VM_P1 * (termo ** B_P1) / (m ** B_P1)
    vel = np.clip(vel, VMIN_P1, VMAX_P1)
    peso = 1.0 / vel
    jus, dist = jusante(pntr, bacia, tam_celula, codigos)
    idx = np.where(bacia.ravel())[0]
    idx = idx[np.argsort(-facc_arcgis.ravel()[idx], kind="stable")]
    T = flowlength_arcgis(jus, dist, peso, idx).reshape(dem_bruto.shape)
    T[~bacia] = np.nan
    info = {"media_termo_area": m, "vel_media_bacia": float(vel[bacia].mean()), "vel_dp_bacia": float(vel[bacia].std()),
            "frac_vel_no_piso": float(np.mean(vel[bacia] <= VMIN_P1 + 1e-12)), "frac_vel_no_teto": float(np.mean(vel[bacia] >= VMAX_P1 - 1e-12)),
            "n_exutorios": int((jus.reshape(dem_bruto.shape)[bacia] < 0).sum())}
    return T, info


def bacia_d8(pntr: np.ndarray, valido: np.ndarray, exutorio: tuple[int, int], facc: np.ndarray, codigos: str) -> np.ndarray:
    """Celulas cuja trajetoria D8 passa pelo exutorio (processa da maior para a menor acumulacao)."""
    H, W = pntr.shape
    jus, _ = jusante(pntr, valido, 1.0, codigos)
    o = exutorio[0] * W + exutorio[1]
    idx = np.where(valido.ravel())[0]
    idx = idx[np.argsort(-facc.ravel()[idx], kind="stable")]
    ws = [False] * (H * W)
    ws[o] = True
    jl = jus.tolist()
    for i in idx.tolist():
        j = jl[i]
        if j >= 0 and ws[j]:
            ws[i] = True
    return np.array(ws, dtype=bool).reshape(H, W)


# ----------------------------------------------------------------------------------------------- Manning
RECLASS_P1 = {1: 1, 3: 1, 4: 1, 5: 1, 6: 1, 49: 1, 10: 2, 11: 2, 12: 2, 13: 2, 32: 2, 14: 3, 15: 3, 18: 3, 19: 3,
              20: 3, 21: 3, 36: 3, 39: 3, 40: 3, 41: 3, 46: 3, 47: 3, 48: 3, 62: 3, 35: 3, 22: 4, 23: 4, 25: 4,
              29: 4, 30: 4, 26: 5, 33: 5, 27: 6, 24: 7}  # process_lulc.py L82 a L131
MANNING_N_P1 = {1: 0.150, 2: 0.100, 3: 0.035, 4: 0.025, 5: 0.030, 6: 0.035, 7: 0.015}
N_REF = 0.035


def reclassificar_p1(mb: np.ndarray) -> np.ndarray:
    out = np.zeros(mb.shape, dtype=np.uint8)
    for o, n in RECLASS_P1.items():
        out[mb == o] = n
    return out


def fator_manning(lulc7: np.ndarray) -> np.ndarray:
    """n_lulc / n_ref por pixel, como calculate_tc_manning.py (classe ausente recebe n_ref)."""
    n = np.full(lulc7.shape, N_REF, dtype=np.float32)
    for c, v in MANNING_N_P1.items():
        n[lulc7 == c] = v
    return n / N_REF


# ----------------------------------------------------------------------------------------------- TWI (mesma logica do j06)
CENTROS_TWI = np.linspace(-5.0 + 30.0 / 40, 25.0 - 30.0 / 40, 20).astype(np.float32)  # 01_compute_twi.py L128
BINS_TWI = np.linspace(-5.0, 25.0, 21)


def twi_por_ottobacia(slope_p: Path, facc_p: Path, unidade: str, otto: gpd.GeoDataFrame) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Copia da funcao twi_bacia do j06 (mesmo calculo): twi.py do P1 (compute_twi_raster + zonal_stats_twi) e,
    para ottobacia sem centro de celula, as celulas tocadas. Devolve o dicionario no formato do npz do P1 e, por
    ottobacia, a contagem de celulas, a fracao no piso de declividade e a fracao fora de [-5, 25]."""
    twi = twi_p1()
    tw, prof = twi.compute_twi_raster(slope_path=slope_p, flow_acc_path=facc_p, cell_size_m=30.0, slope_unit=unidade)
    otto = otto.reset_index(drop=True)
    df = twi.zonal_stats_twi(twi_raster=tw, profile=prof, ottobacias_gdf=otto, n_bins=20, bin_range=(-5.0, 25.0), id_col=None)
    cols = sorted([c for c in df.columns if c.startswith("twi_bin_")])
    out = {"ottobacia_idx": df["ottobacia_idx"].to_numpy(dtype=np.int64), "twi_dist": df[cols].to_numpy(dtype=np.float32),
           "twi_mean": df["twi_mean"].to_numpy(dtype=np.float32), "twi_centers": CENTROS_TWI}
    from pyproj import CRS as PCRS
    rcrs = prof["crs"]
    rcrs = PCRS.from_string("EPSG:31983") if (rcrs is None or "LOCAL_CS" in str(rcrs.to_wkt())) else rcrs
    op = otto.to_crs(rcrs)
    idx = rasterizar_indices(op, tw.shape, prof["transform"])
    val = np.isfinite(tw)
    with rasterio.open(slope_p) as s:
        sl = s.read(1).astype(np.float64)
    tanb = sl / 100.0 if unidade == "percent" else np.tan(np.deg2rad(sl))
    m = (idx >= 0) & val
    n_cel = np.bincount(idx[m], minlength=len(op))
    n_piso = np.bincount(idx[m & (tanb <= 1e-3)], minlength=len(op))
    n_fora = np.bincount(idx[m & ((tw < -5) | (tw > 25))], minlength=len(op))
    faltam = sorted(set(range(len(op))) - set(out["ottobacia_idx"].tolist()))
    for k in faltam:
        mk = rasterize([(op.geometry.iloc[k], 1)], out_shape=tw.shape, transform=prof["transform"], fill=0, all_touched=True,
                       dtype=np.uint8).astype(bool) & val
        v = tw[mk]
        h, _ = np.histogram(v, bins=BINS_TWI)
        out["ottobacia_idx"] = np.append(out["ottobacia_idx"], k)
        out["twi_dist"] = np.vstack([out["twi_dist"], (h / h.sum()).astype(np.float32)[None, :]])
        out["twi_mean"] = np.append(out["twi_mean"], np.float32(v.mean()))
        n_cel[k] = v.size
        n_piso[k] = int((mk & (tanb <= 1e-3)).sum())
        n_fora[k] = int(((v < -5) | (v > 25)).sum())
    o = np.argsort(out["ottobacia_idx"])
    out = {"ottobacia_idx": out["ottobacia_idx"][o], "twi_dist": out["twi_dist"][o], "twi_mean": out["twi_mean"][o], "twi_centers": CENTROS_TWI}
    return out, n_cel, n_piso / np.maximum(n_cel, 1), n_fora / np.maximum(n_cel, 1)


def salvar_json(p: Path, obj) -> None:
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
