"""Funções comuns da auditoria final (código próprio, somente leitura dos dados do projeto)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyogrio
from pyproj import Transformer
from shapely.geometry import Point

NV = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
SAIDA = Path(__file__).resolve().parent / "saidas"
SAIDA.mkdir(exist_ok=True)

DIA_S = 86400
H_S = 3600


@dataclass
class Bacia:
    nome: str
    codigo: str
    epsg: int
    h5: Path
    rede_final: Path
    rede_pre_c3: Path
    forcantes: Path
    estaticos: Path
    gpkg: Path
    anos: tuple
    coords: pd.DataFrame = field(default=None)  # index codigo, colunas lat, lon


def bacia_jg() -> Bacia:
    b = Bacia(
        nome="JG", codigo="62776800", epsg=31982,
        h5=NV / "jg_dados/chuva/v2c3/chuva_v2c3_62776800.h5",
        rede_final=NV / "jg_dados/chuva/v2c3/rede_final_v2c3_62776800.parquet",
        rede_pre_c3=NV / "jg_dados/chuva/v2c3/rede_final_v2c_62776800.parquet",
        forcantes=NV / "jg_dados/forcantes/forcantes_62776800.h5",
        estaticos=NV / "jg_dados/estaticos/estaticos_62776800.h5",
        gpkg=NV / "jg_dados/estaticos/ottobacias_62776800.gpkg",
        anos=tuple(range(2016, 2024)),
    )
    meta = pd.read_parquet(NV / "jg_dados/chuva/v2c3/meta_rede_v2c_62776800.parquet")
    meta = meta.drop_duplicates("codigo").set_index("codigo")
    b.coords = meta[["lat", "lon"]].astype(float)
    return b


def bacia_preto() -> Bacia:
    b = Bacia(
        nome="Preto", codigo="58585000", epsg=31983,
        h5=NV / "preto_dados/chuva_v2c/chuva_v2c_58585000.h5",
        rede_final=NV / "preto_dados/chuva_v2c/rede_final_v2c_58585000.parquet",
        rede_pre_c3=NV / "preto_dados/chuva_v2c/rede_depois_c2_58585000.parquet",
        forcantes=NV / "preto_dados/forcantes/forcantes_58585000.h5",
        estaticos=NV / "preto_dados/estaticos/estaticos_58585000.h5",
        gpkg=NV / "preto_dados/estaticos/ottobacias_58585000.gpkg",
        anos=tuple(range(2020, 2026)),
    )
    uni = pd.read_csv(NV / "preto_dados/chuva/postos/universo_58585000.csv", dtype={"codigo": str})
    uni = uni.drop_duplicates("codigo").set_index("codigo")
    b.coords = uni[["lat", "lon"]].astype(float)
    return b


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def le_rede(p: Path) -> pd.DataFrame:
    r = pd.read_parquet(p)
    r.index = pd.DatetimeIndex(r.index).normalize().astype("datetime64[ns]")
    r.columns = [str(c) for c in r.columns]
    return r


def xy(b: Bacia, codigos) -> np.ndarray:
    tr = Transformer.from_crs(4674, b.epsg, always_xy=True)
    lat = b.coords.loc[list(codigos), "lat"].to_numpy()
    lon = b.coords.loc[list(codigos), "lon"].to_numpy()
    x, y = tr.transform(lon, lat)
    return np.column_stack([x, y])


@dataclass
class Unidades:
    cobacia: list
    area: np.ndarray       # km2, ordem do h5
    cx: np.ndarray
    cy: np.ndarray
    geom: list


def le_unidades(b: Bacia) -> Unidades:
    with h5py.File(b.h5, "r") as f:
        cob = [c.decode() if isinstance(c, bytes) else str(c) for c in f["cobacia"][:]]
    with h5py.File(b.estaticos, "r") as f:
        cob_e = [c.decode() if isinstance(c, bytes) else str(c) for c in f["ottobacia/cobacia"][:]]
        area_e = f["ottobacia/area_km2"][:].astype(float)
    assert cob == cob_e, "ordem das unidades difere entre h5 da chuva e estaticos"
    gdf = pyogrio.read_dataframe(b.gpkg)
    assert gdf.crs.to_epsg() == b.epsg
    gdf["cob"] = gdf["cobacia_merged"].astype(str)
    gdf = gdf.set_index("cob").loc[cob]
    cen = gdf.geometry.centroid
    return Unidades(cobacia=cob, area=area_e, cx=cen.x.to_numpy(), cy=cen.y.to_numpy(),
                    geom=list(gdf.geometry.values))


def unidade_do_posto(u: Unidades, pxy: np.ndarray) -> tuple[int, bool, float]:
    pt = Point(pxy[0], pxy[1])
    for i, g in enumerate(u.geom):
        if g.contains(pt):
            return i, True, float(np.hypot(u.cx[i] - pxy[0], u.cy[i] - pxy[1]))
    d = np.hypot(u.cx - pxy[0], u.cy - pxy[1])
    i = int(np.argmin(d))
    return i, False, float(d[i])


def dia_conv_de_hora(ts_utc_s: np.ndarray) -> np.ndarray:
    """Dia convencional (dias desde a época) de cada hora UTC: de 7 h local de D-1 a 7 h local de D."""
    local = ts_utc_s - 3 * H_S
    return (local - 7 * H_S) // DIA_S + 1


def soma_diaria(ts_utc_s: np.ndarray, campo: np.ndarray, min_h: int = 20):
    """Soma por dia convencional (k=0) e por coluna; NaN onde < min_h horas com valor.
    Devolve (dias como datetime64[ns], matriz soma, matriz n_horas)."""
    d = dia_conv_de_hora(ts_utc_s)
    d0 = d.min()
    idx = (d - d0).astype(np.int64)
    nd = int(idx.max()) + 1
    val = np.where(np.isfinite(campo), campo, 0.0).astype(np.float64)
    ok = np.isfinite(campo).astype(np.float64)
    soma = np.zeros((nd, campo.shape[1]))
    cont = np.zeros((nd, campo.shape[1]))
    np.add.at(soma, idx, val)
    np.add.at(cont, idx, ok)
    soma[cont < min_h] = np.nan
    dias = (np.arange(nd) + d0).astype("datetime64[D]").astype("datetime64[ns]")
    return pd.DatetimeIndex(dias), soma, cont


def pesos_idw(u: Unidades, pxy: np.ndarray, dmin: float = 50.0) -> np.ndarray:
    """Matriz (n_unidades, n_postos) de 1/d^2 (sem normalizar)."""
    d = np.hypot(u.cx[:, None] - pxy[None, :, 0], u.cy[:, None] - pxy[None, :, 1])
    d = np.maximum(d, dmin)
    return 1.0 / d ** 2


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return np.nan
    sa = a.std()
    sb = b.std()
    if sa == 0 or sb == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def classifica(r: dict, n: dict, min_dias: int = 200):
    """Critérios das 02:18: r e n em k = -1, 0, +1."""
    if min(n.values()) < min_dias:
        return "sem teste", None
    rm, r0, rp = r[-1], r[0], r[1]
    if any(not np.isfinite(x) for x in (rm, r0, rp)):
        return "indefinido", None
    kbest = max((-1, 0, 1), key=lambda k: (r[k], k == 0))
    if r0 >= rm and r0 >= rp:
        return "alinhado", 0
    lado = max(rm, rp)
    if lado - r0 >= 0.10 and max(rm, r0, rp) >= 0.30:
        return "deslocado", (-1 if rm >= rp else 1)
    return "indefinido", kbest


def salva(nome: str, obj):
    p = SAIDA / nome
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(p, index=False, encoding="utf-8")
    else:
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return p
