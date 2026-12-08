"""Funções do diagnóstico do dia trocado (jg_dados/codigo/degrau1/diag_dia/dd01_diag_dia.py), copiadas sem edição
pelo c00_copia.py (critério 1.4 de ../../chuva_v2c/CRITERIOS_V2C_P.md): o texto de cada função e de cada constante saiu
do arquivo de origem pelo ast, e o AST foi conferido igual.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

import chuva_lib as cl

KS = (-1, 0, 1)
MIN_DIAS = 200
MIN_HORAS = 20


def ottobacia_do_posto(meta: pd.DataFrame, cods: list[str], ot: gpd.GeoDataFrame, ordem: list[str],
                       epsg: int) -> pd.DataFrame:
    """Ottobacia que contém o ponto do posto; se nenhuma contém, a de centroide mais próximo (critério 1.3)."""
    pts = gpd.GeoSeries(gpd.points_from_xy(meta.loc[cods].lon.astype(float), meta.loc[cods].lat.astype(float)),
                        index=cods, crs=4326).to_crs(epsg)
    ot = ot.loc[ordem]
    cen = ot.geometry.centroid
    lin = []
    for c, p in pts.items():
        dentro = ot.index[ot.contains(p)]
        if len(dentro):
            lin.append({"codigo": c, "ottobacia": dentro[0], "contem": True, "dist_centroide_m": float(cen[dentro[0]].distance(p))})
        else:
            dd = cen.distance(p)
            lin.append({"codigo": c, "ottobacia": dd.idxmin(), "contem": False, "dist_centroide_m": float(dd.min())})
    return pd.DataFrame(lin).set_index("codigo")


def referencias(v1: pd.DataFrame, cols: list[str]) -> dict[int, pd.DataFrame]:
    """Soma diária da V1 por deslocamento k (dia válido com 20 h ou mais), só nas ottobacias pedidas."""
    x = v1[cols].copy()
    x.index = x.index.tz_convert(None) - cl.TZ
    return {k: x.groupby(cl.dia_convencional(x.index, k)).sum(min_count=MIN_HORAS) for k in KS}


def testa(conv: pd.DataFrame, ref: dict[int, pd.DataFrame], otto: pd.DataFrame, anos: range) -> pd.DataFrame:
    lin = []
    for p in conv.columns:
        o = otto.at[p, "ottobacia"]
        for a in anos:
            s = conv.loc[f"{a}-01-01":f"{a}-12-31", p].dropna()
            r = {"codigo": p, "ano": a, "ottobacia": o, "dias_conv": int(len(s))}
            for k in KS:
                j = pd.concat([s.rename("c"), ref[k][o].rename("v")], axis=1, join="inner").dropna()
                r[f"n_k{k:+d}"] = int(len(j))
                r[f"r_k{k:+d}"] = float(j.corr().iloc[0, 1]) if len(j) > 2 and j.c.std() > 0 and j.v.std() > 0 else np.nan
            if min(r[f"n_k{k:+d}"] for k in KS) < MIN_DIAS or any(np.isnan(r[f"r_k{k:+d}"]) for k in KS):
                r["classe"] = "sem teste"
            else:
                r0, rm, rp = r["r_k+0"], r["r_k-1"], r["r_k+1"]
                lado = max(rm, rp)
                if r0 >= lado:
                    r["classe"] = "alinhado"
                elif lado - r0 >= 0.10 and max(r0, lado) >= 0.30:
                    r["classe"] = "deslocado"
                else:
                    r["classe"] = "indefinido"
                r["k_melhor"] = 0 if r0 >= lado else (-1 if rm >= rp else 1)
            lin.append(r)
    return pd.DataFrame(lin)


def pesos(conv: pd.DataFrame, meta: pd.DataFrame, c: np.ndarray, area: np.ndarray, epsg: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Peso de cada posto no volume diário da bacia (critério 3.2) e peso vezes valor; dias com 3 ou mais postos."""
    cs = list(conv.columns)
    cx, cy = cl.xy(meta, cs, epsg)
    g = 1.0 / np.maximum(np.hypot(c[:, 0:1] - cx.to_numpy()[None, :], c[:, 1:2] - cy.to_numpy()[None, :]), 50.0) ** 2
    m = conv.to_numpy(np.float64)
    pres = (~np.isnan(m)).astype(np.float64)
    ok = pres.sum(axis=1) >= 3
    a = area / area.sum()
    den = pres @ g.T
    q = np.divide(a[None, :], den, out=np.zeros_like(den), where=den > 0)
    w = pres * (q @ g)
    w[~ok] = np.nan
    wv = w * np.nan_to_num(m)
    return pd.DataFrame(w, index=conv.index, columns=cs), pd.DataFrame(wv, index=conv.index, columns=cs)


def peso_por_classe(w: pd.DataFrame, wv: pd.DataFrame, tab: pd.DataFrame, anos: range) -> pd.DataFrame:
    cls = tab.set_index(["codigo", "ano"]).classe
    lin = []
    for a in anos:
        wa = w.loc[f"{a}-01-01":f"{a}-12-31"].dropna(how="all")
        va = wv.loc[f"{a}-01-01":f"{a}-12-31"].loc[wa.index]
        r = {"ano": a, "dias_validos": int(len(wa))}
        tot_w, tot_v = float(np.nansum(wa.to_numpy())), float(np.nansum(va.to_numpy()))
        for k in ("alinhado", "deslocado", "indefinido", "sem teste"):
            cols = [p for p in wa.columns if cls.get((p, a), "sem teste") == k]
            r[f"peso_{k}"] = round(float(np.nansum(wa[cols].to_numpy())) / tot_w, 4) if tot_w > 0 else None
            r[f"volume_{k}"] = round(float(np.nansum(va[cols].to_numpy())) / tot_v, 4) if tot_v > 0 else None
        lin.append(r)
    return pd.DataFrame(lin)


def resumo(tab: pd.DataFrame, por: list[str]) -> pd.DataFrame:
    t = tab.groupby(por + ["classe"]).size().unstack(fill_value=0)
    for k in ("alinhado", "deslocado", "indefinido", "sem teste"):
        if k not in t.columns:
            t[k] = 0
    return t[["alinhado", "deslocado", "indefinido", "sem teste"]]
