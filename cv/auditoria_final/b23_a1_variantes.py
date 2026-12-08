"""b23: razão A1 de mai/2017 e jun/2020 da JG nas variantes sem os valores pós-lacuna."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import numpy as np
import pandas as pd
import comum as C
import v2_proprio as V
import aceit as AC

b = C.bacia_jg()
rede = C.le_rede(b.rede_final)
cols = list(rede.columns)
pxy = C.xy(b, cols)
u = C.le_unidades(b)
W = C.pesos_idw(u, pxy)
with h5py.File(b.h5, "r") as f:
    ts = f["timestamps"][:]
    P0 = f["precipitation"][:].astype(np.float64)
    v1 = f["precipitation_v1"][:].astype(np.float64)
    dias = f["dias_convencionais"][:]
with h5py.File(b.forcantes, "r") as f:
    im = f["imerg"][:].astype(np.float64)
dd = pd.DatetimeIndex(pd.to_datetime(dias, unit="s"))
G = AC.grades(b, u, ts)
a = u.area / u.area.sum()


def razoes(P):
    G2 = G.copy()
    G2["v2"] = AC.mensal_local(ts, np.nansum(P * a[None, :], axis=1))
    G2["mediana"] = G2[["chirps", "imerg", "era5land", "mswep"]].median(axis=1, skipna=True)
    r = G2.v2 / G2.mediana
    return {m: round(float(r[pd.Period(m, "M")]), 4) for m in ("2017-05", "2020-06", "2020-07", "2020-08", "2020-09")}, \
        {m: round(float(G2.loc[pd.Period(m, "M"), "mediana"]), 2) for m in ("2017-05", "2020-06")}


print("base:", razoes(P0))
for nome, postos in (("só 02248005", ["02248005"]), ("5 postos", ["02248005", "02148121", "02148033", "02148079", "SIBH_C5-125"])):
    R = rede.reindex(dd).to_numpy().copy()
    for c in postos:
        j = cols.index(c)
        v = R[:, j]
        prev = np.zeros(len(v), bool); prev[1:] = ~np.isfinite(v[:-1])
        R[np.isfinite(v) & prev, j] = np.nan
    ok = np.isfinite(R); Rv = np.where(ok, R, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        vol = (Rv @ W.T) / (ok.astype(float) @ W.T)
    vol[ok.sum(1) < 3] = np.nan
    P, _ = V.constroi(ts, v1, im, dias, vol)
    print(nome, razoes(P))
