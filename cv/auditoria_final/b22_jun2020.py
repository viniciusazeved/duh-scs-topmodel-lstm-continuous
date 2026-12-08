"""b22: valores pós-lacuna dos 5 postos da JG de junho a setembro de 2020 e em maio de 2017."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import comum as C

pd.set_option("display.width", 220)
b = C.bacia_jg()
rede = C.le_rede(b.rede_final)
cols = list(rede.columns)
pxy = C.xy(b, cols)
d = np.hypot(pxy[:, None, 0] - pxy[None, :, 0], pxy[:, None, 1] - pxy[None, :, 1])
w = 1.0 / np.maximum(d, 50.0) ** 2
np.fill_diagonal(w, 0)
R = rede.to_numpy(); ok = np.isfinite(R); Rv = np.where(ok, R, 0.0)
with np.errstate(invalid="ignore", divide="ignore"):
    loo = (Rv @ w.T) / (ok.astype(float) @ w.T)
zp = np.load(C.SAIDA / "pesos_bacia_JG.npz")
Wb = pd.DataFrame(zp["W"], index=rede.index, columns=cols)
lin = []
for c in ("02248005", "02148121", "02148033", "02148079", "SIBH_C5-125"):
    j = cols.index(c)
    s = R[:, j]
    for i in range(1, len(s)):
        D = rede.index[i]
        if not ((pd.Timestamp("2020-05-25") <= D <= pd.Timestamp("2020-10-01")) or (pd.Timestamp("2017-04-25") <= D <= pd.Timestamp("2017-06-02"))):
            continue
        if np.isfinite(s[i]) and not np.isfinite(s[i - 1]) and s[i] > 0:
            k = i - 1
            while k >= 0 and not np.isfinite(s[k]):
                k -= 1
            lin.append({"posto": c, "dia": str(D.date()), "lacuna": i - 1 - k, "valor": s[i], "idw_dia": round(float(loo[i, j]), 1),
                        "idw_lacuna_mais_dia": round(float(np.nansum(loo[k + 1:i + 1, j])), 1), "peso_bacia": round(float(Wb.iat[i, j]), 3),
                        "contrib_bacia_mm": round(float(Wb.iat[i, j] * s[i]), 2)})
L = pd.DataFrame(lin)
print(L.to_string(index=False))
print("contribuição somada (mm na bacia), jun a set de 2020:", round(float(L[L.dia.str.startswith("2020")].contrib_bacia_mm.sum()), 2))
