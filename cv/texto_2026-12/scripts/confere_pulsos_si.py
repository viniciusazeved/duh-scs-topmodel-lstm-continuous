"""Confere, no h5 base da JG (V2c3), os números dos pulsos citados na S2 do SI.

Eventos e horas por ano (pela máscara), mínimo horário anual dentro ou fora da máscara e o peso das horas
mascaradas no NSE (série com as horas mascaradas trocadas pela interpolação linear, contra a observada).
Uso (de texto_2026-12): D:/TTD_SCS_LSTM/.venv/Scripts/python.exe -I -B scripts/confere_pulsos_si.py
"""
import h5py
import numpy as np
import pandas as pd

H5 = r"D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\dataset_v2c3\dataset_62776800_v2.h5"

with h5py.File(H5, "r") as h:
    # o h5 base guarda a grade repartida em train, val e test, cada hora uma vez
    ts = np.concatenate([h[sp]["timestamps"][:].astype(np.int64) for sp in ("train", "val", "test")])
    q = np.concatenate([h[sp]["streamflow"][:].astype(float) for sp in ("train", "val", "test")])
    pm = np.concatenate([h[sp]["pulse_mask"][:].astype(int) for sp in ("train", "val", "test")])
ordem = np.argsort(ts)
ts, q, pm = ts[ordem], q[ordem], pm[ordem]
assert len(np.unique(ts)) == len(ts) and np.all(np.diff(ts) == 3600)

idx = pd.to_datetime(ts, unit="s")
s = pd.Series(q, index=idx)
m = pd.Series(pm, index=idx)
anos = range(2017, 2024)
ini = (m.diff().fillna(m.iloc[0]) == 1)
for a in anos:
    sa, ma = s[str(a)], m[str(a)]
    val = sa.notna()
    tmin = sa.idxmin()
    print(a, "eventos", int(ini[str(a)].sum()), "horas", int(ma.sum()), "horas válidas", int(val.sum()),
          "mínimo %.2f em %s, na máscara: %s" % (sa.min(), tmin, bool(m[tmin])))
per = s["2017":"2023"]
mm = m["2017":"2023"]
print("total horas mascaradas", int(mm.sum()), "de", int(per.notna().sum()), "válidas; fração %.4f" % (mm.sum() / per.notna().sum()))
interp = per.mask(mm == 1).interpolate(limit_area="inside")
ok = per.notna() & interp.notna()
o, p = per[ok].values, interp[ok].values
nse = 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)
print("NSE da série interpolada contra a observada: %.4f (peso %.4f)" % (nse, 1 - nse))
