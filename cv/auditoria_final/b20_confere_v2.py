"""b20: confere a reconstrução própria da V2 contra o h5 final (as duas bacias)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import numpy as np
import comum as C
import v2_proprio as V

for b in (C.bacia_jg(), C.bacia_preto()):
    with h5py.File(b.h5, "r") as f:
        ts = f["timestamps"][:]
        P = f["precipitation"][:].astype(np.float64)
        v1 = f["precipitation_v1"][:].astype(np.float64)
        vol = f["convencional_ottobacia_mm_dia"][:].astype(np.float64)
        dias = f["dias_convencionais"][:]
        pad = f["padrao_v2"][:]
    with h5py.File(b.forcantes, "r") as f:
        im = f["imerg"][:].astype(np.float64)
    P2, pad2 = V.constroi(ts, v1, im, dias, vol)
    d = np.abs(P2 - P)
    print(b.nome, "max |V2 própria - h5| =", float(np.nanmax(d)), "| NaN iguais:", bool(np.array_equal(np.isnan(P2), np.isnan(P))),
          "| padrão igual:", bool(np.array_equal(pad2, pad)), "| dif padrão:", int((pad2 != pad).sum()))
    if not np.array_equal(pad2, pad):
        k = np.argwhere(pad2 != pad)[:10]
        print("   exemplos:", [(int(i), int(o), int(pad[i, o]), int(pad2[i, o])) for i, o in k])
