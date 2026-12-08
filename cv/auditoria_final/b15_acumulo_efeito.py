"""b15: tamanho do efeito dos valores acumulados depois de lacuna (dia válido com o dia anterior ausente)."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import comum as C

flag = {"JG": ["02248005", "02148121", "02148033", "02148079", "SIBH_C5-125"], "Preto": ["02243159", "02243004"]}
saida = {}
for b in (C.bacia_jg(), C.bacia_preto()):
    rede = C.le_rede(b.rede_final)
    cols = list(rede.columns)
    pxy = C.xy(b, cols)
    u = C.le_unidades(b)
    W = C.pesos_idw(u, pxy)
    R = rede.to_numpy(); ok = np.isfinite(R); Rv = np.where(ok, R, 0.0)
    A = u.area.sum()

    def volb(okm, Rvm):
        nm = Rvm @ W.T; dm = okm.astype(float) @ W.T
        with np.errstate(invalid="ignore", divide="ignore"):
            v = nm / dm
        v[okm.sum(1) < 3] = np.nan
        return v, (v * u.area[None, :]).sum(1) / A

    v0, b0 = volb(ok, Rv)
    prev_nan = np.zeros_like(ok)
    prev_nan[1:] = ~ok[:-1]
    posl = ok & prev_nan
    res = {}
    print("=" * 90)
    print(b.nome)
    for nome, js in [("todos", list(range(len(cols))))] + [(c, [cols.index(c)]) for c in flag[b.nome]]:
        ok2 = ok.copy(); Rv2 = Rv.copy()
        for j in js:
            ok2[posl[:, j], j] = False; Rv2[posl[:, j], j] = 0.0
        v1, b1 = volb(ok2, Rv2)
        lin = {}
        for y in b.anos:
            k = rede.index.year == y
            t0 = np.nansum(b0[k]); t1 = np.nansum(b1[k])
            fu = (np.nansum(v1[k], 0) - np.nansum(v0[k], 0)) / np.nansum(v0[k], 0)
            i = int(np.nanargmin(fu))
            npl = int(posl[k][:, js].sum())
            lin[y] = {"dias_pos_lacuna": npl, "bacia_mm": round(float(t1 - t0), 1), "bacia_frac": round(float((t1 - t0) / t0), 4),
                      "unid_min": u.cobacia[i], "unid_min_frac": round(float(fu[i]), 3),
                      "area_frac_unid_menos5pct": round(float(u.area[fu < -0.05].sum() / A), 3)}
        res[nome] = lin
        print(nome)
        for y, d in lin.items():
            print("   ", y, d)
    # mesma conta, mas só nos dias pós-lacuna em que o valor do posto passa de 3 vezes a IDW do dia dos outros (relato)
    saida[b.nome] = res
C.salva("b15_acumulo_efeito.json", saida)
