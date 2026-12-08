"""b21: sensibilidade exata de A1 a A4 aos defeitos novos (V2 reconstruída com o código próprio já conferido no b20)."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import numpy as np
import pandas as pd
import comum as C
import v2_proprio as V
import aceit as AC


def pos_lacuna(rede, c):
    v = rede[c].to_numpy(); prev = np.zeros(len(v), bool); prev[1:] = ~np.isfinite(v[:-1])
    return np.isfinite(v) & prev


def intervalo(rede, c, a, b):
    return (rede.index >= a) & (rede.index <= b) & np.isfinite(rede[c].to_numpy())


VAR = {
    "JG": {
        "dup": lambda r: {"02147059": np.isfinite(r["02147059"].to_numpy()) & np.isfinite(r["SIBH_C4-092"].to_numpy())},
        "zeros_02148043": lambda r: {"02148043": intervalo(r, "02148043", "2020-10-01", "2020-12-01")},
        "acum_02248005": lambda r: {"02248005": pos_lacuna(r, "02248005")},
        "acum_5postos": lambda r: {c: pos_lacuna(r, c) for c in ("02248005", "02148121", "02148033", "02148079", "SIBH_C5-125")},
    },
    "Preto": {
        "zeros_02143016": lambda r: {"02143016": intervalo(r, "02143016", "2021-10-17", "2021-12-21") | intervalo(r, "02143016", "2022-10-01", "2022-12-22")},
        "const_2runs": lambda r: {"02244164": intervalo(r, "02244164", "2021-11-16", "2021-11-22"), "02243006": intervalo(r, "02243006", "2022-04-14", "2022-04-21")},
        "sub_02244164": lambda r: {"02244164": intervalo(r, "02244164", "2022-01-01", "2023-12-31")},
        "acum_2postos": lambda r: {c: pos_lacuna(r, c) for c in ("02243159", "02243004")},
    },
}
res = {}
for b in (C.bacia_jg(), C.bacia_preto()):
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
    Q = AC.q_anual(b, u.area.sum(), AC.CFG[b.nome]["a4_anos"])

    def roda(mascaras):
        R = rede.reindex(dd).to_numpy().copy()
        for c, m in mascaras.items():
            mm = pd.Series(m, index=rede.index).reindex(dd).fillna(False).to_numpy(bool)
            R[mm, cols.index(c)] = np.nan
        ok = np.isfinite(R); Rv = np.where(ok, R, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            vol = (Rv @ W.T) / (ok.astype(float) @ W.T)
        vol[ok.sum(1) < 3] = np.nan
        P, _ = V.constroi(ts, v1, im, dias, vol)
        return P, vol

    base = AC.testes(b, u, ts, P0, G, Q)
    print("=" * 90)
    print(b.nome, "base:", json.dumps(base["falhas"]))
    out = {"base": base}
    variantes = dict(VAR[b.nome])
    variantes["todos"] = lambda r, vv=VAR[b.nome]: {k: v for f in vv.values() for k, v in f(r).items()}
    for nome, fn in variantes.items():
        ms = fn(rede)
        if nome == "todos":
            # junta máscaras do mesmo posto
            ms = {}
            for f in VAR[b.nome].values():
                for k, v in f(rede).items():
                    ms[k] = ms.get(k, np.zeros(len(rede), bool)) | v
        P, vol = roda(ms)
        t = AC.testes(b, u, ts, P, G, Q)
        mh = float(np.nanmax(P))
        print(f"{nome}: falhas {json.dumps(t['falhas'])} | A2 {t['A2']} | A3 {t['A3']} | A4 {t['A4']} | maior hora {mh:.1f}")
        out[nome] = t
    print("base A2", base["A2"], "A3", base["A3"], "A4", base["A4"])
    res[b.nome] = out
C.salva("b21_sens_exata.json", res)
