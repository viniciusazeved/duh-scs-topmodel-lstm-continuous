"""b12: razão anual de cada posto do par contra a IDW dos vizinhos sem o parceiro, e contra V1 e IMERG da unidade."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import comum as C

casos = {"JG": ("02248005", "02248110"), "Preto": ("02244035", "02244164")}
for b in (C.bacia_jg(), C.bacia_preto()):
    rede = C.le_rede(b.rede_final)
    cols = list(rede.columns)
    pxy = C.xy(b, cols)
    z = np.load(C.SAIDA / f"somas_diarias_{b.nome}.npz")
    dias = pd.DatetimeIndex(z["dias"].astype("datetime64[D]").astype("datetime64[ns]"))
    Sv1 = pd.DataFrame(z["v1"], index=dias); Sim = pd.DataFrame(z["im"], index=dias)
    u = C.le_unidades(b)
    uni = pd.read_csv(C.SAIDA / f"unidade_do_posto_{b.nome}.csv", dtype={"codigo": str, "unidade": str})
    iu = {c: u.cobacia.index(x) for c, x in zip(uni.codigo, uni.unidade)}
    p, q = casos[b.nome]
    d = np.hypot(pxy[:, None, 0] - pxy[None, :, 0], pxy[:, None, 1] - pxy[None, :, 1])
    w = 1.0 / np.maximum(d, 50.0) ** 2
    R = rede.to_numpy(); ok = np.isfinite(R); Rv = np.where(ok, R, 0.0)
    print("=" * 90)
    print(b.nome, p, q)
    for alvo, parceiro in ((p, q), (q, p)):
        ja, jp = cols.index(alvo), cols.index(parceiro)
        ww = w[ja].copy(); ww[ja] = 0.0; ww[jp] = 0.0
        num = Rv @ ww; den = ok.astype(float) @ ww
        n = ok.sum(1) - ok[:, ja] - ok[:, jp]
        with np.errstate(invalid="ignore", divide="ignore"):
            ref = num / den
        ref[n < 3] = np.nan
        ref = pd.Series(ref, index=rede.index)
        s = rede[alvo]
        o = iu[alvo]
        lin = []
        for y in b.anos:
            m = (rede.index.year == y) & s.notna() & ref.notna()
            if m.sum() < 30:
                continue
            dd = rede.index[m]
            v1 = Sv1.reindex(dd)[o]; im = Sim.reindex(dd)[o]
            mv = v1.notna().to_numpy(); mi = im.notna().to_numpy()
            lin.append({"ano": y, "dias": int(m.sum()), "posto": round(float(s[m].sum()), 1),
                        "idw_sem_par": round(float(ref[m].sum()), 1), "razao_sem_par": round(float(s[m].sum() / ref[m].sum()), 2),
                        "razao_v1": round(float(s[m][mv].sum() / v1[mv].sum()), 2) if mv.any() else np.nan,
                        "razao_imerg": round(float(s[m][mi].sum() / im[mi].sum()), 2) if mi.any() else np.nan})
        print(alvo, "(sem", parceiro + ")")
        print(pd.DataFrame(lin).to_string(index=False))
