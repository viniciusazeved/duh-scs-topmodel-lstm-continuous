"""b19: os defeitos novos mudam algum veredito de A1 a A4? Ajuste aproximado do volume diário da bacia, levado ao mês local."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import comum as C


def mascaras_jg(rede):
    ms = {}
    s = rede["02147059"].to_numpy(); t = rede["SIBH_C4-092"].to_numpy()
    ms["02147059"] = np.isfinite(s) & np.isfinite(t)
    ms["02148043"] = (rede.index >= "2020-10-01") & (rede.index <= "2020-12-01") & np.isfinite(rede["02148043"].to_numpy())
    for c in rede.columns:
        v = rede[c].to_numpy(); prev = np.zeros(len(v), bool); prev[1:] = ~np.isfinite(v[:-1])
        pl = np.isfinite(v) & prev
        ms[c] = ms.get(c, np.zeros(len(v), bool)) | pl
    return ms


def mascaras_preto(rede):
    ms = {}
    def iv(c, a, b):
        return (rede.index >= a) & (rede.index <= b) & np.isfinite(rede[c].to_numpy())
    ms["02143016"] = iv("02143016", "2021-10-17", "2021-12-21") | iv("02143016", "2022-10-01", "2022-12-22")
    ms["02244164"] = iv("02244164", "2021-11-16", "2021-11-22") | iv("02244164", "2022-01-01", "2023-12-31")
    ms["02243006"] = iv("02243006", "2022-04-14", "2022-04-21")
    for c in ("02243159", "02243004"):
        v = rede[c].to_numpy(); prev = np.zeros(len(v), bool); prev[1:] = ~np.isfinite(v[:-1])
        ms[c] = ms.get(c, np.zeros(len(v), bool)) | (np.isfinite(v) & prev)
    return ms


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
        return (v * u.area[None, :]).sum(1) / A

    b0 = volb(ok, Rv)
    ms = mascaras_jg(rede) if b.nome == "JG" else mascaras_preto(rede)
    ok2 = ok.copy(); Rv2 = Rv.copy()
    for c, m in ms.items():
        j = cols.index(c)
        ok2[m, j] = False; Rv2[m, j] = 0.0
    b1 = volb(ok2, Rv2)
    dv = pd.Series(np.nan_to_num(b1 - b0), index=rede.index)
    # leva o dia convencional D ao mês local: 17 h no dia D-1 e 7 h no dia D
    dm = (dv.shift(-1).fillna(0) * 17 / 24 + dv * 7 / 24)
    dm.index = rede.index  # valor atribuído ao dia civil local
    dmes = dm.groupby(dm.index.to_period("M")).sum()
    E = pd.read_csv(C.SAIDA / f"e_mensal_{b.nome}.csv")
    E["mes"] = pd.PeriodIndex(E["mes"], freq="M")
    E = E.set_index("mes")
    E["v2_aj"] = E.v2 + dmes.reindex(E.index).fillna(0)
    E["razao_aj"] = E.v2_aj / E.mediana
    if b.nome == "JG":
        p0, p1, anos, a3anos, lo, hi = "2016-01", "2023-12", range(2016, 2024), range(2016, 2024), 672, 1165
    else:
        p0, p1, anos, a3anos, lo, hi = "2021-01", "2025-11", range(2021, 2026), [2024], 750, 1300
    Ed = E[(E.index >= pd.Period(p0, "M")) & (E.index <= pd.Period(p1, "M")) & (E.mediana >= 20)]
    fora0 = Ed[(Ed.razao < 0.5) | (Ed.razao > 2)].index.astype(str).tolist()
    fora1 = Ed[(Ed.razao_aj < 0.5) | (Ed.razao_aj > 2)].index.astype(str).tolist()
    print("=" * 80)
    print(b.nome, "A1 fora, antes:", fora0, "| com os defeitos tirados:", fora1, "| razão aj. de", round(Ed.razao_aj.min(), 3), "a", round(Ed.razao_aj.max(), 3))
    A2 = pd.read_csv(C.SAIDA / f"e_A2_{b.nome}.csv")
    A3 = pd.read_csv(C.SAIDA / f"e_A3_{b.nome}.csv")
    A4 = pd.read_csv(C.SAIDA / f"e_A4_{b.nome}.csv")
    for y in anos:
        um = 11 if (b.nome == "Preto" and y == 2025) else 12
        d2 = float(dmes[(dmes.index.year == y) & (dmes.index.month <= um)].sum())
        r2 = A2[A2.ano == y].iloc[0]
        ra = (r2.v2 + d2) / r2.mediana_grades
        d3 = float(dmes[(dmes.index.year == y) & (dmes.index.month >= 6) & (dmes.index.month <= 9)].sum())
        r3 = A3[A3.ano == y].iloc[0]
        d4 = float(dmes[dmes.index.year == y].sum())
        r4 = A4[A4.ano == y]
        txt4 = ""
        if len(r4) and bool(r4.iloc[0].testado):
            pq = r4.iloc[0].P_menos_Q + d4
            txt4 = f"A4 {r4.iloc[0].P_menos_Q:.0f} -> {pq:.0f} ({'passa' if lo <= pq <= hi else 'FALHA'})"
        a3txt = f"A3 {r3.v2_jun_set:.1f} -> {r3.v2_jun_set + d3:.1f} / {r3.limite:.1f}" if y in a3anos else ""
        print(f"  {y}: dif anual {d2:+.1f} mm; A2 {r2.razao:.3f} -> {ra:.3f} ({'passa' if 0.8 <= ra <= 1.2 else 'FALHA'}); {a3txt}; {txt4}")
