"""Detector de pulso rápido numa série regular (horária ou de 15 min) e utilidades de série.

Regra (fixada antes de rodar nos dados de 2017 a 2023; parâmetros: FATOR = 1,5 e JANELA = 3 h):
- pico positivo em t: Q(t) >= FATOR x Q(t-k) para algum k em 1..J e Q(t) >= FATOR x Q(t+k) para algum k em 1..J,
  isto é, sobe mais de 50% em até 3 h e desce de volta por um fator de 1,5 em até 3 h;
- pico negativo (vale) em t: Q(t) <= Q(t-k) / FATOR e Q(t) <= Q(t+k) / FATOR, com k em 1..J dos dois lados;
- os picos a até J passos um do outro formam um evento; a máscara do evento vai do primeiro ao último pico, com
  1 h de margem de cada lado (pega as horas de transição, em que a média horária mistura antes e depois).
J é contado em passos da série (3 na horária, 12 na de 15 min). Sem preenchimento: passo ausente não serve de
referência.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FATOR = 1.5


def nucleos(q: pd.Series, j: int, fator: float = FATOR) -> pd.DataFrame:
    """Marca os picos positivos e negativos de uma série regular (índice contínuo, NaN onde falta)."""
    v = q.to_numpy(dtype=float)
    n = len(v)
    up_max = np.full(n, np.nan)
    dn_max = np.full(n, np.nan)
    up_min = np.full(n, np.nan)
    dn_min = np.full(n, np.nan)
    for k in range(1, j + 1):
        ant = np.r_[np.full(k, np.nan), v[:-k]]
        pos = np.r_[v[k:], np.full(k, np.nan)]
        with np.errstate(divide="ignore", invalid="ignore"):
            ra = v / ant
            rp = v / pos
        up_max = np.fmax(up_max, ra)
        dn_max = np.fmax(dn_max, rp)
        up_min = np.fmin(up_min, ra)
        dn_min = np.fmin(dn_min, rp)
    out = pd.DataFrame({"q": v, "sobe": up_max, "desce": dn_max, "cai": up_min, "volta": dn_min}, index=q.index)
    out["pos"] = (out.sobe >= fator) & (out.desce >= fator)
    out["neg"] = (out.cai <= 1 / fator) & (out.volta <= 1 / fator)
    return out


def eventos(nc: pd.DataFrame, j: int, margem: int) -> pd.DataFrame:
    """Agrupa os picos a até j passos em eventos; devolve início e fim dos picos e da máscara (com margem)."""
    idx = np.flatnonzero((nc.pos | nc.neg).to_numpy())
    if len(idx) == 0:
        return pd.DataFrame(columns=["i0", "i1", "m0", "m1", "n_pos", "n_neg"])
    grupos, ini, ant = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - ant > j:
            grupos.append((ini, ant))
            ini = i
        ant = i
    grupos.append((ini, ant))
    pos = nc.pos.to_numpy()
    neg = nc.neg.to_numpy()
    n = len(nc)
    linhas = []
    for a, b in grupos:
        linhas.append({"i0": a, "i1": b, "m0": max(a - margem, 0), "m1": min(b + margem, n - 1),
                       "n_pos": int(pos[a:b + 1].sum()), "n_neg": int(neg[a:b + 1].sum())})
    return pd.DataFrame(linhas)


def regular(s: pd.Series, freq: str, t0: str, t1: str) -> pd.Series:
    """Reindexa numa grade regular entre t0 e t1 (inclusive), sem preencher lacunas."""
    grade = pd.date_range(t0, t1, freq=freq, tz=s.index.tz)
    return s[~s.index.duplicated()].reindex(grade)
