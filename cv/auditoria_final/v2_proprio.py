"""Reconstrução própria da V2 horária a partir do volume diário (texto dos critérios 4.1 a 4.5 da etapa 3)."""
import numpy as np

import comum as C


def constroi(ts, v1h, imh, dias_h5, vol, cap=305.0):
    """ts: horas UTC (s); v1h, imh: (nh, nu); dias_h5: dias convencionais (s); vol: (nd, nu) volume do dia (24 h).
    Devolve V2 (nh, nu) e padrão (nd, nu)."""
    dch = C.dia_conv_de_hora(ts) * C.DIA_S
    nh, nu = v1h.shape
    P = np.full((nh, nu), np.nan)
    pad = np.zeros((len(dias_h5), nu), np.int8)
    pos = {int(d): i for i, d in enumerate(dias_h5)}
    ordem = np.argsort(dch, kind="stable")
    d_ord = dch[ordem]
    cortes = np.flatnonzero(np.diff(d_ord)) + 1
    grupos = np.split(ordem, cortes)
    for g in grupos:
        D = int(dch[g[0]])
        i = pos.get(D)
        if i is None:
            continue
        n = len(g)
        vday = vol[i] * (n / 24.0)
        v1 = v1h[g]; im = imh[g]
        sem_posto = np.isnan(v1).any(axis=0)
        v1s = np.nansum(v1, axis=0)
        ims = np.nansum(im, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = vday / v1s
        usa_v1 = (~sem_posto) & (v1s >= 1.0) & (f >= 0.2) & (f <= 5.0)
        out = np.full((n, nu), np.nan)
        pd_ = np.zeros(nu, np.int8)
        tem = np.isfinite(vday)
        for o in np.flatnonzero(tem):
            if usa_v1[o]:
                out[:, o] = v1[:, o] / v1s[o] * vday[o]
                pd_[o] = 1
            elif ims[o] > 0:
                out[:, o] = im[:, o] / ims[o] * vday[o]
                pd_[o] = 4 if sem_posto[o] else 2
            else:
                out[:, o] = vday[o] / n
                pd_[o] = 5 if sem_posto[o] else 3
        out[out > cap] = np.nan
        P[g] = out
        pad[i] = pd_
    return P, pad
