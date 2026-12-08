"""b11: relato do item (h). Pares de postos vizinhos (menos de 1 km) com razões anuais opostas; tamanho na bacia e na unidade."""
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
    p, q = casos[b.nome]
    jp, jq = cols.index(p), cols.index(q)
    print("=" * 90)
    print(b.nome, p, q, "distância (km):", round(float(np.hypot(*(pxy[jp] - pxy[jq]))) / 1000, 2))
    # pares com menos de 2 km na rede final
    d = np.hypot(pxy[:, None, 0] - pxy[None, :, 0], pxy[:, None, 1] - pxy[None, :, 1])
    pares = [(cols[i], cols[j], round(d[i, j] / 1000, 2)) for i in range(len(cols)) for j in range(i + 1, len(cols)) if d[i, j] < 2000]
    print("pares a menos de 2 km:", pares)
    H = pd.read_csv(C.SAIDA / f"h_razao_anual_{b.nome}.csv", dtype={"codigo": str})
    for a_, b_, _ in pares:
        hh = H[H.codigo.isin([a_, b_])].pivot(index="codigo", columns="ano", values="razao").round(2)
        print(hh.to_string())
    for nome, tira in (("sem " + p, [jp]), ("sem " + q, [jq]), ("sem os dois", [jp, jq])):
        ok2 = ok.copy(); Rv2 = Rv.copy()
        for j in tira:
            ok2[:, j] = False; Rv2[:, j] = 0.0
        v1, b1 = volb(ok2, Rv2)
        lin = []
        for y in b.anos:
            k = rede.index.year == y
            t0 = np.nansum(b0[k]); t1 = np.nansum(b1[k])
            fu = (np.nansum(v1[k], 0) - np.nansum(v0[k], 0)) / np.nansum(v0[k], 0)
            i = int(np.nanargmax(np.abs(fu)))
            n5 = int((np.abs(fu) > 0.05).sum())
            area5 = float(u.area[np.abs(fu) > 0.05].sum() / A)
            lin.append(f"{y}: bacia {(t1 - t0) / t0:+.4f}; unid {u.cobacia[i]} {fu[i]:+.3f}; unid>5%: {n5} ({area5:.3f} da área)")
        print(nome)
        for l in lin:
            print("   ", l)
    # unidade do posto e área
    uni = pd.read_csv(C.SAIDA / f"unidade_do_posto_{b.nome}.csv", dtype={"codigo": str, "unidade": str})
    print(uni[uni.codigo.isin([p, q])].to_string())
    for x in uni[uni.codigo.isin([p, q])].unidade:
        print("área da unidade", x, round(float(u.area[u.cobacia.index(x)]), 2), "km2")
