"""b09: tamanho dos efeitos (unidade e bacia) dos achados de (c) e (b); detalhes de (g) e (h)."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import numpy as np
import pandas as pd
import comum as C

pd.set_option("display.width", 250)


def prepara(b):
    rede = C.le_rede(b.rede_final)
    cols = list(rede.columns)
    pxy = C.xy(b, cols)
    u = C.le_unidades(b)
    W = C.pesos_idw(u, pxy)
    R = rede.to_numpy(); ok = np.isfinite(R); Rv = np.where(ok, R, 0.0)
    return rede, cols, u, W, ok, Rv


def vol(W, okm, Rvm):
    nm = Rvm @ W.T; dm = okm.astype(float) @ W.T
    with np.errstate(invalid="ignore", divide="ignore"):
        v = nm / dm
    v[okm.sum(1) < 3] = np.nan
    return v


achados = {
    "JG": [("02148043", "2020-10-01", "2020-12-01", "zero")],
    "Preto": [("02143016", "2021-10-17", "2021-12-21", "zero"), ("02143016", "2022-10-01", "2022-12-22", "zero"),
              ("02244164", "2021-11-16", "2021-11-22", "const"), ("02243006", "2022-04-14", "2022-04-21", "const")],
}
saida = {}
for b in (C.bacia_jg(), C.bacia_preto()):
    rede, cols, u, W, ok, Rv = prepara(b)
    v0 = vol(W, ok, Rv)
    A = u.area.sum()
    for c, d0, d1, tipo in achados[b.nome]:
        j = cols.index(c)
        dd = (rede.index >= d0) & (rede.index <= d1)
        ok2 = ok.copy(); Rv2 = Rv.copy()
        ok2[dd, j] = False; Rv2[dd, j] = 0.0
        v1 = vol(W, ok2, Rv2)
        y = pd.Timestamp(d0).year
        ky = rede.index.year == y
        tot_u = np.nansum(v0[ky], axis=0)
        dif_u = np.nansum((v1 - v0)[dd], axis=0)
        fr = dif_u / tot_u
        i = int(np.nanargmax(np.abs(fr)))
        vb0 = np.nansum(v0[ky] * u.area[None, :]) / A
        dbac = np.nansum((v1 - v0)[dd] * u.area[None, :]) / A
        # dias do intervalo, efeito máximo diário numa unidade
        mx_dia = float(np.nanmax(np.abs((v1 - v0)[dd])))
        n_u_1pct = int((np.abs(fr) > 0.01).sum())
        # meses afetados: efeito no total mensal da bacia
        vbm0 = pd.Series((v0 * u.area[None, :]).sum(1) / A, index=rede.index)
        vbm1 = pd.Series((v1 * u.area[None, :]).sum(1) / A, index=rede.index)
        mm = (vbm1 - vbm0)[dd].groupby(rede.index[dd].to_period("M")).sum()
        mt = vbm0.groupby(rede.index.to_period("M")).sum()
        mes = {str(k): {"dif_mm": round(float(v), 2), "frac": round(float(v / mt[k]), 4)} for k, v in mm.items()}
        r = {"dias": int(dd.sum()), "bacia_dif_mm_ano": float(dbac), "bacia_frac_ano": float(dbac / vb0),
             "unidade_max": u.cobacia[i], "unidade_max_frac_ano": float(fr[i]), "unidade_max_dif_mm": float(dif_u[i]),
             "unidades_acima_1pct": n_u_1pct, "max_dia_unidade_mm": mx_dia, "por_mes": mes}
        saida[f"{b.nome}:{c}:{d0}"] = r
        print(b.nome, c, d0, d1, json.dumps(r))
# (b) Preto: parcela das três horas acima de 100 mm/h
b = C.bacia_preto()
u = C.le_unidades(b)
with h5py.File(b.h5, "r") as f:
    ts = f["timestamps"][:]
    P = f["precipitation"][:].astype(np.float64)
t = pd.to_datetime(ts, unit="s")
k = np.where(t == pd.Timestamp("2024-02-08 21:00"))[0][0]
idx = [u.cobacia.index(x) for x in ("77884996", "77884997", "778849981")]
a = u.area / u.area.sum()
print("áreas das 3 unidades (km2):", [round(float(u.area[i]), 2) for i in idx], "fração da bacia:", round(float(a[idx].sum()), 4))
print("chuva na bacia nessa hora (mm):", round(float(np.nansum(P[k] * a)), 3), "| das 3 unidades:", round(float(np.nansum(P[k, idx] * a[idx])), 3))
loc = t - pd.Timedelta(hours=3)
k24 = (loc.year == 2024)
print("total de 2024 na bacia (mm):", round(float(np.nansum(P[k24] * a[None, :])), 1))
dch = C.dia_conv_de_hora(ts)
D = int(dch[k])
hd = dch == D
print("dia convencional 2024-02-09 na bacia (mm):", round(float(np.nansum(P[hd] * a[None, :])), 2),
      "| das 3 unidades:", round(float(np.nansum(P[hd][:, idx] * a[None, idx])), 2))
print("horas do dia nas 3 unidades acima de 10 mm/h:", int((P[hd][:, idx] > 10).sum()))
# segunda maior hora do Preto fora desse dia e do 2024
o = np.nan_to_num(P.copy(), nan=0)
o[hd] = 0
print("maior hora fora desse dia:", float(o.max()), str(t[np.unravel_index(o.argmax(), o.shape)[0]]))
# (g) JG: os 4 postos novos do SIBH
G = pd.read_csv(C.SAIDA / "g_coordenadas_JG.csv", dtype=str)
print(G[G.coluna.str.startswith("SIBH_")][["coluna", "lat_usada", "lon_usada", "ana_mesmo_prefixo", "km_ana_mais_proxima", "ana_mais_proxima"]].to_string())
print(G[G.fonte == "SIBH"][["coluna", "prefixo", "km_usada_sibh"]].sort_values("km_usada_sibh", ascending=False).head(5).to_string())
# (h) extremos e pares próximos
for nome, cods in (("JG", ["02248005", "02248110", "02148043", "02147059", "SIBH_C4-092"]),
                   ("Preto", ["02244035", "02244164", "02143016", "02244039", "02244047", "02243006"])):
    H = pd.read_csv(C.SAIDA / f"h_razao_anual_{nome}.csv", dtype={"codigo": str})
    print(nome)
    print(H[H.codigo.isin(cods)].pivot(index="codigo", columns="ano", values="razao").round(2).to_string())
C.salva("b09_efeitos.json", saida)
