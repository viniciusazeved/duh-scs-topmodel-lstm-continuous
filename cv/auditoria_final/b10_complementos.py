"""b10: complementos. Sustentação sem uma das cópias duplicadas; tamanho do 02244035 (relato do h); 2025 da JG."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import comum as C

# 1) sustentação da JG em 2018 a 2020 tirando uma das cópias nos dias comuns
b = C.bacia_jg()
rede = C.le_rede(b.rede_final)
cols = list(rede.columns)
pxy = C.xy(b, cols)
u = C.le_unidades(b)
W = C.pesos_idw(u, pxy)
T = pd.read_csv(C.SAIDA / "d_teste_dia_posto_ano_JG.csv", dtype={"codigo": str})
m = (rede["02147059"].notna() & rede["SIBH_C4-092"].notna()).to_numpy()
for tira in (None, "02147059", "SIBH_C4-092"):
    ok = np.isfinite(rede.to_numpy()).astype(float)
    if tira:
        ok[m, cols.index(tira)] = 0.0
    den = ok @ W.T
    with np.errstate(invalid="ignore", divide="ignore"):
        Wb = ok * ((u.area[None, :] / den) @ W) / u.area.sum()
    Wb[ok.sum(1) < 3] = np.nan
    Wd = pd.DataFrame(Wb, index=rede.index, columns=cols)
    lin = []
    for y in (2018, 2019, 2020):
        Ty = T[T.ano == y].set_index("codigo")
        al = [c for c in cols if Ty.loc[c, "classe_v1"] == "alinhado"]
        Wy = Wd[Wd.index.year == y].dropna(how="all")
        lin.append((y, round(1 - float(Wy[al].sum(axis=1).mean()), 4)))
    print("sem", tira, "-> não alinhado (V1):", lin)

# 2) Preto: tamanho do 02244035 em 2022 e 2023 (relato do item h)
b = C.bacia_preto()
rede = C.le_rede(b.rede_final)
cols = list(rede.columns)
pxy = C.xy(b, cols)
u = C.le_unidades(b)
W = C.pesos_idw(u, pxy)
R = rede.to_numpy(); ok = np.isfinite(R); Rv = np.where(ok, R, 0.0)


def volb(okm, Rvm):
    nm = Rvm @ W.T; dm = okm.astype(float) @ W.T
    with np.errstate(invalid="ignore", divide="ignore"):
        v = nm / dm
    v[okm.sum(1) < 3] = np.nan
    return v, (v * u.area[None, :]).sum(1) / u.area.sum()


v0, b0 = volb(ok, Rv)
for c in ("02244035", "02244164"):
    j = cols.index(c)
    ok2 = ok.copy(); Rv2 = Rv.copy(); ok2[:, j] = False; Rv2[:, j] = 0.0
    v1, b1 = volb(ok2, Rv2)
    for y in (2021, 2022, 2023, 2024):
        k = rede.index.year == y
        tb0 = np.nansum(b0[k]); tb1 = np.nansum(b1[k])
        fu = (np.nansum(v1[k], 0) - np.nansum(v0[k], 0)) / np.nansum(v0[k], 0)
        i = int(np.nanargmax(np.abs(fu)))
        print(f"sem {c} em {y}: bacia {tb0:.1f} -> {tb1:.1f} mm ({(tb1 - tb0) / tb0:+.4f}); maior unidade {u.cobacia[i]} {fu[i]:+.3f}")
a35 = rede["02244035"]; a64 = rede["02244164"]
mm = a35.notna() & a64.notna()
for y in range(2020, 2026):
    k = mm & (rede.index.year == y)
    if k.sum():
        print(y, "dias comuns", int(k.sum()), "soma 02244035", round(float(a35[k].sum()), 1), "soma 02244164", round(float(a64[k].sum()), 1),
              "r diário", round(float(np.corrcoef(a35[k], a64[k])[0, 1]), 3))

# 3) JG 2025: soma mensal acumulada da V2 (para entender o total do projeto)
E = pd.read_csv(C.SAIDA / "e_mensal_JG.csv")
e25 = E[E.mes.str.startswith("2025")][["mes", "v2", "mediana", "n_grades", "chirps", "imerg", "era5land", "mswep"]]
e25["v2_acum"] = e25.v2.cumsum()
print(e25.round(1).to_string())
