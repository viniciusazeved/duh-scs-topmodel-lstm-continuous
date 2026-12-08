"""b18: tabela uniforme do tamanho dos defeitos novos (dias, horas, unidades, fração do volume, anos)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import comum as C


def mascara(rede, codigo, ini=None, fim=None, tipo="intervalo"):
    m = np.zeros(len(rede), bool)
    s = rede[codigo].to_numpy()
    if tipo == "intervalo":
        m = ((rede.index >= ini) & (rede.index <= fim)) & np.isfinite(s)
    elif tipo == "pos_lacuna":
        prev = np.zeros(len(s), bool); prev[1:] = ~np.isfinite(s[:-1])
        m = np.isfinite(s) & prev
    elif tipo == "comuns_dup":
        m = np.isfinite(s) & np.isfinite(rede["SIBH_C4-092"].to_numpy())
    return m


defeitos = {
    "JG": [("duplicata 02147059 = SIBH_C4-092 (tira 02147059)", "02147059", None, None, "comuns_dup"),
           ("zeros 02148043 out-dez/2020", "02148043", "2020-10-01", "2020-12-01", "intervalo"),
           ("acumulado pós-lacuna 02248005", "02248005", None, None, "pos_lacuna"),
           ("acumulado pós-lacuna 02148121", "02148121", None, None, "pos_lacuna"),
           ("acumulado pós-lacuna 02148033", "02148033", None, None, "pos_lacuna"),
           ("acumulado pós-lacuna 02148079", "02148079", None, None, "pos_lacuna"),
           ("acumulado pós-lacuna SIBH_C5-125", "SIBH_C5-125", None, None, "pos_lacuna")],
    "Preto": [("zeros 02143016 out-dez/2021", "02143016", "2021-10-17", "2021-12-21", "intervalo"),
              ("zeros 02143016 out-dez/2022", "02143016", "2022-10-01", "2022-12-22", "intervalo"),
              ("0,2 mm constante 02244164 nov/2021", "02244164", "2021-11-16", "2021-11-22", "intervalo"),
              ("0,1 mm constante 02243006 abr/2022", "02243006", "2022-04-14", "2022-04-21", "intervalo"),
              ("subcaptação 02244164 2022-2023 (tira o posto)", "02244164", "2022-01-01", "2023-12-31", "intervalo"),
              ("subcaptação 02244164 2021 (tira o posto)", "02244164", "2021-01-01", "2021-12-31", "intervalo"),
              ("acumulado pós-lacuna 02243159", "02243159", None, None, "pos_lacuna"),
              ("acumulado pós-lacuna 02243004", "02243004", None, None, "pos_lacuna")],
}
lin = []
for b in (C.bacia_jg(), C.bacia_preto()):
    rede = C.le_rede(b.rede_final)
    cols = list(rede.columns)
    pxy = C.xy(b, cols)
    u = C.le_unidades(b)
    W = C.pesos_idw(u, pxy)
    R = rede.to_numpy(); ok = np.isfinite(R); Rv = np.where(ok, R, 0.0)
    A = u.area.sum()

    def vol(okm, Rvm):
        nm = Rvm @ W.T; dm = okm.astype(float) @ W.T
        with np.errstate(invalid="ignore", divide="ignore"):
            v = nm / dm
        v[okm.sum(1) < 3] = np.nan
        return v

    v0 = vol(ok, Rv)
    for nome, c, ini, fim, tipo in defeitos[b.nome]:
        j = cols.index(c)
        m = mascara(rede, c, ini, fim, tipo) & rede.index.year.isin(list(b.anos))
        ok2 = ok.copy(); Rv2 = Rv.copy()
        ok2[m, j] = False; Rv2[m, j] = 0.0
        v1 = vol(ok2, Rv2)
        for y in sorted(set(rede.index[m].year)):
            k = rede.index.year == y
            km_ = k & m
            t0u = np.nansum(v0[k], 0); dif_u = np.nansum((v1 - v0)[km_], 0)
            fu = dif_u / t0u
            bas0 = np.nansum(t0u * u.area) / A; dbas = np.nansum(dif_u * u.area) / A
            dd = np.abs(v1 - v0)[km_] > 0.1  # dias x unidades com mudança acima de 0,1 mm no volume diário
            lin.append({"bacia": b.nome, "defeito": nome, "ano": int(y), "dias": int(km_.sum()), "horas_grade": int(km_.sum()) * 24,
                        "dias_unidade_mudam_mais_0p1mm": int(dd.sum()),
                        "bacia_dif_mm": round(float(dbas), 2), "bacia_frac": round(float(dbas / bas0), 4),
                        "unid_mais_1pct": int((np.abs(fu) > 0.01).sum()), "unid_mais_5pct": int((np.abs(fu) > 0.05).sum()),
                        "area_mais_5pct": round(float(u.area[np.abs(fu) > 0.05].sum() / A), 3),
                        "unid_max": u.cobacia[int(np.nanargmax(np.abs(fu)))], "unid_max_frac": round(float(fu[int(np.nanargmax(np.abs(fu)))]), 3)})
T = pd.DataFrame(lin)
C.salva("tabela_efeitos_defeitos.csv", T)
with pd.option_context("display.width", 300, "display.max_columns", 20):
    print(T.to_string(index=False))
