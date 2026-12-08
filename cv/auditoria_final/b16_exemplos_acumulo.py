"""b16: exemplos de valores pós-lacuna do 02248005 e do 02243159; os retirados pela C3 eram pós-lacuna?"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import comum as C

pd.set_option("display.width", 220)
for b, c in ((C.bacia_jg(), "02248005"), (C.bacia_preto(), "02243159")):
    rede = C.le_rede(b.rede_final)
    pre = C.le_rede(b.rede_pre_c3)
    cols = list(rede.columns)
    pxy = C.xy(b, cols)
    d = np.hypot(pxy[:, None, 0] - pxy[None, :, 0], pxy[:, None, 1] - pxy[None, :, 1])
    w = 1.0 / np.maximum(d, 50.0) ** 2
    np.fill_diagonal(w, 0)
    R = pre.to_numpy(); ok = np.isfinite(R); Rv = np.where(ok, R, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        loo = (Rv @ w.T) / (ok.astype(float) @ w.T)
    j = cols.index(c)
    s = R[:, j]
    lin = []
    for i in range(1, len(s)):
        if np.isfinite(s[i]) and not np.isfinite(s[i - 1]):
            k = i - 1
            while k >= 0 and not np.isfinite(s[k]):
                k -= 1
            gap = i - 1 - k
            acc = np.nansum(loo[k + 1:i + 1, j])
            lin.append({"dia": str(pre.index[i].date()), "lacuna_dias": gap, "valor": s[i], "idw_dia": round(float(loo[i, j]), 1),
                        "idw_lacuna_mais_dia": round(float(acc), 1), "final": rede.iat[i, j]})
    L = pd.DataFrame(lin)
    L = L[pd.to_datetime(L.dia).dt.year.isin(list(b.anos) + [2015])]
    print("=" * 80)
    print(b.nome, c, "dias pós-lacuna:", len(L), "| distribuição da lacuna:", L.lacuna_dias.value_counts().sort_index().to_dict())
    print(L.sort_values("valor", ascending=False).head(12).to_string(index=False))
    print("soma dos valores pós-lacuna:", round(float(L.valor.sum()), 1), "| IDW do dia:", round(float(L.idw_dia.sum()), 1),
          "| IDW da lacuna mais o dia:", round(float(L.idw_lacuna_mais_dia.sum()), 1))
    print("dias da semana dos pós-lacuna:", pd.to_datetime(L.dia).dt.day_name().value_counts().to_dict())
