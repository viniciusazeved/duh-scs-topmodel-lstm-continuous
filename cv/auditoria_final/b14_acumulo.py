"""b14: o excesso do 02248005 está nos dias depois de lacuna? (relato do item h). Varre todos os postos das duas bacias."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import comum as C

T = pd.read_csv(C.SAIDA / "d_teste_dia_posto_ano_JG.csv", dtype={"codigo": str})
print(T[T.codigo == "02248005"][["ano", "dias_conv", "r_-1_v1", "r_+0_v1", "r_+1_v1", "classe_v1", "r_-1_im", "r_+0_im", "r_+1_im", "classe_im"]].round(3).to_string())
for b in (C.bacia_jg(), C.bacia_preto()):
    rede = C.le_rede(b.rede_final)
    cols = list(rede.columns)
    pxy = C.xy(b, cols)
    d = np.hypot(pxy[:, None, 0] - pxy[None, :, 0], pxy[:, None, 1] - pxy[None, :, 1])
    w = 1.0 / np.maximum(d, 50.0) ** 2
    np.fill_diagonal(w, 0)
    R = rede.to_numpy(); ok = np.isfinite(R); Rv = np.where(ok, R, 0.0)
    num = Rv @ w.T; den = ok.astype(float) @ w.T
    with np.errstate(invalid="ignore", divide="ignore"):
        loo = num / den
    usados = rede.index.year.isin(list(b.anos))
    lin = []
    for j, c in enumerate(cols):
        s = R[:, j]
        valido = np.isfinite(s) & np.isfinite(loo[:, j]) & usados
        prev_nan = np.zeros(len(s), bool)
        prev_nan[1:] = ~np.isfinite(s[:-1])
        g = valido & prev_nan
        n = valido & ~prev_nan
        if g.sum() < 10:
            continue
        # soma do posto e soma da referência no dia e nos dias de lacuna anteriores (até 10 dias)
        ref_g = []
        for i in np.where(g)[0]:
            k = i - 1
            acc = loo[i, j]
            while k >= 0 and not np.isfinite(s[k]) and i - k <= 10:
                acc += loo[k, j] if np.isfinite(loo[k, j]) else 0.0
                k -= 1
            ref_g.append(acc)
        rg = s[g].sum() / loo[g, j].sum() if loo[g, j].sum() > 0 else np.nan
        rg_acc = s[g].sum() / np.sum(ref_g) if np.sum(ref_g) > 0 else np.nan
        rn = s[n].sum() / loo[n, j].sum() if loo[n, j].sum() > 0 else np.nan
        lin.append({"codigo": c, "dias_pos_lacuna": int(g.sum()), "razao_pos_lacuna": rg, "razao_pos_lacuna_vs_acumulado": rg_acc,
                    "dias_normais": int(n.sum()), "razao_normal": rn})
    L = pd.DataFrame(lin).sort_values("razao_pos_lacuna", ascending=False)
    print("=" * 80)
    print(b.nome)
    print(L.head(8).round(2).to_string(index=False))
    C.salva(f"h_acumulo_pos_lacuna_{b.nome}.csv", L)
