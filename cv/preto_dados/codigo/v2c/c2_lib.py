"""Funções da C2 da V2c da JG (jg_dados/codigo/v2c/v2c_lib.py), copiadas sem edição pelo c00_copia.py (critério 1.4 de
../../chuva_v2c/CRITERIOS_V2C_P.md): o texto de cada função saiu do arquivo de origem pelo ast, e o AST foi conferido igual.
"""

from __future__ import annotations

import numpy as np
import pandas as pd



def junta_testes(t_v1: pd.DataFrame, t_im: pd.DataFrame) -> pd.DataFrame:
    cols = ["codigo", "ano", "ottobacia", "dias_conv", "n_k-1", "r_k-1", "n_k+0", "r_k+0", "n_k+1", "r_k+1", "classe",
            "k_melhor"]
    a = t_v1.reindex(columns=cols)
    b = t_im.reindex(columns=cols).drop(columns=["ottobacia", "dias_conv"])
    m = a.merge(b, on=["codigo", "ano"], suffixes=("_v1", "_im"))
    corr = (m.classe_v1 == "deslocado") & (m.classe_im == "deslocado") & (m.k_melhor_v1 == m.k_melhor_im)
    m["k_c2"] = np.where(corr, m.k_melhor_v1.fillna(0), 0).astype(int)
    return m


def aplica_c2(conv: pd.DataFrame, kmap: dict[tuple[str, int], int]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Critério 3.6: rótulo D do posto-ano corrigido passa a D − k; borda do ano pela regra da emenda (2c)."""
    cols_corr = sorted({c for c, _ in kmap})
    novos = {}
    lin, info = [], {}
    for c in cols_corr:
        s = conv[c].dropna()
        novo: dict[pd.Timestamp, float] = {}
        n_desc = 0
        for dia, val in s.items():
            a = dia.year
            k = int(kmap.get((c, a), 0))
            if k == 0:
                destino = dia
            else:
                destino = dia - pd.Timedelta(days=k)
                a2 = destino.year
                if not (a2 == a or int(kmap.get((c, a2), 0)) == k):
                    lin.append({"codigo": c, "tipo": "valor descartado (sairia do ano)", "rotulo_original": dia.date(),
                                "rotulo_novo": destino.date(), "ano": a, "k": k, "valor_mm": float(val)})
                    n_desc += 1
                    continue
            if destino in novo:
                raise SystemExit(f"PARADA (critério 3.6): dois valores no mesmo dia {destino.date()} em {c}")
            novo[destino] = float(val)
        ns = pd.Series(novo, dtype=float).sort_index()
        anos_corr = sorted({a for (cc, a), k in kmap.items() if cc == c and k != 0})
        antes = set(s.index[s.index.year.isin(anos_corr)])
        depois = set(ns.index[ns.index.year.isin(anos_corr)])
        for dia in sorted(antes - depois):
            lin.append({"codigo": c, "tipo": "dia com valor antes e ausente depois", "rotulo_original": dia.date(),
                        "rotulo_novo": None, "ano": dia.year, "k": int(kmap.get((c, dia.year), 0)),
                        "valor_mm": float(s[dia])})
        assert len(ns) == len(s) - n_desc, f"conservação de dias falhou em {c}"
        novos[c] = ns
        info[c] = {"dias_antes": int(len(s)), "dias_depois": int(len(ns)), "descartados": n_desc,
                   "anos_corrigidos": anos_corr}
    idx = conv.index
    for ns in novos.values():
        idx = idx.union(ns.index)
    out = conv.reindex(idx)
    for c, ns in novos.items():
        out[c] = ns.reindex(idx)
    return out, pd.DataFrame(lin), info


def contagem_classes(tab: pd.DataFrame, anos) -> pd.DataFrame:
    t = tab[tab.ano.isin(list(anos))]
    r = t.groupby(["ano", "classe"]).size().unstack(fill_value=0)
    for k in ("alinhado", "deslocado", "indefinido", "sem teste"):
        if k not in r.columns:
            r[k] = 0
    return r[["alinhado", "deslocado", "indefinido", "sem teste"]]
