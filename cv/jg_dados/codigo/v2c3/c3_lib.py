"""C3 (valor diário isolado), item 1 da emenda das 04:11 de `../../../REGRA_FONTE_E_C2_CHUVA.md`, com os detalhes de
implementação do item 3 de `../../chuva/v2c3/CRITERIOS_V2C3.md`. Código novo da V2c3 (não é cópia).

Candidato: valor diário V > 100 mm de um posto s no dia D, na rede final (depois da regra de fonte e da C2).
Vizinhos: os 3 convencionais da rede final mais próximos de s (EPSG 31982, coordenadas da rede, desempate pelo código)
que têm valor no dia D; com menos de 3, nada sai. O valor vira NaN quando valem as três condições:
  (a) em cada vizinho, o maior valor entre D-1, D e D+1 < 0,20 V;
  (b) na V1 da ottobacia de s (soma de 7 h a 7 h local, 20 h ou mais), o maior valor entre D-1, D e D+1 < V/3;
  (c) no IMERG da mesma ottobacia (idem), o maior valor entre D-1, D e D+1 < V/3.
O maior valor é tomado entre os dias com valor; em (b) e (c) o dia D precisa ter valor válido, senão a condição não
vale e o valor fica. Todos os candidatos são avaliados na rede final antes de qualquer retirada (uma passada só).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import v2c_lib as vl
from v2c_lib import cl, dd

LIMIAR_MM = 100.0
N_VIZ = 3
FRAC_VIZ = 0.20
FRAC_REF = 1.0 / 3.0
UM_DIA = pd.Timedelta(days=1)


def _tres(s: pd.Series, dia: pd.Timestamp) -> list[float]:
    return [float(s.get(dia + k * UM_DIA, np.nan)) for k in (-1, 0, 1)]


def _maior(v: list[float]) -> float:
    x = [a for a in v if not np.isnan(a)]
    return max(x) if x else np.nan


def aplica_c3(rede: pd.DataFrame, meta: pd.DataFrame, v1_df: pd.DataFrame, d: dict,
              kmap: dict[tuple[str, int], int]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Devolve a rede com os valores retirados em NaN, a tabela de candidatos (com os números das três condições) e um
    resumo. `rede`: dia x posto (rede final, depois da C2); `v1_df`: V1 da construção na grade (float64, UTC);
    `d["imerg"]`: IMERG horário da etapa 2 na grade; `kmap`: k da C2 por (posto, ano de rótulo), só para relato."""
    cols = list(rede.columns)
    cx, cy = cl.xy(meta, cols, vl.EPSG)
    X, Y = cx.to_numpy(np.float64), cy.to_numpy(np.float64)
    dist = np.hypot(X[:, None] - X[None, :], Y[:, None] - Y[None, :])
    otto = dd.ottobacia_do_posto(meta, cols, d["ot_idx"], d["ordem"], vl.EPSG)
    obs = sorted(set(otto.ottobacia))
    r_v1 = dd.referencias(v1_df, obs)[0]
    r_im = dd.referencias(d["imerg"], obs)[0]
    M = rede.to_numpy(np.float64)
    idx = pd.DatetimeIndex(rede.index)
    pos = {t: i for i, t in enumerate(idx)}
    ok = ~np.isnan(M)
    cand = np.zeros_like(ok)
    cand[ok] = M[ok] > LIMIAR_MM
    lin, sair = [], []
    for i, j in zip(*np.nonzero(cand)):
        D, V, s = idx[i], float(M[i, j]), cols[j]
        o = otto.at[s, "ottobacia"]
        com_valor = [q for q in range(len(cols)) if q != j and ok[i, q]]
        viz = sorted(com_valor, key=lambda q: (dist[j, q], cols[q]))[:N_VIZ]
        r = {"codigo": s, "nome": str(meta.at[s, "nome"]), "operadora": str(meta.at[s, "Operadora_Sigla"]),
             "fonte": str(meta.at[s, "fonte_valores"]) if "fonte_valores" in meta.columns else "",
             "dia": D.date().isoformat(), "ano": int(D.year), "valor_mm": round(V, 2),
             "k_c2_no_ano": int(kmap.get((s, int(D.year)), 0)), "ottobacia": o,
             "postos_com_valor_no_dia": int(ok[i].sum()), "vizinhos_com_valor": int(len(com_valor))}
        cond_a = len(viz) == N_VIZ
        for n, q in enumerate(viz, start=1):
            vals = []
            for k in (-1, 0, 1):
                ii = pos.get(D + k * UM_DIA)
                vals.append(float(M[ii, q]) if ii is not None else np.nan)
            mx = _maior(vals)
            r[f"viz{n}"] = cols[q]
            r[f"viz{n}_dist_km"] = round(float(dist[j, q]) / 1000.0, 2)
            r[f"viz{n}_D-1"], r[f"viz{n}_D"], r[f"viz{n}_D+1"] = (round(x, 2) if not np.isnan(x) else None for x in vals)
            r[f"viz{n}_max_sobre_V"] = round(mx / V, 4)
            cond_a = cond_a and bool(mx < FRAC_VIZ * V)
        r["cond_a_vizinhos"] = bool(cond_a)
        for nome, ref in (("v1", r_v1), ("imerg", r_im)):
            vals = _tres(ref[o], D)
            mx = _maior(vals)
            r[f"{nome}_D-1"], r[f"{nome}_D"], r[f"{nome}_D+1"] = (round(x, 2) if not np.isnan(x) else None for x in vals)
            r[f"{nome}_max_sobre_V"] = None if np.isnan(mx) else round(mx / V, 4)
            r[f"{nome}_dia_D_valido"] = bool(not np.isnan(vals[1]))
            r[f"cond_{'b_v1' if nome == 'v1' else 'c_imerg'}"] = bool(not np.isnan(vals[1]) and mx < FRAC_REF * V)
        r["sai"] = bool(len(viz) == N_VIZ and r["cond_a_vizinhos"] and r["cond_b_v1"] and r["cond_c_imerg"])
        motivos = []
        if len(viz) < N_VIZ:
            motivos.append("menos de 3 vizinhos com valor no dia")
        elif not r["cond_a_vizinhos"]:
            motivos.append("(a) vizinho com 0,20 V ou mais")
        if not r["cond_b_v1"]:
            motivos.append("(b) V1 sem dia D valido" if not r["v1_dia_D_valido"] else "(b) V1 com V/3 ou mais")
        if not r["cond_c_imerg"]:
            motivos.append("(c) IMERG sem dia D valido" if not r["imerg_dia_D_valido"] else "(c) IMERG com V/3 ou mais")
        r["motivo_fica"] = "; ".join(motivos) if not r["sai"] else ""
        lin.append(r)
        if r["sai"]:
            sair.append((i, j))
    tab = pd.DataFrame(lin)
    if len(tab):
        tab = tab.sort_values(["dia", "codigo"]).reset_index(drop=True)
    out = rede.copy()
    for i, j in sair:
        out.iat[i, j] = np.nan
    n_antes = pd.Series(ok.sum(axis=1), index=idx)
    n_depois = out.notna().sum(axis=1)
    menos3 = [t.date().isoformat() for t in idx[(n_antes >= 3) & (n_depois < 3)]]
    resumo = {"candidatos": int(len(tab)), "retirados": int(len(sair)),
              "candidatos_por_ano": {int(a): int(n) for a, n in tab.groupby("ano").size().items()} if len(tab) else {},
              "retirados_por_ano": ({int(a): int(n) for a, n in tab[tab.sai].groupby("ano").size().items()}
                                    if len(tab) else {}),
              "dias_que_ficaram_com_menos_de_3_postos": menos3,
              "dias_posto_antes": int(ok.sum()), "dias_posto_depois": int(out.notna().sum().sum())}
    assert resumo["dias_posto_depois"] == resumo["dias_posto_antes"] - resumo["retirados"]
    return out, tab, resumo
