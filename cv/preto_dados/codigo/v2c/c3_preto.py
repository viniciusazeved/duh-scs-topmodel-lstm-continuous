"""C3 do Preto (valor diário isolado): item 1 da emenda das 04:11 de ../../../REGRA_FONTE_E_C2_CHUVA.md, com os
detalhes do critério 5 de ../../chuva_v2c/CRITERIOS_V2C_P.md. Código novo, escrito pelo texto da regra; a aplica_c3 da
JG (origem_jg/c3_lib.py) só confere o resultado (critério 5.9 ii). A tabela usa os mesmos nomes de coluna e o mesmo
arredondamento da tabela da JG, para que a conferência seja direta.

Regra: candidato é o valor diário V > 100 mm de um posto s no dia D, na rede depois da C2. Vizinhos: os 3 postos da
mesma rede mais próximos de s (EPSG 31983, coordenadas do postos_meta pelo chuva_lib.xy; empate pelo código) que têm
valor no dia D; com menos de 3, nada sai. V vira NaN quando valem ao mesmo tempo:
  (a) em cada vizinho, o maior valor entre D-1, D e D+1 (os dias com valor) < 0,20 V;
  (b) na V1 da unidade de s, somada de 7 h a 7 h local com 20 h ou mais, o maior valor entre D-1, D e D+1 (os dias
      válidos) < V/3, com o dia D válido;
  (c) o mesmo com o IMERG da etapa 2.
Uma passada: todos os candidatos são avaliados antes de qualquer retirada. Só a rede do volume muda.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import chuva_lib as cl
import diag_lib as dd

LIMIAR_MM = 100.0
N_VIZINHOS = 3
FRACAO_VIZINHO = 0.20
FRACAO_REFERENCIA = 1.0 / 3.0
UM_DIA = pd.Timedelta(days=1)


def _r(x: float, casas: int):
    return None if np.isnan(x) else round(float(x), casas)


def _maior(xs: list[float]) -> float:
    validos = [x for x in xs if not np.isnan(x)]
    return max(validos) if validos else np.nan


def aplica_c3(rede: pd.DataFrame, meta: pd.DataFrame, v1_df: pd.DataFrame, im_df: pd.DataFrame, otto: pd.DataFrame,
              kmap: dict, epsg: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """`rede`: dia x posto, depois da C2; `v1_df` e `im_df`: V1 da construção e IMERG na grade (mm/h, UTC);
    `otto`: unidade de cada posto (diag_lib.ottobacia_do_posto); `kmap`: k da C2 por (posto, ano), só para relato.
    Devolve a rede depois da C3, a tabela dos candidatos e um resumo."""
    codigos = list(rede.columns)
    px, py = cl.xy(meta, codigos, epsg)
    px, py = px.to_numpy(np.float64), py.to_numpy(np.float64)
    valores = rede.to_numpy(np.float64)
    dias = pd.DatetimeIndex(rede.index)
    linha = {d: i for i, d in enumerate(dias)}
    unidades = sorted(set(otto.ottobacia))
    soma = {"v1": dd.referencias(v1_df, unidades)[0], "imerg": dd.referencias(im_df, unidades)[0]}
    candidatos, retirar = [], []
    for i, D in enumerate(dias):
        com_valor = np.flatnonzero(~np.isnan(valores[i]))
        for j in com_valor:
            V = float(valores[i, j])
            if not V > LIMIAR_MM:
                continue
            s = codigos[j]
            u = otto.at[s, "ottobacia"]
            outros = [int(q) for q in com_valor if q != j]
            dist = {q: float(np.hypot(px[q] - px[j], py[q] - py[j])) for q in outros}
            viz = sorted(outros, key=lambda q: (dist[q], codigos[q]))[:N_VIZINHOS]
            r = {"codigo": s, "nome": str(meta.at[s, "nome"]), "dia": D.date().isoformat(), "ano": int(D.year),
                 "valor_mm": round(V, 2), "k_c2_no_ano": int(kmap.get((s, int(D.year)), 0)), "ottobacia": u,
                 "postos_com_valor_no_dia": int(len(com_valor)), "vizinhos_com_valor": int(len(outros))}
            ok_a = len(viz) == N_VIZINHOS
            for n, q in enumerate(viz, start=1):
                tres = [float(valores[linha[D + k * UM_DIA], q]) if (D + k * UM_DIA) in linha else np.nan
                        for k in (-1, 0, 1)]
                maior = _maior(tres)
                r[f"viz{n}"] = codigos[q]
                r[f"viz{n}_dist_km"] = round(dist[q] / 1000.0, 2)
                r[f"viz{n}_D-1"], r[f"viz{n}_D"], r[f"viz{n}_D+1"] = (_r(x, 2) for x in tres)
                r[f"viz{n}_max_sobre_V"] = round(maior / V, 4)
                ok_a = ok_a and bool(maior < FRACAO_VIZINHO * V)
            r["cond_a_vizinhos"] = bool(ok_a)
            ok_ref = {}
            for nome, cond in (("v1", "cond_b_v1"), ("imerg", "cond_c_imerg")):
                serie = soma[nome][u]
                tres = [float(serie.get(D + k * UM_DIA, np.nan)) for k in (-1, 0, 1)]
                maior = _maior(tres)
                r[f"{nome}_D-1"], r[f"{nome}_D"], r[f"{nome}_D+1"] = (_r(x, 2) for x in tres)
                r[f"{nome}_max_sobre_V"] = _r(maior / V, 4)
                r[f"{nome}_dia_D_valido"] = bool(not np.isnan(tres[1]))
                ok_ref[nome] = bool(not np.isnan(tres[1]) and maior < FRACAO_REFERENCIA * V)
                r[cond] = ok_ref[nome]
            r["sai"] = bool(ok_a and ok_ref["v1"] and ok_ref["imerg"])
            motivo = []
            if len(viz) < N_VIZINHOS:
                motivo.append("menos de 3 vizinhos com valor no dia")
            elif not ok_a:
                motivo.append("(a) vizinho com 0,20 V ou mais")
            for nome, letra, rot in (("v1", "b", "V1"), ("imerg", "c", "IMERG")):
                if not ok_ref[nome]:
                    motivo.append(f"({letra}) {rot} sem dia D valido" if not r[f"{nome}_dia_D_valido"]
                                  else f"({letra}) {rot} com V/3 ou mais")
            r["motivo_fica"] = "" if r["sai"] else "; ".join(motivo)
            candidatos.append(r)
            if r["sai"]:
                retirar.append((i, j))
    tab = pd.DataFrame(candidatos)
    if len(tab):
        tab = tab.sort_values(["dia", "codigo"]).reset_index(drop=True)
    saida = rede.copy()
    for i, j in retirar:
        saida.iat[i, j] = np.nan
    antes = pd.Series((~np.isnan(valores)).sum(axis=1), index=dias)
    depois = saida.notna().sum(axis=1)
    resumo = {"candidatos": int(len(tab)), "retirados": int(len(retirar)),
              "candidatos_por_ano": ({int(a): int(n) for a, n in tab.groupby("ano").size().items()} if len(tab) else {}),
              "retirados_por_ano": ({int(a): int(n) for a, n in tab[tab.sai].groupby("ano").size().items()}
                                    if len(tab) else {}),
              "dias_que_ficaram_com_menos_de_3_postos": [d.date().isoformat() for d in dias[(antes >= 3) & (depois < 3)]],
              "dias_posto_antes": int((~np.isnan(valores)).sum()), "dias_posto_depois": int(saida.notna().sum().sum())}
    assert resumo["dias_posto_depois"] == resumo["dias_posto_antes"] - resumo["retirados"]
    return saida, tab, resumo
