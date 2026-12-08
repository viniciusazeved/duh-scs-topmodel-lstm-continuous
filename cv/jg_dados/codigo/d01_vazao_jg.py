"""d01: vazão-alvo horária da JG (62776800) na grade da forçante, critérios 1.1 a 1.5 de CRITERIOS_ETAPA4.md.

Saídas: ../dataset/vazao_62776800_horaria.csv (hora UTC, epoch, vazão, número de leituras, defeito) e
../dataset/relatorio_d01_vazao.json. Com --convencao p1_literal grava a variante do item 1.4 com sufixo _p1_literal.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dataset_lib as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--convencao", default="utc", choices=["utc", "p1_literal"])
args = ap.parse_args()
suf = "" if args.convencao == "utc" else "_p1_literal"
L.inicia_log("d01" + suf)
rel = {"script": "d01_vazao_jg.py", "rodado_em": L.agora_local(), "convencao": args.convencao,
       "criterios_sha256": L.sha_criterios()}

alvo, info = L.vazao_alvo(args.convencao)
rel.update(info)
print("repetidos removidos:", info["repetidos_removidos"])
print(f"defeito: {info['horas_defeito']} h na grade, {info['horas_validas_no_defeito_antes_do_corte']} com vazao valida "
      "antes do corte (esperado 424, criterio 1.3)")
rel["criterio_1_3_424_horas"] = info["horas_validas_no_defeito_antes_do_corte"] == 424

q = alvo.vazao_m3s
ano = alvo.index.year
cob = {}
for a in L.ANOS_VAZAO:
    sel = ano == a
    cob[str(a)] = {"horas": int(sel.sum()), "validas": int(q[sel].notna().sum()),
                   "cobertura": round(float(q[sel].notna().mean()), 4), "q_media_m3s": round(float(q[sel].mean()), 3)}
rel["cobertura_por_ano"] = cob
rel["criterio_1_5c_cobertura_min_0_90"] = all(v["cobertura"] >= 0.90 for v in cob.values())
rel["horas_validas_2017_2023"] = int(q.notna().sum())
rel["vazao_fora_2017_2023"] = int(q[(alvo.index < L.T0_VAZAO) | (alvo.index > L.T1_VAZAO)].notna().sum())
print("cobertura por ano:", {k: v["cobertura"] for k, v in cob.items()})

if args.convencao == "utc":
    # 1.5 a) contra a série do portão (UTC)
    hor = pd.read_parquet(L.HORARIO_PORTAO)
    g = hor[hor.codigo == L.CODIGO].copy()
    g["hora"] = g.hora.dt.tz_convert("UTC").dt.tz_localize(None)
    g = g.set_index("hora").sort_index()
    p = g.vazao_m3s.reindex(alvo.index)
    per = (alvo.index >= L.T0_VAZAO) & (alvo.index <= L.T1_VAZAO) & (alvo.defeito_2017.to_numpy() == 0)
    a, b = q[per], p[per]
    mesmo_nan = bool((a.isna() == b.isna()).all())
    ambos = a.notna() & b.notna()
    dif = float((a[ambos] - b[ambos]).abs().max())
    # horas do alvo que o filtro de trecho constante do portão tirou (vazão no bruto, NaN no portão)
    bruto = L.vazao_horaria_bruta(L.leituras_15min()).vazao.reindex(alvo.index)
    tirou_const = int((bruto[per].notna() & p[per].isna()).sum())
    rel["criterio_1_5a"] = {"horas_comparadas": int(per.sum()), "mesmo_padrao_nan": mesmo_nan,
                            "dif_max_m3s": dif, "horas_tiradas_pelo_filtro_constante_do_portao": tirou_const,
                            "passa": bool(mesmo_nan and dif <= 1e-9 and tirou_const == 0)}
    print("1.5a:", rel["criterio_1_5a"])

    # 1.5 b) grade local do estudo de pulsos com o trecho antigo do defeito (23:00 a 11:00 locais)
    loc_idx = pd.date_range("2017-01-01 00:00", "2023-12-31 23:00", freq="h")
    utc_idx = loc_idx + pd.Timedelta(hours=L.LOCAL_UTC_H)
    qb = bruto.reindex(pd.date_range(L.T0_GRADE, "2024-01-01 02:00", freq="h")).reindex(utc_idx)
    antigo = (loc_idx >= "2017-03-12 23:00") & (loc_idx <= "2017-04-05 11:00")
    n_b = int(qb[~antigo].notna().sum())
    rel["criterio_1_5b"] = {"horas_validas_grade_local_defeito_antigo": n_b, "esperado": 58958, "passa": n_b == 58958}
    print("1.5b:", rel["criterio_1_5b"])

    # horas extras e perdidas em relação à grade local do estudo (para a reconciliação do texto)
    rel["reconciliacao_com_estudo_pulsos"] = {
        "validas_2017_01_01_00_a_02_utc": int(q["2017-01-01 00:00":"2017-01-01 02:00"].notna().sum()),
        "validas_2024_01_01_00_a_02_utc_no_bruto": int(bruto["2024-01-01 00:00":"2024-01-01 02:00"].notna().sum()),
        "bordas_novas_do_defeito_com_vazao": int(bruto[[pd.Timestamp("2017-03-13 01:00"),
                                                        pd.Timestamp("2017-04-05 15:00")]].notna().sum())}
    print("reconciliacao:", rel["reconciliacao_com_estudo_pulsos"])

out = alvo.copy()
out.insert(0, "timestamp_s", L.para_epoch(out.index))
out.index.name = "hora_utc" if args.convencao == "utc" else "hora_rotulo_p1_literal"
arq = L.DATASET / f"vazao_62776800_horaria{suf}.csv"
out.to_csv(arq, float_format="%.6f")
rel["saida"] = {"arquivo": arq.name, "sha256": L.sha256(arq), "linhas": len(out)}
L.grava_json(L.DATASET / f"relatorio_d01_vazao{suf}.json", rel)
print("ok", arq)
