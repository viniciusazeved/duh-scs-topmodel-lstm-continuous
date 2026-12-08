"""d02: máscara de pulsos da JG (critérios 2.1 a 2.3 de CRITERIOS_ETAPA4.md).

Roda a cópia sem edição do detector (origem/37_pulsos_comum.py; FATOR 1,5, J 3, margem 1) na vazão-alvo do d01, de
2017-01-01 00:00 a 2023-12-31 23:00 UTC, com o defeito de 2017 já fora, e compara com a máscara do estudo de pulsos
(usinas_pulsos/saida/pulsos_mascara_horaria.csv, coluna mascara_todos, alinhada por hora_utc).
Saídas em ../dataset/pulsos/: pulsos_mascara_62776800.csv (grade inteira), pulsos_eventos_62776800.csv e
../dataset/relatorio_d02_pulsos.json.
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
L.inicia_log("d02" + suf)
rel = {"script": "d02_pulsos_jg.py", "rodado_em": L.agora_local(), "convencao": args.convencao,
       "criterios_sha256": L.sha_criterios(), "detector": {"arquivo": "origem/37_pulsos_comum.py",
       "sha256": L.sha256(L.COD / "origem" / "37_pulsos_comum.py"), "FATOR": L.FATOR, "J": L.J, "MARGEM": L.MARGEM}}

alvo = pd.read_csv(L.DATASET / f"vazao_62776800_horaria{suf}.csv", index_col=0, parse_dates=True)
grade = L.grade_utc()
assert (alvo.index == grade).all()
t0, t1 = L.T0_VAZAO, L.T1_VAZAO
q = alvo.vazao_m3s[t0:t1]
m, ev = L.mascara_pulsos(q)
rel["resumo"] = L.resumo_mascara(q, m, ev, L.ANOS_VAZAO)
print("eventos:", len(ev), "horas marcadas:", int(m.sum()), "horas marcadas sem vazao:", int((m & q.isna().to_numpy()).sum()))

mask_grade = pd.Series(0, index=grade, dtype=np.uint8)
mask_grade.loc[q.index[m]] = 1

if args.convencao == "utc":
    est = pd.read_csv(L.MASCARA_ESTUDO, parse_dates=["hora_local", "hora_utc"])
    me = pd.Series(est.mascara_todos.astype(bool).to_numpy(), index=pd.DatetimeIndex(est.hora_utc))
    comum = me.index.intersection(q.index)
    meu = pd.Series(m, index=q.index).reindex(comum)
    dele = me.reindex(comum)
    a, b = L.DEFEITO_UTC
    j4 = pd.Timedelta(hours=L.J + L.MARGEM)
    zona = (((comum >= a - j4) & (comum <= a + j4)) | ((comum >= b - j4) & (comum <= b + j4))
            | (comum <= me.index.min() + j4) | (comum >= q.index.max() - j4))
    dif = (meu != dele).to_numpy()
    rel["criterio_2_2"] = {"horas_comuns": int(len(comum)), "inicio_comum": comum.min(), "fim_comum": comum.max(),
                           "horas_marcadas_estudo": int(me.sum()), "horas_marcadas_aqui_no_comum": int(meu.sum()),
                           "horas_diferentes_total": int(dif.sum()),
                           "horas_diferentes_fora_das_zonas_de_borda": int((dif & ~zona).sum()),
                           "horas_diferentes": [str(t) for t in comum[dif]],
                           "passa": bool((dif & ~zona).sum() == 0)}
    print("2.2:", {k: v for k, v in rel["criterio_2_2"].items() if k != "horas_diferentes"})
    # eventos do estudo
    ev_est = pd.read_csv(L.PORTAO / "usinas_pulsos" / "saida" / "pulsos_eventos_media_horaria.csv")
    rel["eventos_estudo"] = int(len(ev_est))
    ini_est = pd.DatetimeIndex(pd.to_datetime(ev_est.inicio_pico_local)) + pd.Timedelta(hours=L.LOCAL_UTC_H)
    ini_meu = pd.DatetimeIndex(ev.inicio_pico) if len(ev) else pd.DatetimeIndex([])
    rel["eventos_mesmo_inicio_de_pico"] = int(len(ini_meu.intersection(ini_est)))
    print("eventos do estudo:", len(ev_est), "com o mesmo inicio de pico:", rel["eventos_mesmo_inicio_de_pico"])

L.PULSOS_JG.mkdir(parents=True, exist_ok=True)
saida = pd.DataFrame({"timestamp_s": L.para_epoch(grade), "vazao_m3s": alvo.vazao_m3s.to_numpy(),
                      "pulse_mask": mask_grade.to_numpy()}, index=grade)
saida.index.name = "hora_utc" if args.convencao == "utc" else "hora_rotulo_p1_literal"
arq_m = L.PULSOS_JG / f"pulsos_mascara_62776800{suf}.csv"
saida.to_csv(arq_m, float_format="%.6f")
evs = ev.drop(columns=[c for c in ("i0", "i1", "m0", "m1") if c in ev.columns]) if len(ev) else ev
arq_e = L.PULSOS_JG / f"pulsos_eventos_62776800{suf}.csv"
evs.to_csv(arq_e, index_label="evento")
rel["saidas"] = {arq_m.name: L.sha256(arq_m), arq_e.name: L.sha256(arq_e)}
L.grava_json(L.DATASET / f"relatorio_d02_pulsos{suf}.json", rel)
print("ok")
