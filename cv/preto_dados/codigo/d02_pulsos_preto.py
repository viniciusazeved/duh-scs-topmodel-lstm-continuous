"""d02: máscara de pulsos do Preto (58585000) na vazão em UTC (critérios 2.1 a 2.4 de ../dataset/CRITERIOS_ETAPA4.md).
Base: jg_dados/codigo/d02_pulsos_jg.py e, no descritivo das excursões, d05_pulsos_preto.py (cópias em origem/jg_*).

Roda a cópia sem edição do detector (origem/37_pulsos_comum.py; FATOR 1,5, J 3, margem 1) na vazão-alvo do d01, de
2021-01-01 00:00 a 2025-12-31 23:00 UTC, e compara com a máscara antiga da série do P1 (../pulsos/, d05 da JG),
alinhada pela hora UTC real. Saídas em ../dataset/pulsos/: pulsos_mascara_58585000.csv (grade inteira) e
pulsos_eventos_58585000.csv, e ../dataset/relatorio_d02_pulsos.json.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B d02_pulsos_preto.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dataset_lib as L  # noqa: E402

L.inicia_log("d02")
rel = {"script": "d02_pulsos_preto.py", "rodado_em": L.agora_local(), "convencao": "utc",
       "criterios_sha256": L.sha_criterios(), "detector": {"arquivo": "origem/37_pulsos_comum.py",
       "sha256": L.sha256(L.COD / "origem" / "37_pulsos_comum.py"), "FATOR": L.FATOR, "J": L.J, "MARGEM": L.MARGEM}}

arq_q = L.DATASET / "vazao_58585000_horaria.csv"
rel["entrada"] = {"arquivo": arq_q.name, "sha256": L.sha256(arq_q)}
alvo = pd.read_csv(arq_q, index_col=0, parse_dates=True)
grade = L.grade_utc()
assert (alvo.index == grade).all()
t0, t1 = L.T0_VAZAO, L.T1_VAZAO
q = alvo.vazao_m3s[t0:t1]
m, ev = L.mascara_pulsos(q)
rel["resumo"] = L.resumo_mascara(q, m, ev, L.ANOS_VAZAO)
print("eventos:", len(ev), "| horas marcadas:", int(m.sum()), "| horas marcadas sem vazao:",
      int((m & q.isna().to_numpy()).sum()), "| horas validas:", int(q.notna().sum()))

mask_grade = pd.Series(0, index=grade, dtype=np.uint8)
mask_grade.loc[q.index[m]] = 1

# 2.2) contra a máscara antiga (série do P1, d05 da JG), pela hora UTC real
ant = pd.read_csv(L.PULSOS_ANTIGA / "pulsos_mascara_58585000.csv", parse_dates=["hora_rotulo_p1", "hora_utc_real"])
ma = pd.Series(ant.pulse_mask.astype(bool).to_numpy(), index=pd.DatetimeIndex(ant.hora_utc_real))
comum = ma.index.intersection(q.index)
meu = pd.Series(m, index=q.index).reindex(comum)
dif = (meu != ma.reindex(comum)).to_numpy()
rel["criterio_2_2"] = {"arquivo_antigo": str(L.PULSOS_ANTIGA / "pulsos_mascara_58585000.csv"),
                       "sha256_antigo": L.sha256(L.PULSOS_ANTIGA / "pulsos_mascara_58585000.csv"),
                       "horas_comuns": int(len(comum)), "inicio_comum": comum.min(), "fim_comum": comum.max(),
                       "horas_marcadas_antiga": int(ma.sum()), "horas_marcadas_nova_no_comum": int(meu.sum()),
                       "horas_diferentes": int(dif.sum()), "eventos_nova": int(len(ev)),
                       "passa": bool(len(ev) == 0 and dif.sum() == 0)}
print("2.2:", {k: v for k, v in rel["criterio_2_2"].items() if not k.startswith(("arquivo", "sha"))})


def excursoes(serie: pd.Series) -> dict:
    """Descritivo, sem limiar (a conta do d05 da JG): a maior excursão de dois lados que a regra mede."""
    nc = L.carrega_detector().nucleos(serie, L.J)
    pico = np.fmin(nc.sobe, nc.desce)          # pulso: precisa subir E descer por FATOR
    vale = np.fmax(nc.cai, nc.volta)           # vale: precisa cair E voltar por FATOR
    return {"maior_fator_de_pulso": float(np.nanmax(pico)), "hora_do_maior_pulso": str(pico.idxmax()),
            "maior_fator_de_vale": float(1 / np.nanmin(vale)), "hora_do_maior_vale": str(vale.idxmin()),
            "horas_com_fator_de_pulso_ou_vale_acima_de_1_3": int(((pico >= 1.3) | (vale <= 1 / 1.3)).sum()),
            "horas_com_fator_acima_de_1_2": int(((pico >= 1.2) | (vale <= 1 / 1.2)).sum())}


rel["excursoes_descritivo"] = excursoes(q)
print("excursoes (descritivo):", rel["excursoes_descritivo"])

L.PULSOS_PRETO.mkdir(parents=True, exist_ok=True)
saida = pd.DataFrame({"timestamp_s": L.para_epoch(grade), "vazao_m3s": alvo.vazao_m3s.to_numpy(),
                      "pulse_mask": mask_grade.to_numpy()}, index=grade)
saida.index.name = "hora_utc"
arq_m = L.PULSOS_PRETO / "pulsos_mascara_58585000.csv"
saida.to_csv(arq_m, float_format="%.6f")
evs = ev.drop(columns=[c for c in ("i0", "i1", "m0", "m1") if c in ev.columns]) if len(ev) else ev
arq_e = L.PULSOS_PRETO / "pulsos_eventos_58585000.csv"
evs.to_csv(arq_e, index_label="evento")
rel["saidas"] = {arq_m.name: L.sha256(arq_m), arq_e.name: L.sha256(arq_e)}
rel["mascara_oficial"] = {"arquivo": f"pulsos/{arq_m.name}", "sha256": rel["saidas"][arq_m.name],
                          "horas_marcadas_na_grade": int(mask_grade.sum()), "horas_na_grade": int(len(grade))}
L.grava_json(L.DATASET / "relatorio_d02_pulsos.json", rel)
print("mascara:", arq_m.name, rel["saidas"][arq_m.name], "| ok")
