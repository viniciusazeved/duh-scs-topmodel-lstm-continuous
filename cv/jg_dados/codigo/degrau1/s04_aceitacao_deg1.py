"""Degrau 1, passo s04: aceitação A1 a A4 da V2_deg1 (critério 7 do `../../chuva/degrau1/CRITERIOS_DEGRAU1.md`), com
a conferência de que a mesma função reproduz os testes da etapa 3 no h5 da etapa 3.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B s04_aceitacao_deg1.py
Saídas em ../../chuva/degrau1/: aceitacao_mensal_deg1_62776800.csv, aceitacao_anual_deg1_62776800.csv,
aceitacao_jun_set_deg1_62776800.csv e relatorio_s04_aceitacao.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import deg1_lib as dl  # noqa: E402
import deg1_pipeline as dp  # noqa: E402


def qp(acc: dict) -> dict:
    anos = list(range(2017, 2024))
    qa, an = acc["qa_tab"], acc["anual"]
    out = {int(a): round(float(qa.loc[a, "q_mm"] / an.loc[a, "V2"]), 4) for a in anos}
    v = np.array(list(out.values()))
    return {"por_ano": out, "cv": round(float(v.std(ddof=1) / v.mean()), 4)}


def main() -> None:
    dl.inicia_log("s04")
    rel = {"inicio": dl.agora_local()}
    # conferência (7.1): a função reproduz os testes da etapa 3
    e3 = dp.aceitacao(dl.CHUVA / "chuva_v2_62776800.h5")
    gravado = json.loads((dl.CHUVA / "relatorio_v06_aceitacao.json").read_text(encoding="utf-8"))
    conf = dp.normaliza(e3["testes"]) == gravado["testes"]
    rel["conferencia_etapa3"] = {"testes_iguais_ao_relatorio_v06": bool(conf),
                                 "veredito": e3["veredito_decisivo"], "veredito_gravado": gravado["veredito_decisivo"]}
    print("conferência com a etapa 3:", rel["conferencia_etapa3"])
    if not conf:
        dl.grava_json(dl.D1 / "relatorio_s04_aceitacao.json", rel)
        raise SystemExit("PARADA (critério 7.1): a função de aceitação não reproduz os testes da etapa 3")

    s02 = json.loads((dl.D1 / "relatorio_s02_series.json").read_text(encoding="utf-8"))
    sem_efeito = bool(s02["degrau_sem_efeito"])
    acc = dp.aceitacao(dl.D1 / "chuva_v2_deg1_62776800.h5")
    acc["mens"].to_csv(dl.D1 / "aceitacao_mensal_deg1_62776800.csv", float_format="%.2f")
    acc["anual"].to_csv(dl.D1 / "aceitacao_anual_deg1_62776800.csv", float_format="%.1f")
    acc["js_tab"].to_csv(dl.D1 / "aceitacao_jun_set_deg1_62776800.csv", float_format="%.1f")
    rel["testes_deg1"] = dp.normaliza(acc["testes"])
    if sem_efeito:
        rel["veredito"] = "DEGRAU SEM EFEITO"
    else:
        rel["veredito"] = "V2_deg1 " + acc["veredito_decisivo"]["V2"]
    rel["veredito_v1_deg1_so_relato"] = acc["veredito_decisivo"]["V1"]
    rel["dias_acrescidos_2016_2023"] = s02["acrescimos"]["dias_2016_2023"]
    an, an3 = acc["anual"], e3["anual"]
    tab = []
    for a in range(2016, 2026):
        tab.append({"ano": a, "V2_deg1": round(float(an.loc[a, "V2"]), 1), "V2_etapa3": round(float(an3.loc[a, "V2"]), 1),
                    "V1_deg1": round(float(an.loc[a, "V1"]), 1), "IDW_conv_deg1": round(float(an.loc[a, "IDW convencional"]), 1),
                    "mediana_grades": round(float(an.loc[a, "mediana_grades"]), 1),
                    "V2_deg1_sobre_mediana": round(float(an.loc[a, "V2"] / an.loc[a, "mediana_grades"]), 3),
                    "V2_etapa3_sobre_mediana": round(float(an3.loc[a, "V2"] / an3.loc[a, "mediana_grades"]), 3)})
    rel["anual"] = tab
    rel["q_sobre_p_v2_deg1"] = qp(acc)
    rel["q_sobre_p_v2_etapa3"] = qp(e3)
    rel["vazao"] = {"info_qc": acc["info_q"], "anual": acc["qa_tab"].to_dict(orient="index")}
    rel["jun_set"] = acc["js_tab"].round(1).to_dict(orient="index")
    rel["fim"] = dl.agora_local()
    dl.grava_json(dl.D1 / "relatorio_s04_aceitacao.json", rel)
    print("VEREDITO DO DEGRAU 1:", rel["veredito"])
    print(json.dumps(rel["testes_deg1"]["V2"]["decisivo"], indent=1, ensure_ascii=False)[:5000])
    print(pd.DataFrame(tab).to_string(index=False))
    print("Q/P V2_deg1:", rel["q_sobre_p_v2_deg1"], "| etapa 3:", rel["q_sobre_p_v2_etapa3"])
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
