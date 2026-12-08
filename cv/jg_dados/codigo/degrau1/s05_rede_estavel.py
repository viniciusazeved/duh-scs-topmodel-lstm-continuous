"""Degrau 1, passo s05: informativo (i), rede estável (critério 8.1 do `../../chuva/degrau1/CRITERIOS_DEGRAU1.md`).
Sem veredito e sem mudar regra ou série.

A V2 construída como a V2_deg1 (mesmo `deg1_pipeline.constroi`), com a rede convencional reduzida aos postos da rede
do degrau que têm valor em 90% ou mais dos dias convencionais (rótulo D) de cada ano de 2016 a 2023. A rede reduzida
vale para tudo (volume, referência do QC e par do R3).

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B s05_rede_estavel.py
Saídas em ../../chuva/degrau1/: chuva_v2_rede_estavel_62776800.h5, rede_estavel_postos.csv e
relatorio_s05_rede_estavel.json.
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


def razoes(acc: dict) -> dict:
    an = acc["anual"]
    return {int(a): round(float(an.loc[a, "V2"] / an.loc[a, "mediana_grades"]), 4) for a in range(2016, 2024)}


def salto(r: dict) -> float:
    return float(np.mean([r[a] for a in range(2020, 2024)]) - np.mean([r[a] for a in range(2016, 2020)]))


def main() -> None:
    dl.inicia_log("s05")
    rel = {"inicio": dl.agora_local()}
    conv = pd.read_parquet(dl.D1 / "rede_convencional_deg1_62776800.parquet")
    meta = pd.read_parquet(dl.D1 / "meta_convencional_deg1_62776800.parquet").set_index("codigo")
    cob = {}
    for a in range(2016, 2024):
        nd = (pd.Timestamp(f"{a + 1}-01-01") - pd.Timestamp(f"{a}-01-01")).days
        cob[a] = conv.loc[f"{a}-01-01":f"{a}-12-31"].notna().sum() / nd
    cob = pd.DataFrame(cob)
    estavel = [c for c in conv.columns if (cob.loc[c] >= 0.9).all()]
    t = cob.copy()
    t["estavel"] = t.index.isin(estavel)
    t["operadora"] = [str(meta.at[c, "Operadora_Sigla"]) for c in t.index]
    t["dentro"] = [bool(meta.at[c, "dentro"]) for c in t.index]
    t["nome"] = [str(meta.at[c, "nome"]) for c in t.index]
    t.to_csv(dl.D1 / "rede_estavel_postos.csv", float_format="%.3f")
    rel["postos_estaveis"] = [{"codigo": c, "nome": t.at[c, "nome"], "operadora": t.at[c, "operadora"],
                               "dentro": bool(t.at[c, "dentro"])} for c in estavel]
    rel["n_estaveis"] = len(estavel)
    rel["n_estaveis_dentro"] = int(t.loc[estavel, "dentro"].sum())
    rel["por_operadora"] = t.loc[estavel, "operadora"].value_counts().to_dict()
    print(f"rede estável: {len(estavel)} postos ({rel['n_estaveis_dentro']} dentro):", rel["por_operadora"])
    print(t[t.estavel][["nome", "operadora", "dentro"]].to_string())

    d = dp.dados_etapa3()
    r = dp.constroi(d, conv[estavel], meta)
    destino = dl.D1 / "chuva_v2_rede_estavel_62776800.h5"
    dp.grava_h5(destino, d, r, conv[estavel], "telemqc-jg-deg1-rede-estavel-2026-11-22 (informativo, sem veredito)",
                "rede estavel: postos com 90% ou mais dos dias em cada ano de 2016 a 2023", dl.D1 / "CRITERIOS_DEGRAU1.md")
    rel["qc"] = {"convencao_data": r["res"]["convencao_data"], "marcacoes": r["res"]["marcacoes"],
                 "postos_fora_r4": r["res"]["postos_fora_r4"]}
    rel["v2"] = r["info_v2"]
    acc = dp.aceitacao(destino)
    acc_d1 = dp.aceitacao(dl.D1 / "chuva_v2_deg1_62776800.h5")
    rr, rd = razoes(acc), razoes(acc_d1)
    s_est, s_d1 = salto(rr), salto(rd)
    rel["v2_sobre_mediana"] = {"rede_estavel": rr, "v2_deg1": rd}
    rel["salto_2016_2019_para_2020_2023"] = {"rede_estavel": round(s_est, 4), "v2_deg1": round(s_d1, 4),
                                             "fracao": round(s_est / s_d1, 3) if s_d1 != 0 else None}
    if s_d1 > 0:
        rel["leitura_fixada"] = ("compatível com a hipótese de composição da rede" if s_est <= 0.5 * s_d1 else
                                 "a mudança de composição não explica a maior parte do salto")
    else:
        rel["leitura_fixada"] = "sem salto na V2_deg1; a leitura fixada não se aplica"
    qa = acc["qa_tab"]
    rel["q_sobre_p"] = {"rede_estavel": {int(a): round(float(qa.loc[a, "q_mm"] / acc["anual"].loc[a, "V2"]), 4)
                                         for a in range(2017, 2024)},
                        "v2_deg1": {int(a): round(float(qa.loc[a, "q_mm"] / acc_d1["anual"].loc[a, "V2"]), 4)
                                    for a in range(2017, 2024)}}
    for k in ("rede_estavel", "v2_deg1"):
        v = np.array(list(rel["q_sobre_p"][k].values()))
        rel["q_sobre_p"][k + "_cv"] = round(float(v.std(ddof=1) / v.mean()), 4)
    rel["testes_so_informacao"] = dp.normaliza(acc["testes"]["V2"]["decisivo"])
    rel["passaria_A1_A4_so_informacao"] = bool(acc["testes"]["V2"]["decisivo"]["passa"])
    rel["anual"] = {int(a): {"V2_rede_estavel": round(float(acc["anual"].loc[a, "V2"]), 1),
                             "V2_deg1": round(float(acc_d1["anual"].loc[a, "V2"]), 1),
                             "mediana_grades": round(float(acc["anual"].loc[a, "mediana_grades"]), 1)}
                    for a in range(2016, 2026)}
    rel["saida"] = {"arquivo": str(destino), "sha256": dl.sha256(destino)}
    rel["fim"] = dl.agora_local()
    dl.grava_json(dl.D1 / "relatorio_s05_rede_estavel.json", rel)
    print("V2/mediana:", rel["v2_sobre_mediana"])
    print("salto:", rel["salto_2016_2019_para_2020_2023"], "->", rel["leitura_fixada"])
    print("Q/P:", rel["q_sobre_p"])
    print("testes (só informação):", json.dumps(rel["testes_so_informacao"], ensure_ascii=False)[:3000])
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
