"""Etapa 3, passo v08: monta o `../chuva/ACEITACAO_V2_JG.md` (tabelas da aceitação, do QC e dos relatos) a partir
dos CSV e JSON gravados pelos passos v01 a v07. Só formata; nenhuma conta nova além de razões e somas de tabela.

    ..\\ambiente\\.venv\\Scripts\\python.exe -I v08_relatorio.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from chuva_comum import CHUVA, agora_local  # noqa: E402


def f(x, nd: int = 0) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)) or (not isinstance(x, str) and pd.isna(x)):
        return "n/d"
    s = f"{float(x):,.{nd}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def tabela(cab: list[str], linhas: list[list[str]]) -> str:
    out = ["| " + " | ".join(cab) + " |", "|" + "|".join("---" for _ in cab) + "|"]
    out += ["| " + " | ".join(l) + " |" for l in linhas]
    return "\n".join(out)


def main() -> None:
    r6 = json.loads((CHUVA / "relatorio_v06_aceitacao.json").read_text(encoding="utf-8"))
    r4 = json.loads((CHUVA / "relatorio_v04_v1_v2.json").read_text(encoding="utf-8"))
    r7 = json.loads((CHUVA / "diagnostico_recusa_62776800.json").read_text(encoding="utf-8"))
    an = pd.read_csv(CHUVA / "aceitacao_anual_62776800.csv", index_col=0)
    me = pd.read_csv(CHUVA / "aceitacao_mensal_62776800.csv", index_col=0, parse_dates=True)
    js = pd.read_csv(CHUVA / "aceitacao_jun_set_62776800.csv", index_col=0)
    qa = pd.read_csv(CHUVA / "vazao_anual_62776800.csv", index_col=0)
    t2 = r6["testes"]["V2"]["decisivo"]
    t1 = r6["testes"]["V1"]["decisivo"]
    t2b = r6["testes"]["V2"]["2024_2025"]
    L = ["# Aceitação da chuva V2 da Jacaré-Guaçu (62776800)", "",
         f"Gerado por `../codigo/v08_relatorio.py` em {agora_local()}, a partir dos relatórios v04, v06 e v07. "
         "Critérios em `CRITERIOS_V2_JG.md` (gravados às 22:59, mudança C1 às 23:23, antes da aceitação). "
         "Números com vírgula decimal; n/d é sem valor.", "",
         f"**Veredito no período decisivo (2016 a 2023): V2 {r6['veredito_decisivo']['V2']}; "
         f"V1 {r6['veredito_decisivo']['V1']}.**", ""]
    # resumo A1 a A4
    a3f = [a for a, v in t2["A3"].items() if not v["passa"]]
    a4f = [a for a, v in t2["A4"].items() if v["passa"] is False]
    linhas = [["A1 (mês com mediana das grades ≥ 20 mm: razão entre 0,5 e 2,0)",
               f"{t2['A1_meses_avaliados']} meses; fora: " + (", ".join(f"{k} ({f(v, 3)})" for k, v in t2["A1_fora"].items()) or "nenhum"),
               "passa" if not t2["A1_fora"] else "FALHA"],
              ["A2 (total anual dentro de ±20% da mediana das grades)",
               "; ".join(f"{k}: {f(v, 3)}" for k, v in t2["A2_razao_anual"].items()), "passa" if not t2["A2_fora"] else "FALHA"],
              ["A3 (junho a setembro até 1,3 vez o maior das grades)",
               "; ".join(f"{k}: {f(v['total'], 1)} / {f(v['limite'], 1)}" for k, v in t2["A3"].items()),
               "passa" if not a3f else "FALHA (" + ", ".join(a3f) + ")"],
              ["A4 (P menos Q entre 672 e 1.165 mm, anos com vazão ≥ 95%)",
               "; ".join(f"{k}: " + (f(v['P_menos_Q'], 0) if v['P_menos_Q'] is not None else f"sem teste (vazão {f(100 * v['cobertura_q'], 1)}%)")
                         for k, v in t2["A4"].items()), "passa" if not a4f else "FALHA"]]
    L += ["## 1. V2, período decisivo", "", tabela(["Teste", "Valores", "Resultado"], linhas), ""]
    linhas = [["A1", ", ".join(f"{k} ({f(v, 3)})" for k, v in t1["A1_fora"].items()) or "nenhum mês fora"],
              ["A2", "; ".join(f"{k}: {f(v, 3)}" for k, v in t1["A2_razao_anual"].items())],
              ["A3", "; ".join(f"{k}: {f(v['total'], 1)} / {f(v['limite'], 1)}" for k, v in t1["A3"].items())],
              ["A4", "; ".join(f"{k}: " + (f(v['P_menos_Q'], 0) if v['P_menos_Q'] is not None else "sem teste") for k, v in t1["A4"].items())]]
    L += ["## 2. V1 (telemetria com QC, sem ancoragem), só relatada", "", tabela(["Teste", "Valores"], linhas), ""]
    linhas = [["A1", ", ".join(f"{k} ({f(v, 3)})" for k, v in t2b["A1_fora"].items()) or "nenhum mês fora"],
              ["A2", "; ".join(f"{k}: {f(v, 3)}" for k, v in t2b["A2_razao_anual"].items())],
              ["A3", "; ".join(f"{k}: {f(v['total'], 1)} / {f(v['limite'], 1)}" for k, v in t2b["A3"].items())]]
    L += ["## 3. V2 em 2024 e 2025 (2025 até novembro), só relatada", "", tabela(["Teste", "Valores"], linhas), ""]

    cols = ["V2", "V1", "IDW convencional", "IMERG", "MSWEP", "CHIRPS", "ERA5-Land", "mediana_grades"]
    linhas = []
    for a, r in an.iterrows():
        q = qa.loc[a] if a in qa.index else None
        if q is None or a == 2025 or q["q_mm"] != q["q_mm"]:
            pmq = "n/d"
        else:
            pmq = f(r["V2"] - q["q_mm"], 0)
            pmq = pmq if q["cobertura"] >= 0.95 else f"({pmq})"
        linhas.append([str(a)] + [f(r[c], 0) for c in cols] + [f(r["V2"] / r["mediana_grades"], 3),
                      f(q["q_mm"], 0) if q is not None else "n/d", f(100 * q["cobertura"], 1) if q is not None else "n/d",
                      pmq])
    L += ["## 4. Totais anuais (mm; ano local; 2025 até novembro na chuva)", "",
          "A IDW convencional é o volume que ancora a V2 (dias de 7 h a 7 h atribuídos ao dia anterior). Vazão: "
          "média horária das leituras de 15 min com o QC do critério 5.4, Q anual = média das horas válidas × horas "
          "do ano. P menos Q com a V2; entre parênteses, anos com vazão abaixo de 95%, que o A4 não testa; em 2025, "
          "sem valor (chuva só até novembro).", "",
          tabela(["Ano", "V2", "V1", "IDW conv.", "IMERG", "MSWEP", "CHIRPS", "ERA5-Land", "Mediana", "V2/mediana",
                  "Q", "Vazão (%)", "P − Q"], linhas), ""]
    a3j = {**t2["A3"], **t2b["A3"]}
    linhas = [[str(a)] + [f(r[c], 1) for c in ["V2", "V1", "IMERG", "MSWEP", "CHIRPS", "ERA5-Land"]] +
              [f(a3j[str(a)]["limite"], 1), "passa" if a3j[str(a)]["passa"] else "FALHA"] for a, r in js.iterrows()]
    L += ["## 5. Junho a setembro (mm)", "",
          "Limite e resultado do A3 calculados sem arredondamento (o CSV guarda uma casa decimal).", "",
          tabela(["Ano", "V2", "V1", "IMERG", "MSWEP", "CHIRPS", "ERA5-Land", "Limite (1,3 × maior grade)", "A3 da V2"],
                 linhas), ""]
    linhas = []
    for t, r in me.iterrows():
        rz = r["V2"] / r["mediana_grades"] if r["mediana_grades"] else np.nan
        marca = "" if r["mediana_grades"] < 20 or t.year > 2023 else ("FORA" if not (0.5 <= rz <= 2.0) else "ok")
        linhas.append([f"{t:%Y-%m}"] + [f(r[c], 1) for c in ["V2", "V1", "IDW convencional", "IMERG", "MSWEP", "CHIRPS",
                                                             "ERA5-Land", "mediana_grades"]] + [f(rz, 2), marca])
    L += ["## 6. Totais mensais (mm; mês local)", "",
          "Coluna A1: \"ok\" ou \"FORA\" nos meses avaliados do período decisivo (mediana das grades de 20 mm ou mais).", "",
          tabela(["Mês", "V2", "V1", "IDW conv.", "IMERG", "MSWEP", "CHIRPS", "ERA5-Land", "Mediana", "V2/mediana", "A1"],
                 linhas), ""]

    # QC por posto
    marc = pd.read_csv(CHUVA / "marcacoes_qc_62776800.csv", dtype={"codigo": str})
    marc["codigo"] = marc.codigo.str.zfill(8)
    cont = marc.groupby(["codigo", "regra"]).size().unstack(fill_value=0)
    meta = pd.read_parquet(CHUVA / "postos" / "postos_meta_62776800.parquet").set_index("codigo")
    anq = pd.read_csv(CHUVA / "qc_postos_ano_62776800.csv", dtype={"codigo": str})
    anq["codigo"] = anq.codigo.str.zfill(8)
    rz = anq.pivot_table(index="codigo", columns="ano", values="razao_valida")
    cb = anq.pivot_table(index="codigo", columns="ano", values="cobertura")
    linhas = []
    for c in r4["entradas"]["telemetricos"]:
        reg = [c, str(meta.at[c, "nome"]), str(meta.at[c, "Operadora_Sigla"]), f(meta.at[c, "dist_km"], 1)]
        reg += [str(int(cont.at[c, k])) if c in cont.index and k in cont.columns else "0" for k in ("R0", "R1", "R2", "R3")]
        reg += ["sim" if c in r4["qc"]["postos_fora_r4"] else "não"]
        reg += [(f(rz.at[c, a], 2) if c in rz.index and a in rz.columns and pd.notna(rz.at[c, a]) else
                 ("(" + f(100 * cb.at[c, a], 0) + "%)" if c in cb.index and a in cb.columns and pd.notna(cb.at[c, a]) else "n/d"))
                for a in range(2016, 2026)]
        linhas.append(reg)
    L += ["## 7. QC dos telemétricos (testes pareados contra a referência convencional)", "",
          "R0 e R3 em horas; R1 e R2 em meses inteiros do posto. Razão anual = total do posto / referência convencional "
          "nos anos válidos para a R4 (cobertura horária de 80% ou mais e 9 meses ou mais com referência); entre "
          "parênteses, a cobertura horária dos anos que não valem (total não anualizado).", "",
          tabela(["Posto", "Nome", "Operadora", "Dist. (km)", "R0", "R1", "R2", "R3", "R4"] + [str(a) for a in range(2016, 2026)],
                 linhas), ""]
    ct = r4["contagem_telemetricos"]
    linhas = [[str(a), str(v["brutos_20km"]), str(v["aprovados_20km"]), str(v["brutos_dentro"]), str(v["aprovados_dentro"]),
               f(v["dens_dentro_por_1000km2"], 2)] for a, v in ct["por_ano"].items()]
    L += ["## 8. Telemétricos ativos por ano (50% ou mais das horas do ano)", "",
          tabela(["Ano", "Brutos a até 20 km", "Aprovados a até 20 km", "Brutos dentro", "Aprovados dentro",
                  "Aprovados dentro por 1.000 km²"], linhas), "",
          f"Regra do critério 6.1: mediana de aprovados a até 20 km de 2017 a 2023 = {f(ct['jg_2017_2023_mediana_aprovados_20km'], 1)} "
          f"(Preto, 2021 a 2025: {f(ct['preto_2021_2025_mediana_aprovados_20km'], 1)}); densidade dentro = "
          f"{f(ct['jg_2017_2023_mediana_dens_dentro'], 2)} por 1.000 km² (Preto: {f(ct['preto_2021_2025_mediana_dens_dentro'], 2)}). "
          f"Regra acionada: {'sim' if ct['regra_rede_mais_esparsa_acionada'] else 'não'}.", ""]
    c1 = pd.DataFrame(r4["c1"]["teste"])
    linhas = [[r.codigo, str(meta.at[r.codigo, "nome"]), str(meta.at[r.codigo, "Operadora_Sigla"]), f(r.corr_7h_a_7h, 3),
               f(r.corr_dia_civil, 3), f(r.corr_7h_a_7h_sem_impossivel, 3), f(r.corr_dia_civil_sem_impossivel, 3),
               "sai" if r.sai else "fica"] for r in c1.itertuples()]
    L += ["## 9. Mudança C1: séries convencionais de mesmo código", "",
          "Correlação diária da série convencional com a telemetria do próprio posto. As duas últimas colunas tiram os "
          "valores diários acima de 1.825 mm (só relato; a decisão é pelas duas primeiras).", "",
          tabela(["Posto", "Nome", "Operadora", "7 h a 7 h", "Dia civil", "7 h a 7 h sem impossível",
                  "Dia civil sem impossível", "C1"], linhas), ""]
    linhas = [[x["hora_local"], f(x["V2"], 1), f(x["V1"], 1), str(x["posto"]), f(100 * x["fracao"], 0) if x["fracao"] is not None else "n/d"]
              for x in r6["maiores_horas_v2"]]
    L += ["## 10. As 25 maiores horas da V2 na média da bacia (mm/h) e o posto dominante na V1", "",
          tabela(["Hora local", "V2", "V1", "Posto", "Fração na V1 (%)"], linhas), ""]
    qp = pd.DataFrame(r7["q_sobre_p_anual"]).T
    linhas = [[str(a)] + [f(r[c], 3) for c in ("V2", "V1", "IMERG", "CHIRPS", "ERA5-Land", "MSWEP", "mediana_grades")] +
              [f(100 * r["cobertura_q"], 1)] for a, r in qp.iterrows()]
    L += ["## 11. Diagnóstico da recusa (só informativo)", "",
          "Q/P anual com cada série de chuva (Q anual estendido pela média das horas válidas):", "",
          tabela(["Ano", "V2", "V1", "IMERG", "CHIRPS", "ERA5-Land", "MSWEP", "Mediana", "Vazão (%)"], linhas), "",
          "Coeficiente de variação de Q/P entre 2017 e 2023: " +
          "; ".join(f"{k} {f(v, 3)}" for k, v in r7["q_sobre_p_cv_entre_anos"].items()) + ".", "",
          "Postos convencionais dentro da bacia em 2020, contra o IMERG da ottobacia que os contém:", "",
          tabela(["Posto", "Nome", "Dias", "Posto (mm)", "IMERG (mm)", "Razão"],
                 [[x["codigo"], x["nome"], str(x["dias_2020"]), f(x["posto_2020_mm"], 0), f(x["imerg_ottobacia_2020_mm"], 0),
                   f(x["razao_posto_imerg"], 2)] for x in r7["postos_dentro_2020_vs_imerg"]]), ""]
    (CHUVA / "ACEITACAO_V2_JG.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("ok", len(L), "linhas")


if __name__ == "__main__":
    main()
