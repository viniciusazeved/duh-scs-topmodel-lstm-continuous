"""Etapa 3 do Preto, passo v08: monta o ../chuva/ACEITACAO_V2_PRETO.md (portões, aceitação, QC de 2020 e relatos) a
partir dos CSV e JSON gravados pelos passos v01 a v07. Só formata; nenhuma conta nova além de razões e somas de tabela.
Base: origem/jg_v08_relatorio.py.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B v08_relatorio.py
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


def js(nome: str) -> dict:
    return json.loads((CHUVA / nome).read_text(encoding="utf-8"))


def main() -> None:
    r1, r2, r3 = js("relatorio_v01_telemetria_2020.json"), js("relatorio_v02_convencionais_2020.json"), js("relatorio_v03_portao_245.json")
    r4, r6, r7 = js("relatorio_v04_v1_v2.json"), js("relatorio_v06_aceitacao.json"), js("relatorio_v07_conferencias.json")
    an = pd.read_csv(CHUVA / "aceitacao_anual_58585000.csv", index_col=0)
    me = pd.read_csv(CHUVA / "aceitacao_mensal_58585000.csv", index_col=0, parse_dates=True)
    jt = pd.read_csv(CHUVA / "aceitacao_jun_set_58585000.csv", index_col=0)
    qa = pd.read_csv(CHUVA / "vazao_anual_58585000.csv", index_col=0)
    fr = pd.read_csv(CHUVA / "fracao_volume_por_ano_58585000.csv")
    cv = pd.read_csv(CHUVA / "convencionais_por_ano_58585000.csv")
    t2 = r6["testes"]["V2"]["decisivo_2021_2025"]
    t20 = r6["testes"]["V2"]["lead_in_2020"]
    t1 = r6["testes"]["V1"]["decisivo_2021_2025"]
    p1 = r6["p1_aceitacao_md"]
    L = ["# Aceitação da chuva V2 do Preto (58585000), 182 unidades, 2020 a 2025", "",
         f"Gerado por `../codigo/v08_relatorio.py` em {agora_local()}, a partir dos relatórios v01 a v07. Critérios em "
         "`CRITERIOS_ETAPA3.md` (gravados às 03:50 de 22/11/2026, antes de baixar dado e de construir série). Números com "
         "vírgula decimal; n/d é sem valor. Totais na média da bacia ponderada pela área das 182 unidades, em mês e ano "
         "locais (UTC − 3 h).", "",
         f"**Veredito de 2021 a 2025 (critério 5.5): V2 {r6['veredito_2021_2025']['V2']}; V1 {r6['veredito_2021_2025']['V1']} "
         "(V1 só relatada, como no P1).**", ""]

    # ------------------------------------------------------------------ portões
    c41 = r3["comparacao"]
    c42 = r4["portao_4_2"]["comparacao"]
    bd = c42["V2"]["train"]["borda"]
    L += ["## 1. Portões nas 245 peças do P1", "",
          tabela(["Portão", "O que compara", "Resultado"], [
              ["4.1, reprodução", "V1 e V2 de 2021 a 2025 contra os h5 V1 e V2 do P1, marcações e R4 (entradas do P1)",
               f"{r3['portao_4_1']}: diferença máxima {f(max(c41[k][s]['max_abs_dif'] for k in ('V1', 'V2') for s in ('train', 'val', 'test')), 1)} mm/h; "
               f"marcações iguais ({', '.join(f'{k} {v}' for k, v in c41['marcacoes']['reconstruida'].items())}); "
               f"R4: {', '.join(c41['marcacoes']['fora_r4_reconstruida'])}"],
              ["4.2, emenda", "construção de 2020 a 2025 (duas janelas) contra o P1 nas 43.801 horas da grade do P1",
               f"{r4['portao_4_2']['resultado']}: V1 com diferença máxima {f(max(c42['V1'][s]['max_abs_dif'] for s in ('train', 'val', 'test')), 1)} "
               f"em todas as horas; V2 com {f(max(c42['V2'][s]['max_abs_dif'] for s in ('train', 'val', 'test')), 1)} fora das 10 horas de borda"]]), "",
          f"Dia convencional de borda (2021-01-01 00:00 a 09:00 UTC, critério 4.2): na média da bacia, o P1 tinha "
          f"{f(bd['soma_bacia_p1_mm'], 3)} mm nessas 10 horas e a construção nova tem {f(bd['soma_bacia_nova_mm'], 3)} mm "
          f"(diferença máxima numa peça de {f(bd['max_abs_dif'], 2)} mm/h). No P1, o dia era incompleto e 10/24 do volume "
          "convencional do dia caíram nessas 10 horas; com o dia inteiro, o volume vai para as horas de 31/12/2020 em que "
          "a telemetria mediu a chuva.", ""]

    # ------------------------------------------------------------------ aceitação
    a4 = t2["A4"]
    linhas = [["A1 (mês com mediana ≥ 20 mm: razão entre 0,5 e 2,0)",
               f"{t2['A1_meses_avaliados']} meses de 2021-01 a 2025-11; razões de {f(t2['A1_razao_min_max'][0], 3)} a "
               f"{f(t2['A1_razao_min_max'][1], 3)}; fora: " + (", ".join(f"{k} ({f(v, 3)})" for k, v in t2["A1_fora"].items()) or "nenhum"),
               "passa" if not t2["A1_fora"] else "FALHA",
               f"{p1['A1_meses_avaliados']} meses, nenhum fora"],
              ["A2 (total anual a ±20% da mediana das grades; 2025 até novembro)",
               "; ".join(f"{k}: {f(v, 3)}" for k, v in t2["A2_razao_anual"].items()), "passa" if not t2["A2_fora"] else "FALHA",
               "; ".join(f"{k}: {f(v, 2)}" for k, v in p1["A2_razao_anual"].items())],
              ["A3 (junho a setembro de 2024 até 1,3 vez o maior das grades)",
               f"{f(t2['A3']['2024']['total'], 1)} mm; limite {f(t2['A3']['2024']['limite'], 1)} mm "
               f"(maior grade {f(t2['A3']['2024']['maior_grade'], 1)})", "passa" if t2["A3"]["2024"]["passa"] else "FALHA",
               f"{p1['A3_jun_set_2024']['V2']} mm; limite {p1['A3_jun_set_2024']['limite']} mm"],
              ["A4 (P − Q entre 750 e 1.300 mm, anos com vazão ≥ 95%)",
               "; ".join(f"{k}: " + (f(v["P_menos_Q"], 0) if v["P_menos_Q"] is not None else f"sem teste (vazão {f(100 * v['cobertura_q'], 1)}%)")
                         for k, v in a4.items()),
               "passa" if all(v["passa"] in (True, None) for v in a4.values()) else "FALHA",
               "; ".join(f"{k}: {v if v is not None else 'sem teste'}" for k, v in p1["A4_P_menos_Q"].items())]]
    L += ["## 2. Aceitação da V2, 2021 a 2025 (critérios 5.1 a 5.5)", "",
          tabela(["Teste", "V2 nova (182 unidades)", "Resultado", "P1 (ACEITACAO.md da tese)"], linhas), "",
          "A4 com a vazão do h5 do P1, como o P1 fez (relato): " + "; ".join(
              f"{k}: {f(v['P_menos_Q'], 0) if v['P_menos_Q'] is not None else 'sem teste'}" for k, v in r6["a4_com_vazao_do_p1"].items()) + ".", ""]
    linhas = [["A1", ", ".join(f"{k} ({f(v, 3)})" for k, v in t1["A1_fora"].items()) or "nenhum mês fora"],
              ["A2", "; ".join(f"{k}: {f(v, 3)}" for k, v in t1["A2_razao_anual"].items())],
              ["A3", f"{f(t1['A3']['2024']['total'], 1)} / {f(t1['A3']['2024']['limite'], 1)}"],
              ["A4", "; ".join(f"{k}: " + (f(v['P_menos_Q'], 0) if v['P_menos_Q'] is not None else "sem teste") for k, v in t1["A4"].items())]]
    L += ["V1 (telemetria com QC, sem ancoragem), só relatada (critério 5.7):", "", tabela(["Teste", "V1"], linhas), ""]

    # ------------------------------------------------------------------ 2020
    a3_20 = t20["A3"]["2020"]
    L += ["## 3. 2020, lead-in, só relatado (critério 5.6)", "",
          tabela(["Teste", "V2 em 2020 (3 grades: CHIRPS, IMERG e ERA5-Land)", "Leitura"], [
              ["A1", f"{t20['A1_meses_avaliados']} meses com mediana ≥ 20 mm; razões de {f(t20['A1_razao_min_max'][0], 3)} a "
                     f"{f(t20['A1_razao_min_max'][1], 3)}; fora: " + (", ".join(f"{k} ({f(v, 3)})" for k, v in t20["A1_fora"].items()) or "nenhum"),
               "um mês fora" if t20["A1_fora"] else "nenhum fora"],
              ["A2", f"{f(t20['A2_razao_anual']['2020'], 3)}", "dentro de ±20%" if not t20["A2_fora"] else "fora"],
              ["Junho a setembro", f"{f(a3_20['total'], 1)} mm; limite {f(a3_20['limite'], 1)} mm", "dentro" if a3_20["passa"] else "fora"],
              ["P − Q", f"sem teste: vazão do CSV em {f(100 * t20['A4']['2020']['cobertura_q'], 1)}% das horas de 2020", "não se aplica"]]), ""]
    if t20["A1_fora"]:
        for m in t20["A1_fora"]:
            r = me.loc[pd.Timestamp(m + "-01")]
            L += [f"Em {m}: V2 {f(r.V2, 1)} mm, IDW convencional {f(r['IDW convencional'], 1)}, IMERG {f(r.IMERG, 1)}, "
                  f"CHIRPS {f(r.CHIRPS, 1)} e ERA5-Land {f(r['ERA5-Land'], 1)} (mediana {f(r.mediana_grades, 1)}). A V2 segue "
                  "o volume dos convencionais e fica perto do IMERG; a mediana sobe pelo CHIRPS e pelo ERA5-Land. A V2 de "
                  "2020 entra de todo modo, como lead-in (critério 5.6).", ""]

    # ------------------------------------------------------------------ tabelas
    cols = ["V2", "V1", "IDW convencional", "IMERG", "MSWEP", "CHIRPS", "ERA5-Land", "mediana_grades"]
    linhas = []
    for a, r in an.iterrows():
        q = qa.loc[a]
        pmq = "n/d" if pd.isna(r["P_menos_Q_V2"]) else f(r["P_menos_Q_V2"], 0)   # V2 do ano local inteiro menos Q
        pmq = pmq if q.cobertura >= 0.95 else f"({pmq})"
        linhas.append([str(a)] + [f(r[c], 0) for c in cols] + [f(r["V2"] / r["mediana_grades"], 3), f(q.q_mm, 0),
                      f(100 * q.cobertura, 1), pmq])
    L += ["## 4. Totais anuais (mm; ano local; 2025 até novembro na chuva)", "",
          "IDW convencional: o volume que ancora a V2 (dia de 7 h a 7 h atribuído ao dia anterior). Q: média das horas "
          "válidas × horas do ano local. P − Q com a V2 do ano local inteiro; entre parênteses, anos com vazão abaixo de "
          "95%, que o A4 não testa.", "",
          tabela(["Ano", "V2", "V1", "IDW conv.", "IMERG", "MSWEP", "CHIRPS", "ERA5-Land", "Mediana", "V2/mediana", "Q",
                  "Vazão (%)", "P − Q"], linhas), ""]
    linhas = [[str(a)] + [f(r[c], 1) for c in ["V2", "V1", "IMERG", "MSWEP", "CHIRPS", "ERA5-Land"]] +
              [f(r6["a3_todos_os_anos_relato"][str(a)]["limite"], 1),
               "sim" if r6["a3_todos_os_anos_relato"][str(a)]["V2_passaria"] else "não"] for a, r in jt.iterrows()]
    L += ["## 5. Junho a setembro (mm)", "", "Só 2024 é teste (A3 do P1); os outros anos são relato.", "",
          tabela(["Ano", "V2", "V1", "IMERG", "MSWEP", "CHIRPS", "ERA5-Land", "1,3 × maior grade", "V2 abaixo"], linhas), ""]
    linhas = []
    for t, r in me.iterrows():
        rz = r["V2"] / r["mediana_grades"] if r["mediana_grades"] else np.nan
        dec = pd.Timestamp("2021-01-01") <= t <= pd.Timestamp("2025-11-01")
        marca = "" if r["mediana_grades"] < 20 or t > pd.Timestamp("2025-11-01") else (
            ("FORA" if not (0.5 <= rz <= 2.0) else "ok") + ("" if dec else " (relato)"))
        linhas.append([f"{t:%Y-%m}"] + [f(r[c], 1) for c in ["V2", "V1", "IDW convencional", "IMERG", "MSWEP", "CHIRPS",
                                                             "ERA5-Land", "mediana_grades"]] + [f(rz, 2), marca])
    L += ["## 6. Totais mensais (mm; mês local)", "",
          "Coluna A1: \"ok\" ou \"FORA\" nos meses com mediana das grades de 20 mm ou mais; em 2020, só relato.", "",
          tabela(["Mês", "V2", "V1", "IDW conv.", "IMERG", "MSWEP", "CHIRPS", "ERA5-Land", "Mediana", "V2/mediana", "A1"],
                 linhas), ""]

    # ------------------------------------------------------------------ postos, QC de 2020, padrões
    d1 = r1["download"]
    L += ["## 7. Postos e QC de 2020", "",
          f"- Universo: {r1['universo']['registros']} registros do P1; distância refeita ao polígono das 182 unidades igual "
          f"à do P1 (diferença máxima {f(r1['universo']['max_abs_dif_dist_km'], 1)} km), {r1['universo']['dentro_182']} dentro.",
          f"- Triagem de julho de 2020: {len(r1['triagem_2020']['com_chuva'])} registros com chuva telemétrica, todos entre os "
          f"27 do P1. Rede telemétrica de 2020: {len(d1['rede_2020'])} postos; sem dado em 2020: "
          f"{', '.join(d1['dos_27_sem_dado_em_2020'])} (começam depois).",
          f"- Conferências do download (iguais / em comum): semana de 2021 contra a série do P1 "
          f"{r1['conferencia_semana_2021_vs_p1']['total']['iguais']} / {r1['conferencia_semana_2021_vs_p1']['total']['em_comum']} horas; "
          f"2020 contra o cache do PUB {r1['conferencia_2020_vs_pub']['total']['iguais']} / {r1['conferencia_2020_vs_pub']['total']['em_comum']} horas; "
          f"julho de 2020, triagem contra download {r1['conferencia_julho_2020_triagem_vs_download']['total']['iguais']} / "
          f"{r1['conferencia_julho_2020_triagem_vs_download']['total']['em_comum']} medições.",
          f"- Convencionais de 2020: {r2['rest']['postos_com_dado']} postos no HidroSerieChuva de 2019-12 a 2020-12, "
          f"{r2['copia_vs_rest']['iguais_exatos']} de {r2['copia_vs_rest']['dias_posto_ambos']} dias-posto iguais aos da cópia da "
          f"tese; nada só no REST, então o complemento ficou vazio.",
          f"- Janela 2020: convenção de data {r4['janela_2020']['convencao_data']['desloc_dias']} (correlação mediana "
          f"{f(r4['janela_2020']['convencao_data']['corr_mediana']['0'], 3)} contra {f(r4['janela_2020']['convencao_data']['corr_mediana']['-1'], 3)}, "
          f"{r4['janela_2020']['convencao_data']['n_pares']} pares); C1 não tirou série (5 pares, de "
          f"{f(min(x['corr_7h_a_7h'] for x in r4['janela_2020']['c1']), 3)} a {f(max(x['corr_7h_a_7h'] for x in r4['janela_2020']['c1']), 3)} "
          f"na janela de 7 h a 7 h contra {f(min(x['corr_dia_civil'] for x in r4['janela_2020']['c1']), 3)} a "
          f"{f(max(x['corr_dia_civil'] for x in r4['janela_2020']['c1']), 3)} no dia civil).",
          "- Marcações que valem em 2020: " + ", ".join(f"{k} {v}" for k, v in r4["marcacoes_2020_que_valem"].items()) + ".", ""]
    linhas = [[c, *(str(v.get(k, 0)) for k in ("R0", "R1", "R2", "R3", "R4"))] for c, v in r4["marcacoes_2020_por_posto"].items()]
    L += [tabela(["Posto", "R0 (h)", "R1 (meses)", "R2 (meses)", "R3 (h)", "R4"], linhas), ""]
    det = r4["janela_2020"]["r4_detalhe"]
    linhas = [[c, (f(list(v["razoes_validas"].values())[0], 3) if v["razoes_validas"] else "sem ano válido"),
               "sai" if v["sai"] else "fica", v["motivo"]] for c, v in det.items()]
    L += ["R4 em 2020 (critério 3.5): razão anual de 2020 contra a referência convencional e decisão:", "",
          tabela(["Posto", "Razão de 2020", "R4", "Regra"], linhas), ""]
    fa = fr[fr.peso == "area"].copy()
    fs = fr[fr.peso == "sem_peso"].set_index("ano")
    linhas = [[("2019 (dia de borda)" if r.ano == 2019 else str(r.ano)), f(100 * r.telemetrico, 1), f(100 * r.imerg, 1),
               f(100 * r.uniforme, 1), f(100 * (r.imerg_sem_posto + r.uniforme_sem_posto), 1),
               f(100 * fs.loc[r.ano, "telemetrico"], 1)] for r in fa.itertuples()]
    L += ["## 8. Fração do volume da V2 por padrão horário e por ano (%)", "",
          "Ano do dia local D − 1 (17 das 24 horas do dia convencional). Peso de área nas quatro primeiras colunas de "
          "número; a última é sem peso, como no P1 (que deu 81,4% telemétrico de 2021 a 2025 nas 245 peças).", "",
          tabela(["Ano", "Telemétrico", "IMERG", "Uniforme", "Sem posto", "Telemétrico sem peso"], linhas), "",
          f"Período inteiro, sem peso: telemétrico {f(100 * r4['v2']['frac_volume']['telemetrico'], 1)}%, IMERG "
          f"{f(100 * r4['v2']['frac_volume']['imerg'], 1)}%, uniforme {f(100 * r4['v2']['frac_volume']['uniforme'], 1)}%; fator f "
          f"(percentis 5, 50 e 95 pelo volume) {f(r4['v2']['fator_percentis_vol']['0.05'], 3)}, "
          f"{f(r4['v2']['fator_percentis_vol']['0.5'], 3)} e {f(r4['v2']['fator_percentis_vol']['0.95'], 3)}; "
          f"{r4['v2']['horas_otto_acima_100']} horas-unidade acima de 100 mm/h; máximo de {f(r4['v2']['max_mm_h'], 1)} mm/h.", ""]
    ta = r4["telemetricos_por_ano"]
    linhas = [[str(a), str(ta[str(a)]["brutos_20km"]), str(ta[str(a)]["aprovados_20km"]), str(ta[str(a)]["brutos_dentro"]),
               str(ta[str(a)]["aprovados_dentro"]), str(int(cv.set_index("ano").loc[a, "postos_com_dado"])),
               f(cv.set_index("ano").loc[a, "mediana"], 0), str(int(cv.set_index("ano").loc[a, "min"]))] for a in range(2020, 2026)]
    L += ["## 9. Postos por ano", "",
          "Telemétricos: posto-ano com 50% ou mais das horas do ano local com dado, bruto e depois da máscara R0 a R4. "
          "Convencionais: postos com dado no ano e, por dia, mediana e mínimo.", "",
          tabela(["Ano", "Telem. brutos a 20 km", "Aprovados a 20 km", "Brutos dentro", "Aprovados dentro",
                  "Convencionais no ano", "Por dia (mediana)", "Por dia (mínimo)"], linhas), ""]
    va = r4["v2_182_vs_p1"]
    linhas = [[str(a), f(v["V2_182"], 1), f(v["V2_P1"], 1), f(va["razao_anual_182_sobre_p1"][a], 5)]
              for a, v in va["anual_horas_da_grade_do_p1"].items() if a != "2020"]
    L += ["## 10. V2 das 182 unidades contra a V2 do P1 (245 peças), horas da grade do P1", "",
          tabela(["Ano", "V2 nova (mm)", "V2 do P1 (mm)", "Razão"], linhas), "",
          f"Razão mensal (meses com 20 mm ou mais na V2 do P1): de {f(va['razao_mensal_182_sobre_p1_min_max'][0], 4)} a "
          f"{f(va['razao_mensal_182_sobre_p1_min_max'][1], 4)}.", ""]
    L += ["## 11. Conferências do h5 (v07)", "",
          f"- Chaves iguais às do `chuva_v2_62776800.h5`: {'sim' if r7['formato']['mesmas_chaves'] else 'não'}; tipos iguais, "
          f"menos `cobacia` (S9 no Preto, S8 na JG, porque há códigos de 9 caracteres); atributos a mais no Preto: "
          f"{', '.join(r7['formato']['attrs_arquivo_so_no_preto'])}.",
          f"- Grade igual à do `forcantes_58585000.h5`: {'sim' if r7['grade_igual_forcantes'] else 'não'}; ordem das unidades "
          f"igual à do `estaticos_58585000.h5`: {'sim' if r7['cobacia_igual_estaticos'] else 'não'}.",
          f"- NaN na V2 só nas {r7['nan_v2']['horas_com_nan']} horas finais (2025-12-31 10:00 a 23:00 UTC, dia convencional "
          f"2026-01-01 sem dado), em todas as unidades; V1 sem NaN; nenhum valor negativo.",
          f"- Volume: em {r7['conservacao_volume']['dias_unidade']} dias-unidade inteiros, a soma diária da V2 é igual ao "
          f"volume convencional (diferença máxima de {r7['conservacao_volume']['max_abs_dif_mm']:.1e} mm, arredondamento do float32).", ""]
    (CHUVA / "ACEITACAO_V2_PRETO.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("ok", len(L), "linhas")


if __name__ == "__main__":
    main()
