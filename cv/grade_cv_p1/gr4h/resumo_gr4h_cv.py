import os
import pandas as pd
d=pd.read_csv("metricas_gr4h_cv.csv")
L=["# GR4H por fold (CV por ano civil), Paper 1 nova versao","",
"Gerado por `make_gr4h_input_cv.py`, `run_gr4h_airgr_cv.R` e `finaliza_gr4h_cv.py` (R 4.6.1, airGR 1.7.8). Documento de trabalho.","",
"Método da S6: GR4H (airGR), calibração de Michel, critério NSE, 1 ano (8.760 h) de aquecimento, P e ETP médias ponderadas pela área das unidades. NSE e KGE no teste, em m³/s, nas horas com vazão fora da pulse_mask. Calibração só com as horas de treino do fold (vazão em NA no ano de validação, no de teste, no aquecimento e nos pulsos); a corrida é contínua e o teste é aquecido pela corrida anterior, como na S6.","",
"| Bacia | Teste | NSE | KGE | X1 | X2 | X3 | X4 | NSE calib. | Tempo (s) | Horas pontuadas |","|---|---|---|---|---|---|---|---|---|---|---|"]
for _,r in d.iterrows():
    L.append(f"| {r.bacia} | {int(r.ano)} | {r.nse:.3f} | {r.kge:.3f} | {r.X1:.1f} | {r.X2:.3f} | {r.X3:.1f} | {r.X4:.1f} | {r.NSE_calibracao:.3f} | {r.tempo_calibracao_s:.1f} | {int(r.n_horas_fora_mascara)} de {int(r.n_horas_teste)} |")
L+=["","Médias por bacia: "+"; ".join(f"{b} NSE {g.nse.mean():.3f}, KGE {g.kge.mean():.3f}" for b,g in d.groupby('bacia')),"",
"## Como refazer","(de `cv/grade_cv_p1/gr4h`, em série)","",
"1. `python -B make_gr4h_input_cv.py` (grava `entrada/{bacia}/fold_{ano}.csv`).",
"2. Por fold: `"+os.environ.get("RSCRIPT", "Rscript")+" run_gr4h_airgr_cv.R entrada/{bacia}/fold_{ano}.csv saida/{bacia}/fold_{ano}`.",
"3. `python -B finaliza_gr4h_cv.py` (predictions.npz, params.json, metricas_gr4h_cv.csv).","",
"## Observações","- Preto: corrida de 2020-01-01 a 2025-12-31 09:00 UTC (últimas 14 h de 2025 sem chuva). JG: 2016-01-01 a 2023-12-31 23:00 UTC.",
"- Área total pela soma das unidades (Preto 3117,13 km²; JG 2431,65 km²); a S6 usava 3117 literal no Preto (diferença desprezível).",
"- Horas de teste com vazão conferidas contra folds.json em todos os 12 folds (batem).",
"- Pulsos: Preto sem pulso no teste; JG tem de 3 a 125 h de pulso por ano de teste, excluídas das métricas e da calibração.",
"- JG 2017 e 2021 têm NSE baixo (0,54 e 0,31) com calibração boa (0,83 e 0,79)."]
open("RESUMO_GR4H.md","w",encoding="utf-8").write("\n".join(L)+"\n")
print(d.groupby('bacia')[['nse','kge']].mean())
