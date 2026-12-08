# GR4H por fold (CV por ano civil), Paper 1 nova versao

Gerado por `make_gr4h_input_cv.py`, `run_gr4h_airgr_cv.R` e `finaliza_gr4h_cv.py` (R 4.6.1, airGR 1.7.8). Documento de trabalho.

Método da S6: GR4H (airGR), calibração de Michel, critério NSE, 1 ano (8.760 h) de aquecimento, P e ETP médias ponderadas pela área das unidades. NSE e KGE no teste, em m³/s, nas horas com vazão fora da pulse_mask. Calibração só com as horas de treino do fold (vazão em NA no ano de validação, no de teste, no aquecimento e nos pulsos); a corrida é contínua e o teste é aquecido pela corrida anterior, como na S6.

| Bacia | Teste | NSE | KGE | X1 | X2 | X3 | X4 | NSE calib. | Tempo (s) | Horas pontuadas |
|---|---|---|---|---|---|---|---|---|---|---|
| preto | 2021 | 0.785 | 0.756 | 2807.4 | 0.462 | 124.0 | 23.8 | 0.877 | 5.5 | 8068 de 8068 |
| preto | 2022 | 0.901 | 0.915 | 2540.2 | 0.473 | 117.9 | 25.5 | 0.849 | 6.5 | 8432 de 8432 |
| preto | 2023 | 0.873 | 0.891 | 2724.4 | 0.621 | 146.9 | 24.3 | 0.877 | 7.4 | 6694 de 6694 |
| preto | 2024 | 0.860 | 0.924 | 2697.3 | 0.594 | 134.3 | 23.5 | 0.872 | 8.1 | 8752 de 8752 |
| preto | 2025 | 0.886 | 0.936 | 2946.1 | 0.529 | 133.2 | 23.4 | 0.893 | 7.1 | 8388 de 8388 |
| jg | 2017 | 0.536 | 0.699 | 8955.3 | 0.347 | 149.9 | 88.3 | 0.834 | 14.3 | 7924 de 7927 |
| jg | 2018 | 0.811 | 0.840 | 7942.6 | 0.499 | 157.6 | 86.9 | 0.809 | 12.6 | 8348 de 8373 |
| jg | 2019 | 0.730 | 0.864 | 10097.1 | 0.510 | 162.4 | 76.6 | 0.797 | 12.4 | 8323 de 8436 |
| jg | 2020 | 0.830 | 0.795 | 9266.2 | 0.591 | 186.3 | 74.2 | 0.795 | 14.9 | 8004 de 8078 |
| jg | 2021 | 0.313 | 0.474 | 7203.4 | 0.536 | 181.6 | 83.8 | 0.792 | 15.4 | 8627 de 8673 |
| jg | 2022 | 0.880 | 0.890 | 7332.0 | 0.594 | 184.9 | 79.9 | 0.783 | 11.8 | 8680 de 8739 |
| jg | 2023 | 0.792 | 0.853 | 8955.3 | 0.432 | 160.8 | 84.3 | 0.831 | 14.8 | 8665 de 8730 |

Médias por bacia: jg NSE 0.699, KGE 0.774; preto NSE 0.861, KGE 0.885

## Como refazer
(de `D:/Artigo_JOH/artigo_simulacao/nova_versao/grade_cv_p1/gr4h`, em série)

1. `D:/TTD_SCS_LSTM/.venv/Scripts/python.exe -B make_gr4h_input_cv.py` (grava `entrada/{bacia}/fold_{ano}.csv`).
2. Por fold: `<RSCRIPT> run_gr4h_airgr_cv.R entrada/{bacia}/fold_{ano}.csv saida/{bacia}/fold_{ano}`.
3. `D:/TTD_SCS_LSTM/.venv/Scripts/python.exe -B finaliza_gr4h_cv.py` (predictions.npz, params.json, metricas_gr4h_cv.csv).

## Observações
- Preto: corrida de 2020-01-01 a 2025-12-31 09:00 UTC (últimas 14 h de 2025 sem chuva). JG: 2016-01-01 a 2023-12-31 23:00 UTC.
- Área total pela soma das unidades (Preto 3117,13 km²; JG 2431,65 km²); a S6 usava 3117 literal no Preto (diferença desprezível).
- Horas de teste com vazão conferidas contra folds.json em todos os 12 folds (batem).
- Pulsos: Preto sem pulso no teste; JG tem de 3 a 125 h de pulso por ano de teste, excluídas das métricas e da calibração.
- JG 2017 e 2021 têm NSE baixo (0,54 e 0,31) com calibração boa (0,83 e 0,79).
