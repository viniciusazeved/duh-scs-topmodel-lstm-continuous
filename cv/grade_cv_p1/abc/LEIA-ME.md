# ABC (modo B) nos folds da CV anual do P1

Feito em 02/12/2026 (noite), por subagente Claude. Documento de trabalho.

Adaptação de `entrega_ABC/scripts/lumped_lstm.py` (SHA-256 `696901b6...`, congelado, não editado) para os folds. `backbones.py` é cópia sem edição (SHA-256 `b24437e0...`, `cmp` igual ao original).

## Arquivos

- `treinar_abc.py`: uma rede, uma semente, um fold. Mesma linha de comando do `treinar_cv.py`: `--model {lstm,gru,transformer,dlinear,mlp}` (também aceita tcn e mamba), `--seed`, `--data-path`, `--output-dir`, `--lookback` (240), `--epochs` (150), `--patience` (25); extras: `--horizon` (1) e `--batch-size` (1024).
- `gerar_lista_abc.py`: gera `listas/abc_preto.json` (75 rodadas), `listas/abc_jg.json` (105) e `listas/teste_abc.json` (10, 2 épocas, saída em `runs_teste/abc/`). Rodadas com `"tipo": "abc"`, `config` = `ABC_<rede>`, `saida` = `runs/<bacia>/fold_<ano>/ABC_<rede>/seed<s>`, `vram_mb` por rede (pico medido + 700 MB). Ordem: semente, fold, rede.
- Saídas por rodada, com os nomes da grade: `results.json`, `predictions.npz` (pred e target (n,1) em m3/s, target_idx, target_ts, pulse_mask), `config.json`, `best_model.pt`.

## Como rodar

De dentro de `grade_cv_p1`: `D:\TTD_SCS_LSTM\.venv\Scripts\python.exe -B abc\treinar_abc.py --model lstm --seed 42 --data-path <fold.h5> --output-dir <saida>`. Pelo executor (com o tipo "abc" que o Vinicius vai pôr): `executor.py --lista listas/abc_preto.json`. Teste: `listas/teste_abc.json`.

## O que o modelo é (igual ao ABC)

Modo B: 3 canais por hora, `log1p(chuva média areal)`, `hora UTC/23`, `(mês-1)/11`. A chuva média é ponderada por `ottobacia/area_km2` (o ABC faz isso, l. 48; o LSTM_Lumped da grade também usa a média ponderada, `lstm_lumped_wmean`; corrigido em 02/12, 21:00, depois de conferência no código feita pelo agente de Dados e Métodos). Chuva negativa vira 0 (l. 45). Lookback 240 h, horizonte 1 h, a previsão em m3/s sai de `expm1(clamp(relu,15))`.

Protocolo próprio do ABC, mantido e declarado no `results.json` (campo `protocolo`): lote 1024, `torch.use_deterministic_algorithms(True)` com `CUBLAS_WORKSPACE_CONFIG=:4096:8`, AdamW lr 1e-3 e wd 1e-5, ReduceLROnPlateau (max, 0,5, paciência 7, mínimo 1e-6), recorte de gradiente 1,0, perda `mse(log1p) + 0,01 mse(expm1)`, parada pela val NSE de 1 h (melhora acima de 1e-5, paciência 25, 150 épocas). Difere da grade em: lote 512 na grade e sem `use_deterministic_algorithms` na grade (só cuDNN determinístico). A chuva média é ponderada pela área nos dois (l. 19).

## O que mudou em relação ao lumped_lstm.py (marcado [CV] no código)

1. l. 36 a 52 (`carrega`): caminho do h5 do fold por `--data-path` (l. 41); só os 3 splits do h5; lê `pulse_mask` (zeros se faltar) e `timestamps`; calendário vetorizado (l. 49 e 50; igual bit a bit ao original, conferido em 10 anos de horas).
2. l. 55 a 63 (`janelas`): mesmas regras (alvo com vazão, chuva sem NaN) mais a máscara: com `excluir_mascara` (treino e validação), sai a janela cujo alvo cai na máscara; a contagem das excluídas entra no results.json, como na `AblationDataset`.
3. `H = 1` por `--horizon` (l. 168); `--lookback` (l. 167).
4. l. 90 e 158 a 201 (`roda_seed`, `main`): reescritos num só `main()` para uma rede e uma semente, sem laços de modos, produtos e sementes; a lógica do treino e da validação é a mesma (linhas copiadas). `--epochs` e `--patience` viram argumentos com os padrões do ABC (150 e 25).
5. Saídas e instrumentação (`gpuq_progress`, `track`/`epoch`/`done`), contagem de lotes (o ABC já pulava passo com perda não finita; agora é contado), `best_model.pt`, guarda de treino degenerado (retorna erro se nenhuma época teve val NSE finito).
6. Teste: previsão para todas as horas; `test_metrics` (nse, kge, rmse, pbias, r, pela mesma função do treinar_cv.py) nas horas fora da máscara; `test_metrics_todas` em todas.

Hiperparâmetro, arquitetura e perda: nada mudou.

## Conferência no teste (2 épocas, semente 42)

Ver o relatório da sessão: janelas do Preto (fold 2021) e da JG (fold 2017) iguais às do `treinar_cv.py`; `target_idx`, `target_ts` e `target` iguais aos de `runs_teste/t1` no Preto.
