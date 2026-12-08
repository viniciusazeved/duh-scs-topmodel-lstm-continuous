# consolida_cv.py: os números da nova versão do P1

Escrito em 02/12/2026 (Claude Code, Opus 5.5). Segue o `ANALISE_PLANO.md` (P0; o SHA-256 é conferido a cada execução e gravado na saída), a leitura dos pontos que o P0 deixou implícitos em `ANALISE_PLANO_ESCLARECIMENTOS.md` (02/12, 20:35; SHA-256 gravado na saída, em `plano.esclarecimentos`) e as seções 2.8, 3.1 e 3.2 de `../plano_rapido_2026-12-02/final.md`. É a fonte única dos números do artigo: texto, tabelas e figuras saem do `numeros_artigo.json`.

## Como rodar

De dentro de `grade_cv_p1`, com o python do ambiente da estatística (numpy, scipy e h5py; sem torch):

```
..\ambiente\.venv\Scripts\python.exe -B consolida_cv.py
..\ambiente\.venv\Scripts\python.exe -B consolida_cv.py --runs runs_teste/t1 --listas listas/teste_t1.json --saida resultados/teste_t1 --provisorio
..\ambiente\.venv\Scripts\python.exe -B teste_t4.py
```

Argumentos: `--runs` (padrão `runs`), `--saida` (padrão `resultados`), `--provisorio`, `--listas` (a grade esperada; padrão `listas/preto.json` e `listas/jg.json`), `--base-extras` (pasta base dos extras; padrão `.`) e `--sem-extras`.

Sem `--provisorio`, recusa (código 3, nada gravado) se faltar rodada da lista, se houver rodada inválida, falha definitiva sem a semente de reposição, par recusado, NSE diferente do `results.json` acima de 1e-6 (T3) ou h5 que não confere com o `folds.json`. Corte da ordem do P0 (seção 11) entra tirando as rodadas da lista. A física pura nunca bloqueia: a falha dela só é relatada. Com `--provisorio`, grava tudo marcado (no JSON, nas legendas e numa coluna das CSV), com as pendências listadas.

## O que sai (em `--saida`)

- `numeros_artigo.json`: plano e SHA, ambiente, definições, constantes, referências dos h5, cobertura da grade, problemas (faltando, falhas, inválidas, pares recusados e sem reposição), sementes de reposição, lotes pulados, conferências (T3 e IUH contra o T2b), Holm e leituras da família, leitura do PeDist, Tab. 3, todos os contrastes (pareamento por bacia, ano e semente; efeitos por ano; blocos por bacia e síntese), médias por configuração e ano com o conjunto de sementes, parâmetros aprendidos (por rodada e resumo por bacia, s_tc acima de 2,8 na JG, tabela do T2b) e as rodadas com métricas e conferências.
- `numeros_artigo.sha256`: SHA-256 do JSON e de cada tabela. Mesma entrada, mesmos bytes (o T4 confere em dois processos).
- `tab3_{preto,jg}.csv/.tex`, `familia_principal.csv/.tex`, `painel_por_ano_nse_{preto,jg}.tex`, `painel_por_ano.csv` (média e conjunto por configuração e ano), `efeitos_por_ano.csv` (contraste, bacia, ano, métrica) e `rodadas.csv`.

## Definições e fontes

| Item | Definição | Fonte |
|---|---|---|
| Horas pontuadas | Horas do ano de teste com vazão finita, fora da `test/pulse_mask` do h5 do fold, alinhada pelo `target_ts`; vale para todo modelo, inclusive GR4H, ABC e I0 | P0 1 e 3; final.md 3.2 |
| Rodada válida | `.done` com NSE finito, `results.json`, `predictions.npz`, previsão finita, até 1% de lotes pulados por época; npz igual ao h5 (horas, alvo, máscara, índice, SHA do fold) | P0 10; executor.py |
| NSE, KGE (r, alfa, beta) | `compute_metrics` do `treinar_cv.py` (o do submetido): denominadores com 1e-10, desvio com ddof 0 | Métodos 3.6 |
| logNSE | NSE de ln(Q + 0,01 média observada do período) | Métodos 3.6; `table3.log_nse` |
| PBIAS, FHV | 100 (soma s menos soma o)/soma o; FHV nos 2% maiores de cada série ordenada | `table3.percent_bias`, `table3.fhv_flv` |
| FLV (eq. S1) | k = piso(0,30 N), A = soma de ln(x + 0,001), 100 (A_s menos A_o)/abs(A_o) | SI S11; `table3.fhv_flv` |
| FLV_Y (eq. S2) | B = soma de ln x menos ln min x na mesma cauda, sem regularização, menos 100 (B_s menos B_o)/B_o; nulo se a cauda tiver valor não positivo | SI S11; `flv_signatures.flv_yilmaz` |
| abs(PBIAS) jul a out | Médias diárias, dia UTC, dia com 18 h pontuadas ou mais, meses 7 a 10 pela data UTC, PBIAS com 1e-10 | Dia UTC do pedido; 18 h de `i0b_metricas.py` (MIN_H_DIA); P0 3 e 7 |
| Variante i0b (descritiva) | Dia local UTC-3, 18 h, horas da máscara incluídas, meses locais | `i0b_metricas.py`; `p1nv.metricas.diarias` |
| Efeito do ano | Média, nas sementes pareadas, de A menos B; par recusado com `gpu_name` ou horas diferentes; troca pela 45 (depois 46) nos dois braços quando um braço falhou de vez | P0 2 e 10 |
| Teste | Permutação exata de sinal, bilateral; síntese principal (média das médias das bacias, ano civil como unidade) e "doze" | P0 6; `p1nv.estatistica.permutacao` |
| IC90 e equivalência | Inversão da permutação; margens constantes 0,047 (NSE), 0,035 (logNSE), 8 (abs(PBIAS) jul a out); TOST por bacia; sensibilidade de 0,03 a 0,06 no NSE | P0 7; `intervalos`, `tost` |
| Holm e leitura | Holm no p da síntese do NSE dos contrastes C1 a C5; diferença, equivalência, "diferença e equivalência" quando valem as duas, ou inconclusivo; contraste com uma bacia só (C2 no corte 8) entra no Holm com o p dela e sai inconclusivo | P0 4, 8 e 11; esclarecimentos 2 e 3; `multiplicidade.holm` |
| Tab. 3 | Média dos anos de teste das médias das sementes; delta do NSE contra a LSTM (linha de referência, com o traço) com IC90 por inversão por bacia e anos favoráveis sobre anos; com a troca de semente de uma configuração, o delta das outras fica com menos sementes naquele ano, registrado na linha, sem bloquear | Esclarecimentos 1 e 5 |
| PeDist "perto" | Equivalência pela inversão (IC90) da bacia dentro de 0,047 | P0 5 |
| s_tc | Réplica em numpy do `compute_iuh` do vendor com o Tc base do fold, s_tc e sigma aprendidos; fração do IUH nos 240 primeiros bins e massa fora ponderada pela área | P0 9; T2b (`t2b_iuh.py`), conferido a 3,6e-7 |

Contrastes: família C1 a C5 (P0 4); com p sem ajuste, IC90 e anos favoráveis, sem Holm: D1 (PeOnly menos SCS_PeOnly), D2 (PeOnly menos Topmodel), D3 (Baseflow menos Topmodel, só no Preto, fixado em `BACIAS_DO_CONTRASTE`) e D4 (LSTM_PET menos LSTM), os contrastes da seção 4.4 do texto submetido (esclarecimento 4); PD1 e PD2 (PeDist); descritivos sem teste G1 a G3 (degraus), R1 e R2 (roteamento), E2 (PETdist menos LSTM) e J1 e J2 (720 h). Os antigos E1 (LSTM_PET menos LSTM) e B1 (Baseflow menos Topmodel) saíram dos descritivos sem teste porque viraram D4 e D3. I0 memória e volume ficam na tabela `EXTRAS`/`CONTRASTES_EXTRAS` do script, junto com GR4H e ABC (um modelo novo é uma linha nessa tabela).
