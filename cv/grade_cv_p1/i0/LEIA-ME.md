# I0 da nova versão do P1: estado inicial do TOPMODEL na inferência

Escrito em 02/12/2026 pelo Claude Code (Opus 5.5), adaptando o piloto I0 de 18/11/2026
(`artigo_simulacao/revisao_joh/rodada1_2026-11-17/piloto_I0/`) às dobras e aos checkpoints da grade da nova versão.
Só inferência: nada aqui treina, altera código da grade ou escreve fora de `i0/` (e de `runs_teste/i0/` nos testes).

Marcação: [V] conferido nesta execução, no código, no dado ou na saída; [T] transcrito do pedido ou do plano, sem
conferência própria.

## O que mede

Descritivo do plano de análise (ANALISE_PLANO.md, seção 9) [T]. Sobre o mesmo checkpoint salvo do
LSTM_DUH_Topmodel_PeOnly de cada bacia, fold e semente, as mesmas janelas de teste, na mesma ordem e nos mesmos lotes
do `evaluate()` do treinador, com três estados iniciais do déficit do TOPMODEL em cada janela:

| Braço | Configuração no consolida | Déficit inicial de cada janela |
|---|---|---|
| padrão | `I0_padrao` | 70 mm em todas as unidades (o buffer fixo do modelo, como no treino) |
| reposto no nível | `I0_nivel` | por unidade, a média do déficit da passada contínua nas horas dos anos de TREINO do fold |
| transportado | `I0_transportado` | por unidade, o déficit da passada contínua no fim da hora anterior ao início da janela |

Controle de sanidade: 70 mm passados explicitamente pelo argumento `S_bar_init`, que tem de sair idêntico, bit a bit,
ao padrão. Os cenários de 40, 100 e 150 mm do piloto saíram. "Transportado menos reposto no nível" é a memória;
"reposto no nível menos padrão" é o volume (leitura do plano, seção 9) [T]. As métricas são do consolida da grade; o
`rodar_i0.py` só confere o portão e grava as previsões.

## Arquivos

- `i0_nucleo.py`: núcleo (forward com déficit inicial escolhido, passada contínua, estado no início de cada hora,
  nível por unidade, fração saturada). Diff contra o do piloto em `diff_i0_nucleo_vs_piloto.diff`; diff do forward
  contra o ramo original do `models.py` em `diff_forward_d0_vs_original.diff` (uma linha muda:
  `out = self.topmodel(precip, pet, S_bar_init=s_bar_init)`) [V].
- `rodar_i0.py`: um checkpoint por chamada; produto `i0.json`.
- `gerar_lista_i0.py`: rodadas "cmd" do executor, uma por checkpoint do PeOnly (15 no Preto, 21 na JG).
- `listas_i0/`: saídas do `gerar_lista_i0.py` (não são as listas da grade; `listas/` não é tocada daqui).

O código importa o treinador novo e o pacote do vendor da grade sem copiar nem alterar módulos: `sys.path` com
`grade_cv_p1/vendor` e `grade_cv_p1`; `treinar_cv.AblationDataset`, `evaluate`, `set_seed`, `compute_metrics`,
`DEVICE` e `models_ext.create_model_ext` [V]. O `rodar_i0.py` exige o SHA-256 do vendor igual ao do piloto
(`models.py` `20f9a42f9d34ce4b...`, `topmodel_diff.py` `e2e166cd4eecd4bf...`) e grava os SHA-256 do `treinar_cv.py`,
do `models_ext.py`, do núcleo e dele mesmo no `i0.json` [V].

## Como rodar

De dentro de `grade_cv_p1`, sempre com o Python do projeto e `-B`:

```
D:\TTD_SCS_LSTM\.venv\Scripts\python.exe -B i0\rodar_i0.py --bacia preto --ano 2021 --seed 42
```

Padrões: `--runs runs` (checkpoints em `runs/{bacia}/fold_{ano}/LSTM_DUH_Topmodel_PeOnly/seed{s}/`) e
`--saida i0/saida`. Exige CUDA. Opções: `--refazer` (apaga o `i0.json` e refaz; sem ela, produto existente sai com
código 0 sem fazer nada), `--ignorar-done` (não exige o `.done` do executor no checkpoint), `--prova-b-completa`
(acrescenta a prova B do piloto, que custa uma passada a mais na GPU), `--max-janelas N` (só teste de lógica, com
outra `--saida`; recusado na saída de produção).

Teste de lógica em CPU: no PowerShell, `$env:CUDA_VISIBLE_DEVICES = ""` APAGA a variável (a GPU continua visível);
usar `$env:CUDA_VISIBLE_DEVICES = "-1"` e poucas janelas (`--max-janelas 600 --saida runs_teste\i0\cpu_logica`) [V].

Pela gpuq (teste leve): `gpuq submit "D:\TTD_SCS_LSTM\.venv\Scripts\python.exe -B i0\rodar_i0.py --bacia preto
--ano 2021 --seed 42 --runs runs_teste\t1 --saida runs_teste\i0" --quick --mem 3g --gpu auto --name p1cv_i0teste`.

Códigos de saída: 0 ok (ou produto já existente); 1 exceção inesperada (traceback em `i0_falhou.json`); 2 portão
falhou (`portao_falhou.json`, nada dos braços roda); 3 prova ou controle falhou (`i0_falhou.json`); 4 código, ambiente
ou dado fora do esperado; 5 checkpoint incompleto (falta `config.json`, `results.json`, `predictions.npz`,
`best_model.pt` ou `.done`).

## O que o `rodar_i0.py` faz

1. Confere código (vendor, trecho original do forward), checkpoint (`config.json` e `results.json` do PeOnly, semente,
   janela 240, horizonte 1, lote 512, `data_path` igual ao fold da bacia) e dado (SHA-256 do h5 igual ao do
   `folds.json` e ao `fold_sha256` do `.done`). Carrega o teste com `AblationDataset(h5, "test", 240, 1,
   excluir_mascara=False)`, como o treinador, e o modelo com `create_model_ext` e `load_state_dict` estrito.
2. Portão: refaz o `evaluate()` do treinador no checkpoint e compara com o `predictions.npz` do treino: janelas,
   alvos, horários e máscara iguais; NSE nas horas pontuadas e em todas contra `test_metrics` e `test_metrics_todas` do
   `results.json`, |ΔNSE| < 0,0005; r > 0,9999. Se falhar, para.
3. Passada contínua do TOPMODEL com os parâmetros aprendidos do checkpoint, sobre a grade da forçante do fold, de
   70 mm no início da grade (Preto 2020-01-01, JG 2016-01-01, UTC) até a última hora com forçante completa. Nada é
   preenchido com zero: a passada para antes da primeira hora com chuva ou PET ausente. Confere que a forçante é a
   mesma nos três splits e que o `train/split_mask` é o calendário UTC dos `cv_anos_treino`. Registra o aquecimento
   (horas antes da primeira janela e do primeiro alvo).
4. Provas contra a camada original (`TopmodelDiff.forward`): A, o trecho de 240 h mais chuvoso do teste a partir de
   70 mm; B, janelas de 240 h a cada 24 h por todo o registro (toda hora coberta), cada uma a partir do estado da
   passada, em lotes de 512; C, em todas as janelas do teste, o S_bar e a Pe que saem do forward do braço
   transportado contra a passada. Tolerância 0,001 mm no S_bar e 0,0001 mm/h na Pe (o esperado é zero).
5. Nível por unidade: média em float64 do déficit no início de cada hora, nas horas dos anos de treino com forçante.
   Também grava, só como diagnóstico, o nível alternativo (média no início das janelas de treino do treinador).
6. Braços padrão, 70 mm explícito, nível e transportado, com o mesmo DataLoader do `evaluate()`. Controles: padrão
   igual ao `evaluate()` bit a bit; 70 mm explícito igual ao padrão bit a bit; s0 exatamente 70,0; previsões finitas.
7. Diagnósticos do estado (parâmetros, nível, transportado por mês do alvo, fração saturada, batentes) e gravação.

## Saídas

Em `i0/saida/{bacia}/fold_{ano}/seed{s}/` (no teste, `runs_teste/i0/...`):

- `predictions_padrao.npz`, `predictions_nivel.npz`, `predictions_transportado.npz`: o MESMO formato do
  `predictions.npz` do treinador, chaves `pred` (n, 1) float32, `target` (n, 1) float32, `target_idx` int64,
  `target_ts` int64 e `pulse_mask` bool [V]. O `i0.json` traz o mapa configuração para arquivo em `configuracoes`.
- `estado_i0.npz` (comprimido): por janela, o índice da hora de início e o estado transportado (média, média por área,
  mínimo, máximo, fração saturada); o nível e o nível alternativo por unidade; a área das unidades; a série da média do
  déficit da passada.
- `i0.json`, o produto: gravado por último e de forma atômica, só com tudo aprovado. Seções `gpu_name` (mesma chave do
  `results.json`), `ambiente`, `codigo`, `checkpoint`, `dados`, `portao`, `registro`, `aquecimento`, `provas`,
  `controles`, `parametros`, `nivel` (vetor por unidade em `por_unidade_mm`), `transportado`, `arquivos` (SHA-256),
  `configuracoes`, `tempos_s`, `vram_pico_mb`.
- Falha: `portao_falhou.json` ou `i0_falhou.json`, sem `i0.json`. Pelo executor, também `treino.log` (saída do
  processo), `.done` e `.falha_k`, que são do executor.

## Desvios em relação ao piloto

1. Saem os cenários de 40, 100 e 150 mm; entra o braço reposto no nível (por unidade e por fold).
2. Checkpoints e dados da grade nova: treinador `treinar_cv.py` com `models_ext.py` (sem `n_age`, que o
   `create_model_ext` não recebe); teste com `excluir_mascara=False`; folds `dataset_v2c` (Preto) e `dataset_v2c3`
   (JG).
3. Portão mais estrito: além do NSE e do r, exige janelas, alvos, horários e máscara iguais ao `predictions.npz` e
   compara o NSE nas horas pontuadas e em todas com o `results.json`.
4. A passada roda sobre a grade inteira da forçante do fold, de 70 mm no início da grade, e para antes da primeira hora
   sem forçante (nas duas bacias, 14 h de 2025-12-31, das 10:00 às 23:00 UTC), sem preencher com zero. No piloto, a
   série do fold inteiro.
5. Prova B: a do piloto (a camada num trecho só sobre o registro inteiro) custava quase uma passada na GPU (48 s no
   Preto) e passou a ser opcional (`--prova-b-completa`); a padrão agora cobre o registro inteiro em janelas de 240 h
   iniciadas no estado da passada, que é exatamente o uso do braço transportado (1,3 s). As duas deram zero nos testes.
   A prova C cobre todas as janelas do teste, não uma amostra.
6. As métricas saíram do núcleo (`nse`, `lognse`, `pbias`): são do consolida. O log mostra só um NSE de conferência.
7. Um checkpoint por chamada, com produto `i0.json` atômico e códigos de saída, para o executor.
8. Exige o `.done` do executor no checkpoint e confere o `fold_sha256` dele.

## Testes de 02/12/2026 (checkpoints do T1, 2 épocas: os números de desempenho não significam nada)

Teste de lógica em CPU, Preto fold 2021 semente 42, 600 janelas (`runs_teste/i0/cpu_logica/`) [V]: portão parcial
passou (NSE de -0,433345 contra -0,433725, diferença -3,8e-4; r 0,99999987; 1 de 600 previsões igual bit a bit,
diferença máxima 0,128 m³/s, esperada entre CPU e GPU); provas A, B, B completa e C com diferença zero e bit a bit;
controles bit a bit; 94,8 s.

GPU, Preto fold 2021 semente 42 (treinado na RTX 3000; o I0 caiu na RTX 2000 pela `--gpu auto`, dividindo a placa
com um treino de outro projeto) [V]:

- Job 852 (prova B do piloto): portão com as 8.068 janelas iguais bit a bit, NSE 0,438428 contra 0,438428; provas e
  controles com diferença zero; 147,8 s; VRAM de pico 1.969 MB.
- Job 859 (código final, com `--refazer --prova-b-completa`): o mesmo portão bit a bit; prova B em 2.183 janelas e B
  completa com diferença zero; 140,9 s; os quatro `.npz` com SHA-256 iguais aos do job 852 (execução determinística).
- Registro: grade de 52.608 h, passada de 52.594 h (até 2025-12-31 09:00 UTC); aquecimento de 8.544 h antes da
  primeira janela (2020-12-22 00:00) e de 8.784 h antes do primeiro alvo (2021-01-01 00:00).
- Nível (anos de treino 2023 a 2025, 26.290 h, 14 h sem forçante excluídas): 43,3 mm na média das unidades (44,0 por
  área), de 3,8 a 77,8 mm; fração saturada 0,158 contra 0,108 em 70 mm. Nível alternativo (23.834 inícios de janela de
  treino, igual ao `n_train_janelas` do `results.json`): 46,7 mm, até 4,2 mm de diferença por unidade.
- Transportado no início das janelas de teste (média entre unidades): mediana 34,1 mm, p10 -17,9, p90 96,6; o batente
  de -50 mm aparece em 0,06% das horas por unidade e em alguma unidade em 3,0% das horas.

GPU, JG fold 2017 semente 42, job 860 (treinado na RTX 3000, I0 na RTX 2000 dividida, com `--prova-b-completa`) [V]:

- Portão: janelas, alvos, horários e máscara iguais (3 das 7.927 janelas na máscara de pulsos); NSE nas horas
  pontuadas 0,328043 e em todas 0,328235, iguais ao `results.json`; r = 1 - 3e-15; 7.883 de 7.927 previsões iguais
  bit a bit, as outras 44 com diferença de até 1,5e-5 m³/s (placa diferente da do treino; no Preto foram todas
  iguais). Provas A, B (3.644 janelas), B completa e C com diferença zero e bit a bit; controles bit a bit; 188,0 s;
  VRAM de pico 1.775 MB.
- Registro: grade de 87.672 h, passada de 87.658 h (2016-01-01 a 2025-12-31 09:00 UTC); aquecimento de 8.544 h antes
  da primeira janela (2016-12-22) e de 8.784 h antes do primeiro alvo (2017-01-01).
- Nível (anos de treino 2019 a 2023, 43.824 h, nenhuma excluída): 62,0 mm na média das unidades (61,6 por área), de
  54,5 a 74,4 mm; fração saturada 0,095 contra 0,080 em 70 mm. Nível alternativo (42.299 inícios de janela, igual ao
  `n_train_janelas`): 62,4 mm, até 0,8 mm por unidade.
- Transportado: mediana 43,3 mm, p10 4,4, p90 118,0; batente de -50 mm em 0,007% das horas por unidade.

Nas duas bacias, os três `predictions_*.npz` têm as mesmas chaves, tipos e formas do `predictions.npz` do treino, e
`target`, `target_idx`, `target_ts` e `pulse_mask` idênticos a ele [V]. Logs da gpuq e o `i0.json` do job 852 em
`runs_teste/i0/_historico/`.

## Tempo por checkpoint na GPU

Medido na RTX 2000 dividida com um treino de outro projeto, em segundos [V]:

| Etapa | Preto 2021 | JG 2017 |
|---|---|---|
| horas da passada | 52.594 | 87.658 |
| carga, conferências e portão (`evaluate`) | cerca de 14 | cerca de 12 |
| passada contínua (passo a passo) | 55,1 | 81,9 |
| prova B em janelas | 1,3 | 2,2 |
| quatro execuções do teste (padrão, 70 explícito, nível, transportado) | 20,6 | 19,3 |
| prova A, diagnósticos e gravação | cerca de 2 | cerca de 2 |
| total sem a prova B completa (produção) | cerca de 93 | cerca de 117 |
| prova B completa (opcional) | 48,2 | 70,6 |

Na grade: 15 checkpoints do Preto e 21 da JG, cerca de 23 + 41 min de GPU, mais uns 5 s de partida do Python por
rodada. A passada é sequencial (uma hora por passo) e domina o tempo; na CPU ela levou 18 s no Preto, mas fica na GPU
para que provas e braços usem as mesmas operações bit a bit. Na RTX 3000 (35 W) o tempo não foi medido.

## Como entra no executor

O `executor.py` roda uma rodada "cmd" como `[python, "-B"] + args`, com cwd em `grade_cv_p1`, e a dá por feita
quando o processo sai com 0 e o `produto` existe; aí grava o `.done` em `saida` [V]. Cada rodada do I0 traz `id`
(`i0/{bacia}/fold_{ano}/seed{s}`), `tipo` "cmd", `camada` "I0", `bacia`, `fold`, `config` "I0", `seed`,
`lookback` 240, `data_path`, `checkpoint`, `args`, `saida` (`i0/saida/{bacia}/fold_{ano}/seed{s}`), `produto`
(`.../i0.json`) e `vram_mb` (pico do teste mais a sobra de 900 MB do `gerar_listas.py`).

Caminho recomendado: acrescentar ao FIM de `listas/{bacia}.json` o vetor `i0/listas_i0/i0_{bacia}_entradas.json` (ou
`entradas_i0(bacia)`, importável do `gerar_lista_i0.py`). Cada rodada leva `depende_de` com o id do treino do PeOnly do
mesmo fold e semente (`{bacia}/fold_{ano}/LSTM_DUH_Topmodel_PeOnly/seed{s}`), e o executor só a lança depois que esse
treino tiver `.done` válido. A dependência tem de estar na mesma lista: o executor procura o id entre as rodadas da
lista, e fora dela a rodada fica bloqueada. Simulado em memória com as listas atuais: as 15 do Preto e as 21 da JG
acham a dependência; no T1, a do Preto ficou lançável [V]. Assim o I0 roda no job da bacia, na mesma placa do treino.

Alternativa: a lista avulsa `i0/listas_i0/i0_{bacia}.json`, sem `depende_de`, num executor próprio depois da camada do
PeOnly, ou regerada com `--so-prontos` à medida que os treinos terminam. Sem uma dessas travas, uma rodada lançada antes
do treino sai com código 5 e o executor gasta as duas tentativas em segundos.

Se a regra de falhas do P0 trocar a semente de um fold (45, 46), gerar a rodada do I0 da semente nova
(`entrada(bacia, ano, 45)` ou `--seeds 45 --anos <ano>`).

## Dúvidas de método

1. Definição do nível: segui o pedido, a média em TODAS as horas dos anos de treino. A alternativa natural é a média
   no início das janelas de treino que o treinador usa (sem horas sem vazão, sem pulsos e sem chuva ausente no
   lookback). No T1 elas diferem em 3,4 mm na média e até 4,2 mm por unidade no Preto 2021, e em 0,4 e 0,8 mm na JG
   2017 (no Preto, 23.834 janelas para 26.290 h de treino; na JG, 42.299 para 43.824 h); a alternativa vai gravada no
   `i0.json` e no `estado_i0.npz`, mas não vira braço.
2. As 14 h sem forçante de 2025-12-31 ficam fora da passada e do nível. Atingem os folds do Preto com 2025 no treino
   (2021, 2022 e 2023): 14 de 26.304 h. No teste, a última vazão do Preto é 2025-12-31 03:00, antes do corte. Na JG,
   2025 não é ano da validação cruzada e o corte não atinge nada.
3. Placa: com a placa do I0 diferente da do treino, o portão passou com folga, mas não foi sempre bit a bit (Preto
   8.068 de 8.068; JG 7.883 de 7.927, até 1,5e-5 m³/s). Por isso o I0 de produção deve rodar no job da bacia (mesma
   placa do treino), o que o caminho com `depende_de` já garante; os três braços de um checkpoint saem sempre da mesma
   execução. Para "reposto no nível menos padrão", usar o `I0_padrao`, que é a referência da mesma execução.
4. A passada começa em 70 mm no início da grade em todo fold, de modo que o primeiro fold de cada bacia tem um ano
   de aquecimento antes do primeiro alvo (8.784 h no Preto 2021) e os demais, mais.
