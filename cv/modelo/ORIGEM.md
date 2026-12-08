# Código de origem copiado sem edição

Cópias feitas em 2026-11-22 06:08:51 -0300 por `scripts/c00_copiar_origem.py`, sem edição; os originais foram abertos só para leitura. A lista é a da seção 1.3 do `DESENHO_CODIGO.md`. Gerado pelo script: não editar à mão (o `p1nv` lê a tabela abaixo ao ser importado).

Uso: `importado` fica em `origem/importados/`, que o `p1nv` põe no `sys.path` depois de conferir o SHA-256 destas cópias, ao ser importado; `referencia` é referência ou oráculo dos testes, conferido pelo `tests/test_origem.py`.

| Cópia | Uso | Papel | Origem | Bytes | SHA-256 da origem | SHA-256 da cópia | Igual |
|---|---|---|---|---|---|---|---|
| `importados/ttd_scs_lstm/__init__.py` | importado | pacote do P1 (código da grade_sim): importado sem edição e oráculo da paridade | `D:\TTD_SCS_LSTM\ablacao_skill\src\ttd_scs_lstm\__init__.py` | 1188 | `02a037477dbaf3a7b431f37c41b04587fc6f831509a1b729e7e76ec5fd770772` | `02a037477dbaf3a7b431f37c41b04587fc6f831509a1b729e7e76ec5fd770772` | sim |
| `importados/ttd_scs_lstm/data/__init__.py` | importado | pacote do P1 (código da grade_sim): importado sem edição e oráculo da paridade | `D:\TTD_SCS_LSTM\ablacao_skill\src\ttd_scs_lstm\data\__init__.py` | 163 | `b0c84b4bf55587c8dc27907804a54b676dc4244773b05d2177ca2d7ac4eed028` | `b0c84b4bf55587c8dc27907804a54b676dc4244773b05d2177ca2d7ac4eed028` | sim |
| `importados/ttd_scs_lstm/data/dataset.py` | importado | pacote do P1 (código da grade_sim): importado sem edição e oráculo da paridade | `D:\TTD_SCS_LSTM\ablacao_skill\src\ttd_scs_lstm\data\dataset.py` | 6675 | `e3c3b5474dbe48be7ee379037006001684593c9da98db95a6b8ccdb46305c798` | `e3c3b5474dbe48be7ee379037006001684593c9da98db95a6b8ccdb46305c798` | sim |
| `importados/ttd_scs_lstm/data/temporal.py` | importado | pacote do P1 (código da grade_sim): importado sem edição e oráculo da paridade (features_temporais) | `D:\TTD_SCS_LSTM\ablacao_skill\src\ttd_scs_lstm\data\temporal.py` | 1080 | `5d0ca367041cb7fbb6eeae99e34ca38987709328d25b13e2e0f70bbbb123d5c2` | `5d0ca367041cb7fbb6eeae99e34ca38987709328d25b13e2e0f70bbbb123d5c2` | sim |
| `importados/ttd_scs_lstm/models/__init__.py` | importado | pacote do P1 (código da grade_sim): importado sem edição e oráculo da paridade | `D:\TTD_SCS_LSTM\ablacao_skill\src\ttd_scs_lstm\models\__init__.py` | 447 | `c92731eef5960d3cd8c4b79fb970f5045d2800aa9b48381366a993ce56cefe19` | `c92731eef5960d3cd8c4b79fb970f5045d2800aa9b48381366a993ce56cefe19` | sim |
| `importados/ttd_scs_lstm/models/models.py` | importado | pacote do P1 (código da grade_sim): importado sem edição e oráculo da paridade (DUHLayer, SCSLayer) | `D:\TTD_SCS_LSTM\ablacao_skill\src\ttd_scs_lstm\models\models.py` | 72958 | `20f9a42f9d34ce4b6ffed9f7fc9435df7fff2df6ee0c6d22da50ea544fef4a59` | `20f9a42f9d34ce4b6ffed9f7fc9435df7fff2df6ee0c6d22da50ea544fef4a59` | sim |
| `importados/ttd_scs_lstm/models/topmodel_diff.py` | importado | pacote do P1 (código da grade_sim): importado sem edição e oráculo da paridade (TopmodelDiff, modo legado) | `D:\TTD_SCS_LSTM\ablacao_skill\src\ttd_scs_lstm\models\topmodel_diff.py` | 11198 | `e2e166cd4eecd4bf316b608178df5d1761dac87facd8756862b0e0e38b227d6c` | `e2e166cd4eecd4bf316b608178df5d1761dac87facd8756862b0e0e38b227d6c` | sim |
| `importados/gpuq_progress.py` | importado | helper de progresso do gpuq, importado sem edição (8.7) | `D:\GPUs\gpuq_progress.py` | 4944 | `ba3cca5b5d15c4e19047ee5c93bf01b98b04d6f63e2eb709c414198eb6bb8a73` | `ba3cca5b5d15c4e19047ee5c93bf01b98b04d6f63e2eb709c414198eb6bb8a73` | sim |
| `referencia/tese/train_piloto_ssm.py` | referencia | treinador da CV da tese (o 21_train.py da JG): perda, otimizador, scheduler e parada | `D:\Tese\experimentos\mclstm_p3\piloto_ssm\train.py` | 24177 | `5bbaffbc55329ab0c085daddcecad79a9a2f4589c1b6fbcbb82c11ff8dd8fe47` | `5bbaffbc55329ab0c085daddcecad79a9a2f4589c1b6fbcbb82c11ff8dd8fe47` | sim |
| `referencia/p1/train_continuo_p1.py` | referencia | varredura contínua do P1 em chunks com estado passado e detach (estágio 1) | `D:\TTD_SCS_LSTM\ablacao_skill\scripts\train_continuo.py` | 10907 | `cc6c514763c10b218b97c4edd3e71a4867a110ec3553cbbadc81a203e8c5431f` | `cc6c514763c10b218b97c4edd3e71a4867a110ec3553cbbadc81a203e8c5431f` | sim |
| `referencia/p1/consolida_sim_p1.py` | referencia | FHV e FLV do P1 (L57 a L63) | `D:\TTD_SCS_LSTM\ablacao_skill\scripts\consolida_sim.py` | 6704 | `d72dec6ddbf6ae43a7acf09cb9c443c1e17ef1e2965635226a458771ac4dca8c` | `d72dec6ddbf6ae43a7acf09cb9c443c1e17ef1e2965635226a458771ac4dca8c` | sim |
| `referencia/tese/estatistica_cv.py` | referencia | logNSE, KGE e TOST da CV da tese | `D:\Tese\experimentos\cv_anual\scripts\estatistica_cv.py` | 22138 | `acaf3a5ab5711fe2c3fb90df11e15121d5d95131e8c942c55b83a664f2a44949` | `acaf3a5ab5711fe2c3fb90df11e15121d5d95131e8c942c55b83a664f2a44949` | sim |
| `referencia/tese/monta_folds.py` | referencia | regra dos folds por ano civil da CV da tese | `D:\Tese\experimentos\cv_anual\scripts\monta_folds.py` | 6217 | `e31cf29985ee1dc248908ad3de96929b85ffa5176fe14349585a9da9a18e5030` | `e31cf29985ee1dc248908ad3de96929b85ffa5176fe14349585a9da9a18e5030` | sim |
| `referencia/pilotos/i0_nucleo.py` | referencia | núcleo do I0 (forward_d0, passada_continua), igual nos pilotos I0 e I0b | `D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\piloto_I0b\codigo\i0_nucleo.py` | 9189 | `5b7be406fe3ac3fedb46115c70d192aac0fa9fbc8b1b3df70fdb889d6a56e45a` | `5b7be406fe3ac3fedb46115c70d192aac0fa9fbc8b1b3df70fdb889d6a56e45a` | sim |
| `referencia/pilotos/i0b_estado.py` | referencia | estado transportado, repostos, posição do dia e suavização circular do I0b | `D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\piloto_I0b\codigo\i0b_estado.py` | 4737 | `a7d5faa4211b35db20788bd2816ed0fafad3c9c37192161cd146f483ce2d6898` | `a7d5faa4211b35db20788bd2816ed0fafad3c9c37192161cd146f483ce2d6898` | sim |
| `referencia/pilotos/i0b_metricas.py` | referencia | médias diárias, Q2.2 e Q2.3 do I0b | `D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\piloto_I0b\codigo\i0b_metricas.py` | 9146 | `23d692bf22a2a10d415af83b6ae23d2c5e0e4d852c2e95923823301e827de3c8` | `23d692bf22a2a10d415af83b6ae23d2c5e0e4d852c2e95923823301e827de3c8` | sim |
| `referencia/pilotos/poder_i0b.py` | referencia | permutação exata, IC e TOST do I0b | `D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\piloto_I0b\codigo\poder_i0b.py` | 19811 | `c1d6974bacc63fa1bddcbe4c748b6ec7fe74ed6a19bd6d1befc0f16636c5633d` | `c1d6974bacc63fa1bddcbe4c748b6ec7fe74ed6a19bd6d1befc0f16636c5633d` | sim |
| `referencia/pilotos/rodar_i0b.py` | referencia | condutor do I0b (portão de reprodução bit a bit) | `D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\piloto_I0b\codigo\rodar_i0b.py` | 28233 | `d4d7c7b481142f066b3aee9b43cfc6fd1ba0840237f541d4a19ff4ae72781d45` | `d4d7c7b481142f066b3aee9b43cfc6fd1ba0840237f541d4a19ff4ae72781d45` | sim |
| `referencia/p5/m2_dpl.py` | referencia | passo_topmodel do P5 (L119 a L145): drenagem exata e correção do clamp devolvida | `D:\Tese\experimentos\dpl_p5\src\pubh\models\m2_dpl.py` | 41806 | `e9ee788ef6bf1e13304d6d09d9291d2dd5be1e0164a5d1a16971c7e04847fe90` | `e9ee788ef6bf1e13304d6d09d9291d2dd5be1e0164a5d1a16971c7e04847fe90` | sim |
| `referencia/p5/test_m2_dpl.py` | referencia | testes do passo do P5 | `D:\Tese\experimentos\dpl_p5\tests\test_m2_dpl.py` | 73894 | `b1f860f150d68fcb2fc1fab308866720aa19ee8ee56f303dc0496cd79c77a6a5` | `b1f860f150d68fcb2fc1fab308866720aa19ee8ee56f303dc0496cd79c77a6a5` | sim |
| `referencia/gr4h/run_gr4h_airgr.R` | referencia | GR4H do P1 no airGR (oráculo do GR4H em numpy) | `D:\TTD_SCS_LSTM\revisao2_paper1\run_gr4h_airgr.R` | 4347 | `e992b0e44cdf55a027a8f53879462f29a056810e0733b3d1cf5bc083fb082905` | `e992b0e44cdf55a027a8f53879462f29a056810e0733b3d1cf5bc083fb082905` | sim |
| `referencia/gr4h/serie_horaria_gr4h.csv` | referencia | série horária de entrada do GR4H do P1 | `D:\TTD_SCS_LSTM\revisao2_paper1\serie_horaria_gr4h.csv` | 2337547 | `ac5a89d193144cd9dec2198810320c09f848469e10d9e5b657d111f9b1f921b0` | `ac5a89d193144cd9dec2198810320c09f848469e10d9e5b657d111f9b1f921b0` | sim |
| `referencia/gr4h/gr4h_sim_teste.csv` | referencia | saída do airGR no teste do P1 (oráculo) | `D:\TTD_SCS_LSTM\revisao2_paper1\gr4h_sim_teste.csv` | 334954 | `858501401ca068546b4de7cbe6407260f5d96e9d53a8302543c3926aeebdf2d9` | `858501401ca068546b4de7cbe6407260f5d96e9d53a8302543c3926aeebdf2d9` | sim |
| `referencia/gr4h/gr4h_parametros.txt` | referencia | X1 a X4 calibrados pelo airGR no P1 | `D:\TTD_SCS_LSTM\revisao2_paper1\gr4h_parametros.txt` | 64 | `614e9ed853c546cb5495fae01db0d49eaafb456a8d053b7ced02be2566e76f39` | `614e9ed853c546cb5495fae01db0d49eaafb456a8d053b7ced02be2566e76f39` | sim |
| `referencia/cenapad/grade.pbs` | referencia | molde do job PBS da tese (miggpu) | `D:\Tese\experimentos\cenapad\grade.pbs` | 1498 | `647ae1b3da0202e65c3244cb13ed3a6ab6cefab07622bb5e58161c279534b566` | `647ae1b3da0202e65c3244cb13ed3a6ab6cefab07622bb5e58161c279534b566` | sim |
| `referencia/cenapad/setup_env.sh` | referencia | montagem do ambiente da tese no login do CENAPAD | `D:\Tese\experimentos\cenapad\setup_env.sh` | 674 | `3809395d21fece3f42a8cb3b1dce6ea12ff0986fab0aa6ae08647d16265ce634` | `3809395d21fece3f42a8cb3b1dce6ea12ff0986fab0aa6ae08647d16265ce634` | sim |
| `referencia/cenapad/feeder_tese.sh` | referencia | alimentador da fila da tese | `D:\Tese\experimentos\cenapad\feeder_tese.sh` | 1505 | `95fb330fdf69b2b2713acb055ed95b476604187b01593ce89430d62cb611c246` | `95fb330fdf69b2b2713acb055ed95b476604187b01593ce89430d62cb611c246` | sim |
| `referencia/cenapad/grade_paralela.py` | referencia | executor paralelo com .done e retomada (molde do infra/lotes.py) | `D:\Tese\experimentos\mclstm_p3\piloto_ssm\grade_paralela.py` | 6486 | `d0f0b49ccfd4438cf479ac07f003d577d3fe1bed40dcd9e404c9eb902c93e9c2` | `d0f0b49ccfd4438cf479ac07f003d577d3fe1bed40dcd9e404c9eb902c93e9c2` | sim |
| `referencia/cenapad/_runner_comum.py` | referencia | funções comuns do executor da tese | `D:\Tese\experimentos\mclstm_p3\piloto_ssm\_runner_comum.py` | 3946 | `e22d2ed4f71934383039bb007fe170bdb3e23139ab8dd3f54dae2baa8fc183b7` | `e22d2ed4f71934383039bb007fe170bdb3e23139ab8dd3f54dae2baa8fc183b7` | sim |

## Conferências cruzadas

Outras versões dos mesmos arquivos citadas no desenho; `sem_cr` compara ignorando o fim de linha (o repositório do P1 guarda CRLF).

| Cópia | Comparada com | Modo | Resultado |
|---|---|---|---|
| `importados/ttd_scs_lstm/__init__.py` | `D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\codigo\vendor\ttd_scs_lstm\__init__.py` | bytes | igual |
| `importados/ttd_scs_lstm/data/__init__.py` | `D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\codigo\vendor\ttd_scs_lstm\data\__init__.py` | bytes | igual |
| `importados/ttd_scs_lstm/data/dataset.py` | `D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\codigo\vendor\ttd_scs_lstm\data\dataset.py` | bytes | igual |
| `importados/ttd_scs_lstm/data/temporal.py` | `D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\codigo\vendor\ttd_scs_lstm\data\temporal.py` | bytes | igual |
| `importados/ttd_scs_lstm/models/__init__.py` | `D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\codigo\vendor\ttd_scs_lstm\models\__init__.py` | bytes | igual |
| `importados/ttd_scs_lstm/models/models.py` | `D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\codigo\vendor\ttd_scs_lstm\models\models.py` | bytes | igual |
| `importados/ttd_scs_lstm/models/topmodel_diff.py` | `D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\codigo\vendor\ttd_scs_lstm\models\topmodel_diff.py` | bytes | igual |
| `importados/ttd_scs_lstm/__init__.py` | `D:\Tese\experimentos\mclstm_p3\vendor\ttd_scs_lstm\__init__.py` | bytes | igual |
| `importados/ttd_scs_lstm/data/__init__.py` | `D:\Tese\experimentos\mclstm_p3\vendor\ttd_scs_lstm\data\__init__.py` | bytes | igual |
| `importados/ttd_scs_lstm/data/dataset.py` | `D:\Tese\experimentos\mclstm_p3\vendor\ttd_scs_lstm\data\dataset.py` | bytes | igual |
| `importados/ttd_scs_lstm/data/temporal.py` | `D:\Tese\experimentos\mclstm_p3\vendor\ttd_scs_lstm\data\temporal.py` | bytes | igual |
| `importados/ttd_scs_lstm/models/__init__.py` | `D:\Tese\experimentos\mclstm_p3\vendor\ttd_scs_lstm\models\__init__.py` | bytes | igual |
| `importados/ttd_scs_lstm/models/models.py` | `D:\Tese\experimentos\mclstm_p3\vendor\ttd_scs_lstm\models\models.py` | bytes | igual |
| `importados/ttd_scs_lstm/models/topmodel_diff.py` | `D:\Tese\experimentos\mclstm_p3\vendor\ttd_scs_lstm\models\topmodel_diff.py` | bytes | igual |
| `importados/ttd_scs_lstm/__init__.py` | `D:\Artigo_JOH\repo_paper1_continuous\src\ttd_scs_lstm\__init__.py` | sem_cr | igual |
| `importados/ttd_scs_lstm/data/__init__.py` | `D:\Artigo_JOH\repo_paper1_continuous\src\ttd_scs_lstm\data\__init__.py` | sem_cr | igual |
| `importados/ttd_scs_lstm/data/dataset.py` | `D:\Artigo_JOH\repo_paper1_continuous\src\ttd_scs_lstm\data\dataset.py` | sem_cr | igual |
| `importados/ttd_scs_lstm/data/temporal.py` | `D:\Artigo_JOH\repo_paper1_continuous\src\ttd_scs_lstm\data\temporal.py` | sem_cr | igual |
| `importados/ttd_scs_lstm/models/__init__.py` | `D:\Artigo_JOH\repo_paper1_continuous\src\ttd_scs_lstm\models\__init__.py` | sem_cr | igual |
| `importados/ttd_scs_lstm/models/models.py` | `D:\Artigo_JOH\repo_paper1_continuous\src\ttd_scs_lstm\models\models.py` | sem_cr | igual |
| `importados/ttd_scs_lstm/models/topmodel_diff.py` | `D:\Artigo_JOH\repo_paper1_continuous\src\ttd_scs_lstm\models\topmodel_diff.py` | sem_cr | igual |
| `importados/gpuq_progress.py` | `D:\Tese\experimentos\mclstm_p3\piloto_ssm\gpuq_progress.py` | bytes | igual |
| `referencia/tese/train_piloto_ssm.py` | `D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\codigo\origem\21_train.py` | bytes | igual |
| `referencia/tese/monta_folds.py` | `D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\codigo\origem\41_monta_folds.py` | bytes | igual |
| `referencia/pilotos/i0_nucleo.py` | `D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\piloto_I0\codigo\i0_nucleo.py` | bytes | igual |

## Conferência com o SHA-256 encurtado do desenho

- `referencia/p1/consolida_sim_p1.py`: o desenho escreve `d72dec6d…8dca8c`, e o arquivo tem `d72dec6ddbf6ae43a7acf09cb9c443c1e17ef1e2965635226a458771ac4dca8c` (início confere; fim `8dca8c` no desenho, `4dca8c` no arquivo). A cópia segue o arquivo, que é o da origem indicada no desenho [V]; a diferença é de transcrição no desenho [T].
- As outras 28 conferem [V].
