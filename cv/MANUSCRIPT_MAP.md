# Manuscript map: tables and figures

This file links each table and figure of the article and of its Supplementary Information (SI) to the script that
produces it, the environment that runs the script, the command and the output. Tables 1, 2, S1 to S6, S9 and S10 are
typed in the manuscript: for them, the entry gives the file and the key or column that hold the values, or the code
that fixes them. The numbers quoted in the text are mapped in `cv/NUMBERS_PROVENANCE.tsv`, and the files and their
keys are described in `cv/DATA_DICTIONARY.md`. Paths are relative to the root of the repository, and "l." gives line
numbers in the version of the file in this package. The map was checked against the manuscript text of
8 December 2026.

## Environments and commands

| Environment | Definition | What runs in it |
|---|---|---|
| training | `pyproject.toml` and `uv.lock` at the root, Python 3.13.10, with torch 2.6.0 installed after `uv sync` (see the README) | training, ABC and I0 runs; GR4H input and output (`make_gr4h_input_cv.py`, `finaliza_gr4h_cv.py`); parameter counts (`cv/texto_2026-12/scripts/conta_param_abc.py`, `cv/texto_2026-12/scripts/conta_parametros.py`); Figure 3 |
| analysis | `environment/analysis/pyproject.toml` and `environment/analysis/uv.lock`, Python 3.14.1; the extra `gis` adds the packages of Figure 1 | consolidation; generators of tables, numbers and figures; Figures 1, 2, 4 to 7 and S1 to S5 |
| R | R 4.6.1 with airGR 1.7.8, session in `environment/r_session.txt` | GR4H calibration (`cv/grade_cv_p1/gr4h/run_gr4h_airgr_cv.R`) |

Installation, from the root of the repository:

    uv sync --locked                                              # training (then torch, see the README)
    uv sync --locked --project environment/analysis               # analysis
    uv sync --locked --project environment/analysis --extra gis   # analysis with the packages of Figure 1

Activation:

    # training
    .venv\Scripts\activate                              # Windows
    source .venv/bin/activate                           # Linux
    # analysis
    environment\analysis\.venv\Scripts\activate         # Windows
    source environment/analysis/.venv/bin/activate      # Linux

Each entry below gives the folder to run from and a command of the form `python -B <script> [arguments]`, to be run
with the environment activated. `-B` keeps Python from writing `__pycache__` folders into the repository. Do not add
`-I`: it takes the folder of the script out of `sys.path`, and `gerar_tabelas_si.py` and `numeros_si_reescrita.py`
import `si_comum.py` from their own folder.

## Order of a run without training

    # analysis environment
    cd cv/grade_cv_p1
    python -B consolida_cv.py --saida resultados_check          # optional check of the consolidation, see below
    cd ../texto_2026-12
    python -B scripts/gera_tabelas_artigo.py                    # Tables 3 and 4
    python -B si_reescrita/gerar_tabelas_si.py                  # Tables S7, S8, S11 and S12
    python -B si_reescrita/numeros_si_reescrita.py              # writes si_reescrita/dispersao_nse_por_ano.csv
    python -B si_reescrita/gerar_figuras_si.py                  # Figures S2, S3, S5; writes si_reescrita/selecao_recessao.json
    python -B si_reescrita/numeros_recessao_fisica.py           # reads si_reescrita/selecao_recessao.json
    cd ../figuras_resultados
    python -B gerar_figuras_cv.py --json ../grade_cv_p1/resultados/numeros_artigo.json --runs ../grade_cv_p1/runs --saida figuras_finais --figuras cadeia,parametros,fdc,serie,abc,fisica
    cd ../..
    python -B cv/figuras/scripts/fig2_serie_vazao.py            # Figure 2
    python -B cv/figuras/scripts/fig1_area_estudo.py            # Figure 1: extra gis, layers and GDAL_PAM_ENABLED (see below)
    # training environment
    python -B cv/texto_2026-12/figuras_texto/fig_arquitetura_sim_pos_p2.py   # Figure 3

- The three scripts of `si_reescrita` that follow `gerar_tabelas_si.py` must run in this order:
  `gerar_figuras_si.py` reads the file written by `numeros_si_reescrita.py`, and `numeros_recessao_fisica.py` reads
  the file written by `gerar_figuras_si.py`; out of order, the script stops with FileNotFoundError. The two number
  scripts write the numbers of the SI text (`numeros_si_reescrita.md`, `numeros_recessao_fisica.md`), mapped in
  `cv/NUMBERS_PROVENANCE.tsv`.
- The table and figure generators read the shipped `cv/grade_cv_p1/resultados/numeros_artigo.json`, not the output
  of the consolidation check. `gera_tabelas_artigo.py` and `si_comum.py` stop if its SHA-256 is not
  `8338db0d4c2d4845f3ae52f01c9b2517680010d860b0d2917e7a273257738bb8`; `gerar_figuras_cv.py` compares the JSON and
  `painel_por_ano.csv` with `cv/grade_cv_p1/resultados/numeros_artigo.sha256` and lists any difference in its file
  `pendencias_figuras.txt`.
- Consolidation check: `consolida_cv.py --saida resultados_check` reads every run and writes
  `cv/grade_cv_p1/resultados_check/`. With the analysis environment as locked, `resultados_check/numeros_artigo.sha256`
  is expected to equal `resultados/numeros_artigo.sha256`. The JSON records the versions of Python, numpy, scipy and
  h5py under the key `ambiente`, so with other versions compare the files by content with `cv/compare_outputs.py`,
  which leaves that key out; for example, from the root:
  `python -B cv/compare_outputs.py --referencia cv/grade_cv_p1/resultados --teste cv/grade_cv_p1/resultados_check --arquivos numeros_artigo.json painel_por_ano.csv`
- Figure 1 needs the layers listed in [cv/figuras/README.md](figuras/README.md) and the environment variable
  `GDAL_PAM_ENABLED=NO` (Linux: `GDAL_PAM_ENABLED=NO python -B ...`; PowerShell: `$env:GDAL_PAM_ENABLED = "NO"`
  before the command), as in the header of its script.
- Figure 3 writes into `cv/figuras/saida/`, which its script does not create: run it after Figure 1 or 2, or give an
  output stem as argument (for example `cv/figuras/saida/fig_arquitetura`) after creating the folder.
- Every output above goes to a folder or a file name listed in `.gitignore`. The GR4H chain and `confere_gr4h_si.py`
  rewrite tracked files (Table S10).

## Labels of the contrasts

In `numeros_artigo.json`, the five contrasts of the main family are C1 to C5 (keys of `contrastes`, of
`holm_familia_nse.p_ajustado_por_contraste` and of `leituras_familia`). The manuscript calls them F1 to F5 (Table 4
and Table S12), because in the manuscript, and in `cv/texto_2026-12/si_reescrita/si_comum.py` (l. 33), C1 to C3 are
the information controls `LSTM_PET`, `LSTM_PETdist` and `LSTM_DUH_Topmodel_PeDist`. Each contrast is the yearly effect
of configuration A minus configuration B (keys `A` and `B` of each contrast):

| Manuscript | JSON | A | B |
|---|---|---|---|
| F1 | C1 | LSTM_DUH_Topmodel_PeOnly | LSTM |
| F2 | C2 | LSTM_DUH_Topmodel | LSTM |
| F3 | C3 | LSTM_DUH_SCS | LSTM |
| F4 | C4 | LSTM_DUH_SCS_PeOnly | LSTM_DUH_SCS |
| F5 | C5 | LSTM_DUH_Topmodel_PeOnly | LSTM_PETdist |

The other contrasts of Table 4 (D1 to D4, PD1 and PD2) have the same labels in the JSON. The JSON also holds the
contrasts G1 to G3, R1, R2, E2, J1, J2, I0_memoria and I0_volume; the defects G1 to G7 of Table S6 are unrelated to
them.

## Overview

| Item | Generator, or source of the typed values | Environment | Output |
|---|---|---|---|
| Table 1 | typed: `cv/grade_cv_p1/gerar_listas.py`, `listas/*.json`, model code | | |
| Table 2 | typed: `cv/grade_cv_p1/treinar_cv.py`, `config.json` of each run | | |
| Table 3 | `cv/texto_2026-12/scripts/gera_tabelas_artigo.py` | analysis | `cv/texto_2026-12/tabelas_artigo/tab3_cadeia.tex` |
| Table 4 | `cv/texto_2026-12/scripts/gera_tabelas_artigo.py` | analysis | `cv/texto_2026-12/tabelas_artigo/tab4_contrastes.tex` |
| Tables S1, S2 | typed: `cv/preto_dados/codigo/estaticos_lib.py` | | |
| Table S3 | typed: `marcacoes_qc_v2c_*.csv` | | |
| Table S4 | typed: `c3_retirados*.csv` | | |
| Table S5 | typed: `aceitacao_lado_a_lado*.csv` | | |
| Table S6 | typed: `cv/provenance_outputs/auditoria_final/` | | |
| Table S7 | `cv/texto_2026-12/si_reescrita/gerar_tabelas_si.py` | analysis | `cv/texto_2026-12/si_reescrita/tab_s7_kge.tex` |
| Table S8 | `cv/texto_2026-12/si_reescrita/gerar_tabelas_si.py` | analysis | `cv/texto_2026-12/si_reescrita/tab_s8_painel.tex` |
| Table S9 | typed: `numeros_artigo.json`, `cv/grade_cv_p1/abc/backbones.py` | | |
| Table S10 | typed: `cv/grade_cv_p1/gr4h/metricas_gr4h_cv.csv`, `numeros_artigo.json` | | |
| Table S11 | `cv/texto_2026-12/si_reescrita/gerar_tabelas_si.py` | analysis | `cv/texto_2026-12/si_reescrita/tab_s11_flv.tex` |
| Table S12 | `cv/texto_2026-12/si_reescrita/gerar_tabelas_si.py` | analysis | `cv/texto_2026-12/si_reescrita/tab_s12_margem.tex` |
| Figure 1 | `cv/figuras/scripts/fig1_area_estudo.py` | analysis, extra `gis` | `cv/figuras/saida/fig_area_estudo.png`, `.pdf` |
| Figure 2 | `cv/figuras/scripts/fig2_serie_vazao.py` | analysis | `cv/figuras/saida/fig_serie_vazao.png`, `.pdf` |
| Figure 3 | `cv/texto_2026-12/figuras_texto/fig_arquitetura_sim_pos_p2.py` | training | `cv/figuras/saida/fig_arquitetura.png`, `.pdf` |
| Figure 4 | `cv/figuras_resultados/gerar_figuras_cv.py` | analysis | `cv/figuras_resultados/figuras_finais/fig_cadeia_cv.png`, `.pdf` |
| Figure 5 | `cv/figuras_resultados/gerar_figuras_cv.py` | analysis | `cv/figuras_resultados/figuras_finais/fig_fdc_cv.png`, `.pdf` |
| Figure 6 | `cv/figuras_resultados/gerar_figuras_cv.py` | analysis | `cv/figuras_resultados/figuras_finais/fig_serie_cv.png`, `.pdf` |
| Figure 7 | `cv/figuras_resultados/gerar_figuras_cv.py` | analysis | `cv/figuras_resultados/figuras_finais/fig_parametros_cv.png`, `.pdf` |
| Figure S1 | `cv/figuras_resultados/gerar_figuras_cv.py` | analysis | `cv/figuras_resultados/figuras_finais/fig_abc_cv.png`, `.pdf` |
| Figure S2 | `cv/texto_2026-12/si_reescrita/gerar_figuras_si.py` | analysis | `cv/figuras_resultados/figuras_finais/fig_dispersao_cv.png`, `.pdf` |
| Figure S3 | `cv/texto_2026-12/si_reescrita/gerar_figuras_si.py` | analysis | `cv/figuras_resultados/figuras_finais/fig_recessao_cv.png`, `.pdf` |
| Figure S4 | `cv/figuras_resultados/gerar_figuras_cv.py` | analysis | `cv/figuras_resultados/figuras_finais/fig_fisica_cv.png`, `.pdf` |
| Figure S5 | `cv/texto_2026-12/si_reescrita/gerar_figuras_si.py` | analysis | `cv/figuras_resultados/figuras_finais/fig_i0_cv.png`, `.pdf` |

The expected SHA-256 of the 24 figure files are in [cv/figuras/expected_sha256.tsv](figuras/expected_sha256.tsv).

## Main text

### Table 1. Rungs of the attribution chain and information controls

Typed. Sources of the values:

- Configuration names and the network built for each (`model_type`): the dictionary `MT` of
  `cv/grade_cv_p1/gerar_listas.py` (l. 20 to 37) and the key `model_type` of each entry of `rodadas` in
  `cv/grade_cv_p1/listas/preto.json` and `cv/grade_cv_p1/listas/jg.json`. The networks are built by
  `create_model_ext` in `cv/grade_cv_p1/models_ext.py` (l. 64; `lstm_petdist`) and, for every other type, by
  `create_model` in `cv/grade_cv_p1/vendor/ttd_scs_lstm/models/models.py` (l. 1177), where rungs 1 to 3 are the
  branches `lstm_lumped_calonly`, `lstm_lumped_rainonly` and `lstm_lumped_wmean` (l. 1223 to 1240).
- Rungs 11 to 13 in the Preto only: the run lists written by `gerar_listas.py` (Preto, l. 113 to 134;
  Jacaré-Guaçu, l. 137 to 157).
- n = 182 and 137 sub-catchments: rows of `cv/preto_dados/estaticos/estaticos_58585000.csv` and
  `cv/jg_dados/estaticos/estaticos_62776800.csv`.

### Table 2. Network and training configuration

Typed. Sources in `cv/grade_cv_p1/treinar_cv.py` unless stated:

- 2 layers, hidden size 64, learning rate 1e-3, 150 epochs, early-stopping patience 25, batch size 512, lookback
  240 h, horizon 1 h: defaults of the arguments (l. 534 to 541).
- Dropout 0.1, weight decay 1e-5 and gradient clipping at norm 1.0: the dictionary `config` (l. 554 to 566); the
  clipping is applied at l. 268 and 269.
- AdamW, with the physical parameters at ten times the learning rate of the network: `create_optimizer`
  (l. 318 to 338; physical parameters selected by name at l. 326 to 328, rate at l. 336).
- ReduceLROnPlateau (mode max, factor 0.5, patience 7, minimum 1e-6), stepped on the validation NSE: l. 344 to 346
  and l. 378. Early stopping on the validation NSE: l. 382 to 397.
- Decoder Linear, ReLU, Dropout, Linear: `cv/grade_cv_p1/vendor/ttd_scs_lstm/models/models.py`, l. 320 to 325.
- Determinism: `set_seed` (l. 58 to 64), with cuDNN deterministic and its benchmark mode off.
- Precision and weight initialization: the training code (`treinar_cv.py`, `models_ext.py` and
  `cv/grade_cv_p1/vendor/`) has no autocast, gradient scaler, half precision, TF32 setting or call that initializes
  weights, so the PyTorch defaults apply.
- Cross-validation rule: key `regra` of `cv/preto_dados/dataset_v2c/folds/folds.json` and
  `cv/jg_dados/dataset_v2c3/folds/folds.json`.
- Seeds: the run lists of `gerar_listas.py` (seed 42 only for Phys_DUH_Topmodel, l. 129 and 130, and for the
  Jacaré-Guaçu PeDist control, l. 150 and 151) and the key `seed` of the entries of `listas/preto.json` and
  `listas/jg.json`. The runs are listed in `cv/grade_cv_p1/resultados/rodadas.csv` (columns `nome`, `semente` and
  `estado`), and the replaced seeds in the key `reposicoes` of `por_config_ano` in `numeros_artigo.json`.
- The values used by each run are recorded in the key `config` of the `config.json` of its folder,
  `cv/grade_cv_p1/runs/<catchment>/fold_<year>/<configuration>/seed<seed>/`.

### Table 3. Test-year performance of the attribution chain, the controls, the 720 h window and GR4H

- Generator: `cv/texto_2026-12/scripts/gera_tabelas_artigo.py`, analysis environment.
- Command, from `cv/texto_2026-12`: `python -B scripts/gera_tabelas_artigo.py`
- Output: `cv/texto_2026-12/tabelas_artigo/tab3_cadeia.tex`; the same run writes `tab4_contrastes.tex` and
  `resumo_numeros_texto.md` in that folder.
- Values: key `tab3` of `cv/grade_cv_p1/resultados/numeros_artigo.json`, one row per catchment and configuration
  (`nse`, `nse_conjunto`, `lognse`, `kge`, `pbias`, `fhv`, `flv`, `abs_pbias_jul_out`, `delta_nse_lstm`,
  `ic90_inferior`, `ic90_superior`, `anos_favoraveis` and `k_delta`; `sementes_por_ano` marks the rows with one
  seed).

### Table 4. Paired contrasts by catchment and in their synthesis

- Generator, environment and command: those of Table 3.
- Output: `cv/texto_2026-12/tabelas_artigo/tab4_contrastes.tex`.
- Values: keys of `numeros_artigo.json`: `contrastes` (for each contrast, `A`, `B`,
  `por_metrica.<metric>.por_bacia.<catchment>` and `por_metrica.<metric>.sintese`),
  `holm_familia_nse.p_ajustado_por_contraste` and `leituras_familia`. Labels as in "Labels of the contrasts".

### Figure 1. Study areas

- Generator: `cv/figuras/scripts/fig1_area_estudo.py`, analysis environment with the extra `gis`.
- Command, from any folder (here the root of the repository), with `GDAL_PAM_ENABLED=NO`:
  `python -B cv/figuras/scripts/fig1_area_estudo.py`
- Output: `cv/figuras/saida/fig_area_estudo.png` (600 dpi) and `fig_area_estudo.pdf`.
- Reads: the sub-catchments `cv/preto_dados/estaticos/ottobacias_58585000.gpkg` and
  `cv/jg_dados/estaticos/ottobacias_62776800.gpkg`, the Natural Earth layer of
  `cv/figuras/camadas/naturalearth_lowres/` and 15 files that are not redistributed (terrain rasters, state
  boundaries and rain-gauge network), whose sources, names and checksums are in [cv/figuras/README.md](figuras/README.md).

### Figure 2. Daily rainfall and hourly discharge

- Generator: `cv/figuras/scripts/fig2_serie_vazao.py`, analysis environment.
- Command, from any folder (here the root of the repository): `python -B cv/figuras/scripts/fig2_serie_vazao.py`
- Output: `cv/figuras/saida/fig_serie_vazao.png` (600 dpi) and `fig_serie_vazao.pdf`.
- Reads: `cv/preto_dados/dataset_v2c/folds/fold_2021.h5` and `cv/jg_dados/dataset_v2c3/folds/fold_2017.h5`.

### Figure 3. Two-stage architecture

- Generator: `cv/texto_2026-12/figuras_texto/fig_arquitetura_sim_pos_p2.py`, training environment: its header (l. 12)
  runs it with Python 3.13.10, matplotlib 3.10.8 and numpy 2.4.1, the versions of the training environment, and the
  PNG of the manuscript records matplotlib 3.10.8.
- Command, from the root of the repository: `python -B cv/texto_2026-12/figuras_texto/fig_arquitetura_sim_pos_p2.py`
- Output: `cv/figuras/saida/fig_arquitetura.png` (300 dpi) and `fig_arquitetura.pdf` (l. 172 to 174); the folder
  must exist (see the order above). The figure reads no data.

### Figures 4 to 7

- Generator: `cv/figuras_resultados/gerar_figuras_cv.py`, analysis environment. One run draws Figures 4 to 7, S1
  and S4.
- Command, from `cv/figuras_resultados` (the script runs from any folder with these paths adjusted):
  `python -B gerar_figuras_cv.py --json ../grade_cv_p1/resultados/numeros_artigo.json --runs ../grade_cv_p1/runs --saida figuras_finais --figuras cadeia,parametros,fdc,serie,abc,fisica`
- Output: `cv/figuras_resultados/figuras_finais/`, PNG at 300 dpi and PDF: `fig_cadeia_cv` (Figure 4), `fig_fdc_cv`
  (Figure 5), `fig_serie_cv` (Figure 6) and `fig_parametros_cv` (Figure 7). The same folder receives
  `fig_parametros_cv_limites.csv`, `selecao_eventos.json` and `pendencias_figuras.txt`. The option `painel` of
  `--figuras` draws a panel that is not in the manuscript (Table S8 gives those values).
- Reads, from `numeros_artigo.json`: for Figure 4, `delta_nse_lstm`, `ic90_inferior` and `ic90_superior` of `tab3`,
  the yearly effects paired by seed from the metrics of the runs in `rodadas`, and the margin
  `constantes.margens.nse`; for Figure 7, `learned_params` of each run in `rodadas`, with
  `parametros_aprendidos.resumo_por_bacia_e_config`. Figures 5 and 6 read the `predictions.npz` of the runs in
  `cv/grade_cv_p1/runs/`, each checked against the key `sha256_npz` of its entry in `rodadas`, averaged over the
  seeds of `por_config_ano`; the rainfall of Figure 6 is `test/precipitation` of the fold files (`--folds-preto` and
  `--folds-jg`, by default the fold folders of the package).

## Supplementary Information

### Table S1. Roughness coefficient by land-cover class

Typed. `MANNING_N_P1` and `N_REF` in `cv/preto_dados/codigo/estaticos_lib.py`, identical in
`cv/jg_dados/codigo/estaticos_lib.py`: n = 0.150 (class 1, forest), 0.100 (2, non-forest natural vegetation), 0.035
(3, agriculture, the reference `N_REF`), 0.025 (4, non-vegetated), 0.030 (5, water) and 0.015 (7, urbanized area);
the column n/n_ref divides each value by 0.035. The ratio is computed by `fator_manning` in the same file and applied
by `cv/preto_dados/codigo/e03_tc.py` and `cv/jg_dados/codigo/j05_tc_jg.py`, which give the column `tc_manning_h` of
the static files of Table 1. The same constants are in `scripts/data_prep/tc/calculate_tc_manning.py` of version
1.1.0 (git tag `v1.1.0`).

### Table S2. Grouping of the MapBiomas classes

Typed. `RECLASS_P1` in the same file maps each MapBiomas code to the classes of Table S1 (`reclassificar_p1`). Code
27 (not observed) goes to class 6, whose n is 0.035; codes absent from `RECLASS_P1` (9, 31, 50 and any other) give
class 0, which `fator_manning` sets to `N_REF`. The class names are typed in the manuscript.

### Table S3. Quality control of the telemetric gauges

Typed. Number of rows by value of the column `regra` in `cv/preto_dados/chuva_v2c/marcacoes_qc_v2c_58585000.csv` and
`cv/jg_dados/chuva/v2c3/marcacoes_qc_v2c_62776800.csv`, one row per flagged hour (R0, R3), gauge-month (R1, R2) or
series and window (R4).

- Preto: the file covers the two windows of the record (column `janela`: 2020, and from 2021 on), and the counts
  add them: R0 10, R1 59, R2 152, R3 147; the one row with `regra` equal to "R3 mantida pelo par" is the hour kept
  because of the conventional gauge ("1 kept"); R4 has four rows, two series (02143087 and 02244157) in the two
  windows.
- Jacaré-Guaçu: R0 103, R1 18, R2 142, R3 241, no R4.
- Rules: `qc` and `limiar_r4` in `cv/preto_dados/codigo/chuva_lib.py` (the same code is in
  `cv/preto_dados/codigo/v2c/chuva_lib.py` and `cv/jg_dados/codigo/chuva_lib.py`) and `qc_v1` in
  `cv/jg_dados/codigo/v2c3/v2c_lib.py`. The files are written by `cv/preto_dados/codigo/v2c/w01_construcao.py` and
  `cv/jg_dados/codigo/v2c3/w02_construcao.py`.

### Table S4. Daily values removed from the conventional gauges

Typed. `cv/preto_dados/chuva_v2c/c3_retirados_58585000.csv` and `cv/jg_dados/chuva/v2c3/c3_retirados.csv`, one row
per removed value: gauge `codigo`, date `dia` and V `valor_mm`; "Nearest gauges" is the largest of
`viz1_max_sobre_V`, `viz2_max_sobre_V` and `viz3_max_sobre_V`; "V1" is `v1_max_sobre_V` and "IMERG" is
`imerg_max_sobre_V`. Footnote a: `k_c2_no_ano` equal to -1, the one-day correction of that gauge-year (`dia` is the
corrected date). Rule: `cv/preto_dados/codigo/v2c/c3_preto.py` and `cv/jg_dados/codigo/v2c3/c3_lib.py`; the files
are written by the two construction scripts of Table S3.

### Table S5. Annual acceptance tests of the forcing

Typed.

- Preto: `cv/preto_dados/chuva_v2c/aceitacao_lado_a_lado_58585000.csv`, rows with `forcante` equal to V2c_P
  (written by `cv/preto_dados/codigo/v2c/w04_relatos.py`). A2: `A2_razao`. A3: `A3_jun_set_mm` / `A3_limite_mm`,
  shown where the test applies (`A3_decisivo`, 2024) and in the reported year 2020. A4: `A4_P_menos_Q_mm` when
  `A4_cobertura_q` is at least 0.95, otherwise "not tested" with `A4_cobertura_q` as a percentage. Footnote a (2025
  tested from January to November): `cv/preto_dados/codigo/v2c/w03_aceitacao.py`.
- Jacaré-Guaçu: `cv/jg_dados/chuva/v2c3/aceitacao_lado_a_lado.csv`, rows with `forcante` equal to V2c3 and `periodo`
  equal to "decisivo" (written by `cv/jg_dados/codigo/v2c3/w03_aceitacao.py`): `A2_razao`, `A3_total_mm` /
  `A3_limite_mm`, and A4 as in the Preto, computed only for 2017 to 2023 (`ANOS_Q` in
  `cv/jg_dados/codigo/v06_aceitacao.py`), so the row of 2016 shows a dash.
- Bold: `A2_passa` or `A3_passa` false. The annual and June-to-September totals behind the ratios are in the files
  `aceitacao_anual_*` and `aceitacao_jun_set_*` of the same folders.

### Table S6. Gauge-level defects found by the final audit

Typed. Files in `cv/provenance_outputs/auditoria_final/`, written by the audit scripts of `cv/auditoria_final/`
(provenance records, described in `cv/PROVENANCE.md`):

- `tabela_efeitos_defeitos.csv` (`b18_tabela_efeitos.py`), one row per defect and year: `bacia_frac` is the change
  of the annual catchment total (the percentages of G1, G2 and G4 to G7) and `bacia_dif_mm` the same in mm (G2, and
  the +61 and +59 mm of G6); `unid_mais_1pct`, `unid_mais_5pct` and `area_mais_5pct` count the sub-catchments, and
  their share of the area, that change by more than 1% or 5%; `unid_max` and `unid_max_frac` give the sub-catchment
  with the largest change and that change (-8% to -27% in G3, +7.0% in G4, +4.1% and +2.0% in G5, 2.2 times the
  rainfall in G6, under 2% in G7).
- `b21_sens_exata.json` (`b21_sens_exata.py`): the acceptance tests with and without each defect. The yearly
  percentages of G3 are `JG.acum_5postos.A2` divided by `JG.base.A2`, minus one; the A2 and A4 values of G6 with the
  gauge left out are in `Preto.sub_02244164` (the values with the gauge are those of Table S5).
- `b07_duplicata_JG.json` (`b07_detalhe_duplicata.py`): G1, with `dist_km`, `dias_comuns`, `dias_comuns_diferentes`
  and the yearly coverage of the two gauges.
- `c_constantes_zeros_JG.csv` and `c_constantes_zeros_Preto.csv` (`b04_cfgh.py`): runs of zeros and of constant
  values (G2, G4, G5), with their dates, days, values and the total of the neighboring gauges (`soma_outros_idw`).
- `h_acumulo_pos_lacuna_JG.csv` and `h_acumulo_pos_lacuna_Preto.csv` (`b14_acumulo.py`): days after a gap, by gauge
  (column `dias_pos_lacuna`: the 475 days of G3, 199 of them at 02248005, and the 35 and 11 days of G7).
- Areas of the sub-catchments of G3 (13.4 km²) and G6 (4.3 km²): column `area_km2` of the static files of Table 1,
  in the row whose `cobacia` is the code in `unid_max`.
- Printed by the audit scripts and not written to a file: the support share of 2019 without gauge 02147059 (0.162,
  `b10_complementos.py`; the 0.160 with it is in `cv/jg_dados/chuva/v2c3/sustentacao_por_ano.csv`), the weekdays of
  the accumulated readings of G3 (`b16_exemplos_acumulo.py`) and the ratios of gauge 02244164 to its neighbors in G6
  (0.41 and 0.45, `b12_pares_sem_parceiro.py`).

### Table S7. KGE decomposition of the attribution chain

- Generator: `cv/texto_2026-12/si_reescrita/gerar_tabelas_si.py`, analysis environment. One run writes Tables S7,
  S8, S11 and S12.
- Command, from `cv/texto_2026-12`: `python -B si_reescrita/gerar_tabelas_si.py` (add `--saida <folder>` to write
  elsewhere).
- Output: `cv/texto_2026-12/si_reescrita/tab_s7_kge.tex`, with `tab_s8_painel.tex`, `tab_s11_flv.tex`,
  `tab_s12_margem.tex` and `conferencias_tabelas.txt`, the log of the checks of the four tables.
- Values: rows of `cv/grade_cv_p1/resultados/painel_por_ano.csv` with `semente` equal to "media" (columns `kge`, `r`,
  `alpha` and `beta`), averaged over the test years; the KGE is checked against `tab3` of `numeros_artigo.json`.

### Table S8. Metric panel by catchment and test year

- Generator, environment and command: those of Table S7. Output: `cv/texto_2026-12/si_reescrita/tab_s8_painel.tex`.
- Values: columns `nse`, `lognse`, `kge`, `pbias`, `fhv` and `flv` of the rows of `painel_por_ano.csv` with
  `semente` equal to "media", by test year, and their mean over the years (GR4H included). The asterisk marks the
  cells with `n_sementes` below 3, and the dagger and its note the cells with a replaced seed, from
  `por_config_ano.<catchment>.<configuration>.<year>.reposicoes` of `numeros_artigo.json` (keys `semente` and
  `reposta_por`).

### Table S9. Networks of the architecture sweep

Typed.

- Configuration: default arguments of the classes in `cv/grade_cv_p1/abc/backbones.py`: `LSTMBackbone` (l. 23),
  `GRUBackbone` (l. 34), `TransformerBackbone` (l. 89 and 90, with the causal mask of l. 101), `MLPBackbone`
  (l. 210 to 215) and `DLinearBackbone` (l. 119), built by `make_backbone` (l. 228 to 233).
- Parameters: key `n_params` of the runs named `ABC_<network>` in `extras_rodadas` of `numeros_artigo.json`, the same
  in all 15 runs of the Preto and 21 of the Jacaré-Guaçu. `cv/texto_2026-12/scripts/conta_param_abc.py` recomputes
  them with 3 input channels, horizon 1 and lookback 240 (training environment, from `cv/texto_2026-12`:
  `python -B scripts/conta_param_abc.py`; printed only).
- NSE: key `nse` of the rows `ABC_lstm`, `ABC_gru`, `ABC_transformer`, `ABC_mlp` and `ABC_dlinear` of `tab3` in
  `numeros_artigo.json`.

### Table S10. GR4H by fold

Typed.

- Rows: `cv/grade_cv_p1/gr4h/metricas_gr4h_cv.csv`, columns `nse`, `kge`, `NSE_calibracao` and
  `n_horas_fora_mascara` (scored hours; in the Jacaré-Guaçu, `n_horas_teste` minus the test hours in the pulse mask).
- Means: keys `nse` and `kge` of the row `GR4H` of `tab3` in `numeros_artigo.json`, the means of the unrounded columns
  of the CSV. The key `kge_media` of `cv/texto_2026-12/numeros_si_gr4h.json` is the mean of values rounded to four
  decimals and gives 0.884 in the Preto, where the table prints 0.885.
- Chain that writes the CSV, from `cv/grade_cv_p1/gr4h`, in series:
  1. `python -B make_gr4h_input_cv.py` (training environment): writes `entrada/<catchment>/fold_<year>.csv`.
  2. For each fold, `Rscript run_gr4h_airgr_cv.R entrada/<catchment>/fold_<year>.csv saida/<catchment>/fold_<year>`
     (R environment): writes `sim_continua.csv` and `params_r.txt`.
  3. `python -B finaliza_gr4h_cv.py` (the Python of step 1, as recorded in `RESUMO_GR4H.md`): writes
     `predictions.npz` and `params.json` in each fold folder, `metricas_gr4h_cv.csv` and `erros.json`.
  4. Optional: `python -B resumo_gr4h_cv.py` (pandas only; either Python environment) rewrites `RESUMO_GR4H.md`.

  Steps 2 to 4 rewrite tracked files in place: `git status` lists them, and `cv/compare_outputs.py` compares them by
  content with an untouched copy of the repository.
- Check: `cv/texto_2026-12/scripts/confere_gr4h_si.py` (analysis environment, from `cv/texto_2026-12`:
  `python -B scripts/confere_gr4h_si.py`) recomputes NSE and KGE from `sim_continua.csv` and the fold files and
  rewrites the tracked `cv/texto_2026-12/numeros_si_gr4h.json`, whose keys `script` and `fonte_ref` hold absolute
  paths.

### Table S11. Sensitivity of the low-flow signature

- Generator, environment and command: those of Table S7. Output: `cv/texto_2026-12/si_reescrita/tab_s11_flv.tex`.
- Values: columns `flv` (modified FLV, Eq. S1) and `flv_y` (original FLV, Eq. S2) of the rows "media" of
  `painel_por_ano.csv`, averaged over the test years; "Years" counts the test years with `flv_y` defined. The
  modified FLV is checked against `tab3`, and the runs with undefined `flv_y` are counted from `rodadas` and
  `extras_rodadas` (log only).

### Table S12. Reading of the main family under other NSE margins

- Generator, environment and command: those of Table S7. Output: `cv/texto_2026-12/si_reescrita/tab_s12_margem.tex`.
- Values: margins 0.030 to 0.060 (`MARGENS`, l. 189); for C1 to C5 of the JSON (F1 to F5 in the manuscript), the
  catchment rows from `contrastes.<label>.por_metrica.nse.por_bacia.<catchment>.tost_sensibilidade.<margin>.equivalente`
  and the synthesis from `contrastes.<label>.por_metrica.nse.sintese.sensibilidade_inversao.<margin>`,
  `holm_familia_nse.p_ajustado_por_contraste` and the keys `medias_bacias` and `mesmo_sinal_nas_bacias` of
  `leituras_familia`; the reading at the margin of the main text (0.047) is checked against
  `leituras_familia.<label>.categoria`.

### Figures S1 and S4

- Generator, environment and command: those of Figures 4 to 7 (one run).
- Output: `cv/figuras_resultados/figuras_finais/fig_abc_cv.png` and `.pdf` (Figure S1), `fig_fisica_cv.png` and
  `.pdf` (Figure S4), PNG at 300 dpi.
- Reads: Figure S1, the yearly NSE in `por_config_ano` of the runs `ABC_*`, LSTM_Lumped and LSTM; Figure S4, the
  `predictions.npz` of Phys_DUH_SCS, Phys_DUH_Topmodel, LSTM_DUH_Topmodel and LSTM_DUH_Topmodel_Baseflow in the Preto.

### Figures S2, S3 and S5

- Generator: `cv/texto_2026-12/si_reescrita/gerar_figuras_si.py`, analysis environment; it imports the style and the
  readers of `gerar_figuras_cv.py`.
- Command, from `cv/texto_2026-12`, after `python -B si_reescrita/numeros_si_reescrita.py`:
  `python -B si_reescrita/gerar_figuras_si.py` (`--saida <folder>` writes the figures elsewhere).
- Output: `cv/figuras_resultados/figuras_finais/fig_dispersao_cv` (Figure S2), `fig_recessao_cv` (Figure S3) and
  `fig_i0_cv` (Figure S5), PNG at 300 dpi and PDF; `selecao_recessao.json` and `pendencias_figuras_si.txt` in
  `cv/texto_2026-12/si_reescrita/`.
- Reads: Figure S2, `si_reescrita/dispersao_nse_por_ano.csv`, written by `numeros_si_reescrita.py` as the standard
  deviation (ddof 1) of the NSE of the runs over the seeds of `por_config_ano` in each test year; Figure S3, the
  `predictions.npz` of LSTM, LSTM_DUH_SCS_PeOnly and LSTM_DUH_Topmodel_PeOnly and the rainfall of the fold files, over
  the 90 days that end at the lowest observed discharge; Figure S5, the NSE and logarithmic NSE of each seed of the
  runs `I0_padrao`, `I0_nivel` and `I0_transportado` in `extras_rodadas`.

## How this map was checked

The script, folder and arguments of each entry were read in the code of this package, and each table and figure in
the manuscript. The data rows that `gera_tabelas_artigo.py` and `gerar_tabelas_si.py` wrote in the run that built
the manuscript are identical to those of the manuscript (lines with cells: Table 3, 37; Table 4, 25; Table S7, 34;
Table S8, 233; Table S11, 22; Table S12, 17); captions, notes and page layout are edited in the manuscript. The
figure files written by the generators in that run have the SHA-256 of `cv/figuras/expected_sha256.tsv`, which are
those of the manuscript files. The cells of the typed tables were compared with the files, keys and code given in
their entries.
