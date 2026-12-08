# DUH-SCS-TOPMODEL-LSTM: continuous simulation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21016682.svg)](https://doi.org/10.5281/zenodo.21016682)
[![Code: MIT](https://img.shields.io/badge/code-MIT-yellow.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA.md)

Code, processed per-sub-catchment data, per-run predictions and records, trained weights and
analysis scripts for hourly continuous streamflow simulation with a differentiable hybrid
rainfall-runoff model in two Brazilian catchments, accompanying the article by Azevedo, Oliveira
and Fagundes (reference added here once published).

Version 2.0.0 replaces the single-catchment experiment of versions 1.x, and its numbers are not
comparable with theirs (see [CHANGELOG.md](CHANGELOG.md)). The concept DOI
[10.5281/zenodo.21016682](https://doi.org/10.5281/zenodo.21016682) resolves to the latest version;
version 1.1.0 remains at [10.5281/zenodo.23404030](https://doi.org/10.5281/zenodo.23404030) and in
the git tag `v1.1.0`, and version 1.0.0 at
[10.5281/zenodo.21016683](https://doi.org/10.5281/zenodo.21016683).

Contents: [study design](#model-and-study-design), [layout](#repository-layout),
[installation](#installation), [environments](#which-environment-runs-which-script),
[reproducing the manuscript](#reproducing-the-manuscript-without-training),
[retraining](#retraining), [data dictionary](#data-dictionary),
[tables, figures and numbers](#where-each-table-figure-and-number-comes-from), [records](#records),
[provenance](#provenance-of-the-datasets), [licences](#licences), [citation](#citation),
[previous versions](#previous-versions), [use of generative AI](#use-of-generative-ai).

## Model and study design

A differentiable hybrid rainfall-runoff model for hourly continuous simulation: a distributed unit
hydrograph (DUH) for routing, SCS-CN or TOPMODEL runoff generation, and an integrating LSTM, trained
end to end. Observed discharge is never a model input; it is only the training target. Each
configuration predicts the discharge of the next hour (horizon 1 h) from a 240 h window of its
inputs: rainfall or effective precipitation per sub-catchment, potential evapotranspiration in the
information controls, and two calendar variables (hour of the day and month). The physical layers
also read static attributes of the sub-catchments (area, curve number, concentration time and
topographic wetness index).

| Catchment | Gauge (ANA) | Area | Sub-catchments | Test years | Hourly data used |
|---|---|---|---|---|---|
| Preto River upstream of Manuel Duarte | 58585000 | 3,117 km² | 182 | 2021 to 2025 | 2020 to 2025 |
| Jacaré-Guaçu River upstream of Gavião Peixoto | 62776800 | 2,432 km² | 137 | 2017 to 2023 | 2016 to 2023 |

- Calendar-year cross-validation, one held-out test year per fold. The fold of test year Y validates
  on year Y + 1 (cyclically: the last fold validates on the first test year), for early stopping,
  and trains on the remaining years, three in the Preto and five in the Jacaré-Guaçu. Each fold file
  holds the whole forcing record of its catchment and, in each split, the discharge of that split's
  years only. In the Jacaré-Guaçu, the 385 hours of the operational pulses of the upstream
  hydropower plants are dropped from training and validation and are not scored.
- Seeds: three (42, 43 and 44) per configuration and test year. Two configurations were trained with
  one seed (42) per fold: the purely physical baseline with TOPMODEL (rung 13), run in the Preto
  only, and, in the Jacaré-Guaçu, the PeDist control (C3). A failed run is repeated once with the
  same seed; after a second failure its seed is replaced by 45 (then 46) in both arms of every
  contrast that uses it; failures of the pure-physics baselines are only reported. Three
  Jacaré-Guaçu runs of seed 43 failed twice (LSTM_DUH_Topmodel in 2018,
  LSTM_DUH_SCS and LSTM_DUH_Topmodel_PeOnly in 2019). Six Jacaré-Guaçu cells (configuration and test
  year) therefore have four seeds, 42 to 45 (LSTM in 2018 and 2019, LSTM_DUH_Topmodel_PeOnly in
  2018, and LSTM_DUH_SCS_PeOnly, LSTM_DUH_Topmodel and LSTM_PETdist in 2019), and the three cells of
  the failed runs have seeds 42, 44 and 45. The I0 test reads the LSTM_DUH_Topmodel_PeOnly checkpoints
  of seeds 42, 43 and 44 of each fold, where they exist, so in the Jacaré-Guaçu in 2019 it has seeds
  42 and 44. Failures and their
  handling are listed under [Records](#records).
- Attribution chain of 13 rungs (Table 1 of the article), from the lumped LSTM with calendar
  variables only to the pure-physics baselines; rungs 11 to 13 run in the Preto only. Three
  information controls: LSTM_PET (C1), LSTM_PETdist (C2) and LSTM_DUH_Topmodel_PeDist (C3, PeDist).
- A 720 h input window for LSTM and LSTM_PETdist, as a descriptive check.
- The ABC experiment: a lumped architecture sweep (LSTM, GRU, Transformer, MLP and DLinear) with the
  catchment-mean rainfall and the two calendar variables (input mode B), batch 1024.
- A lumped GR4H benchmark (R, airGR), calibrated in each fold on the training hours outside the
  pulse mask, after one year of warm-up.
- The I0 test: inference only, with the trained LSTM_DUH_Topmodel_PeOnly weights under three
  initial TOPMODEL storage deficits (`I0_padrao`, `I0_nivel`, `I0_transportado`).

Training configuration of the attribution chain and of the information controls (Table 2 of the
article), fixed a priori and, apart from the seeds, identical in every configuration, fold and
catchment, with no hyperparameter search: AdamW with weight decay 1e-5 and learning rate 1e-3 for
the network and 1e-2 for the physical parameters; ReduceLROnPlateau on the validation NSE (factor
0.5, patience 7, minimum 1e-6); up to 150 epochs with early stopping on the validation NSE
(patience 25); batch 512; gradient clipping at norm 1.0; window 240 h; horizon 1 h; FP32, with the
cuDNN TF32 setting left at the PyTorch default; fixed seeds and cuDNN deterministic mode; PyTorch
default weight initialization. The configurations with an LSTM use 2 layers, hidden size 64 and
dropout 0.1, followed by the decoder Linear, ReLU, Dropout, Linear; the two pure-physics baselines
(rungs 12 and 13, Phys_DUH_SCS and Phys_DUH_Topmodel) have no network and train only their physical
parameters. The loss is MSE(Q̂, log(1 + Q)) + 0.01 MSE(expm1(ReLU(Q̂)), Q), with Q̂ the log-scale
output of the model (of the decoder, where there is one).
These values are set in `cv/grade_cv_p1/treinar_cv.py` (command-line defaults at l. 534 to 541);
[cv/MANUSCRIPT_MAP.md](cv/MANUSCRIPT_MAP.md) gives the line of each. The 720 h runs change only the
window. The ABC sweep has its own trainer, `cv/grade_cv_p1/abc/treinar_abc.py`, and differs in
several settings, among them batch 1024, fully deterministic algorithms, early stopping that counts
only gains in validation NSE larger than 1e-5, and two numerical safeguards in the loss and the
prediction (Supplementary Section S5).

## Repository layout

Folder and file names under `cv/` are in Portuguese, as the runs wrote and read them; the English
meaning is given here and in [cv/DATA_DICTIONARY.md](cv/DATA_DICTIONARY.md).

```
README.md  CHANGELOG.md  CITATION.cff  .zenodo.json  LICENSE  LICENSE-DATA.md
pyproject.toml  uv.lock  .python-version   training environment (Python 3.13.10; torch installed apart)
environment/
  analysis/                  analysis environment (Python 3.14.1)
  data_prep/                 record of the environment of the data preparation (not installed)
  r_session.txt              R session of the GR4H calibration
  frozen_env_2026-09-29.txt  packages of the training environment, recorded in version 1.1.0
src/ttd_scs_lstm/            model code (DUH, SCS-CN, TOPMODEL, LSTM), unchanged from version 1.1.0
cv/                          the cross-validation study of version 2.0.0
  DATA_DICTIONARY.md  MANUSCRIPT_MAP.md  NUMBERS_PROVENANCE.tsv  PROVENANCE.md
  PROVENANCE_REDACTIONS.tsv  MANIFEST_SHA256.tsv  compare_outputs.py
  grade_cv_p1/               the grid ("grade") of runs
    treinar_cv.py            trainer of one run ("treinar": train)
    executor.py              runs a list of runs on one GPU
    listas_portateis.py      writes portable retraining lists ("listas": lists)
    consolida_cv.py          consolidation and statistics
    ANALISE_PLANO*.md        analysis plan and its clarifications, with their SHA-256
    LEIA-ME_CONSOLIDA.md     notes of the consolidation ("leia-me": read me)
    vendor/                  copy of the model code imported by the runs
    abc/                     architecture sweep (ABC experiment)
    i0/                      inference-only test of the initial TOPMODEL deficit
    gr4h/                    GR4H benchmark
    listas/                  run lists, as they ran
    runs/                    one folder per run: predictions, results, weights, records
    runs_teste/              tests run before the grid ("teste": test)
    resultados/              consolidated results and numbers of the article ("resultados": results)
    quarentena_egpu_2026-12-05/  record of the runs quarantined on 5 December 2026
  modelo/                    statistics package p1nv and its copy of the model code ("modelo": model)
  preto_dados/               data of the Preto ("dados": data)
    dataset_v2c/             fold files ("folds/"), base file and manifest
    estaticos/               static attributes and sub-catchment polygons ("estáticos": static)
    dataset/                 hourly discharge and pulse tables
    chuva_v2c/               rainfall per sub-catchment and acceptance summaries ("chuva": rainfall)
    chuva/grades/            daily CHIRPS and ERA5-Land series of the catchment ("grades": grids)
    forcantes/               forcing per sub-catchment ("forçantes": forcings)
    codigo/                  provenance code of the dataset ("código": code)
  jg_dados/                  data of the Jacaré-Guaçu, same layout (dataset_v2c3/, chuva/v2c3/)
  portao_JG/                 provenance code of the discharge checks and of the pulse study of the
                             Jacaré-Guaçu ("portão": gate)
  auditoria_final/           provenance code of the final audit of the datasets ("auditoria": audit)
  provenance_outputs/        small outputs of the provenance code cited in the article
  texto_2026-12/             generators of the tables and numbers of the article ("texto": text)
  figuras_resultados/        generator of Figures 4 to 7, S1 and S4 ("figuras": figures)
  figuras/                   Figures 1 and 2, Natural Earth layer, expected SHA-256 of the figures
  si_s7/                     temporal alignment of Section S7 and its outputs
```

`cv/MANIFEST_SHA256.tsv` gives the size and SHA-256 of every other file under `cv/`.

## Installation

Two Python environments and R, installed from the root of the repository with
[uv](https://docs.astral.sh/uv/); `environment/data_prep` only records the environment of the data
preparation and is not needed here.

Training (the trainer, the ABC and I0 runs, the GR4H input and output, the parameter counts and
Figure 3), with Python 3.13.10 and CUDA 12.4:

    uv sync --locked
    uv pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    # without a CUDA GPU: uv pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu

PyTorch is not listed in `pyproject.toml`, because the build depends on the CUDA setup. Install it
after `uv sync`, which removes the packages that are not in `uv.lock` (`uv run` keeps them). The
runs used torch 2.6.0+cu124.

Analysis (consolidation, statistics, tables and figures), with Python 3.14.1:

    uv sync --locked --project environment/analysis
    uv sync --locked --project environment/analysis --extra gis    # adds the packages of Figure 1

GR4H calibration: R 4.6.1 with airGR 1.7.8 (the session used is in `environment/r_session.txt`):

    Rscript -e "install.packages('remotes', repos = 'https://cloud.r-project.org'); remotes::install_version('airGR', version = '1.7.8', repos = 'https://cloud.r-project.org')"

The commands below run with the environment activated, as `python -B <script>`:

    .venv\Scripts\activate                              # training, Windows
    source .venv/bin/activate                           # training, Linux
    environment\analysis\.venv\Scripts\activate         # analysis, Windows
    source environment/analysis/.venv/bin/activate      # analysis, Linux

`-B` keeps Python from writing `__pycache__` folders into the repository. Do not add `-I`: it takes
the folder of the script out of `sys.path`, and `gerar_tabelas_si.py` and `numeros_si_reescrita.py`
import `si_comum.py` from their own folder.

## Which environment runs which script

| Environment | Scripts |
|---|---|
| training | in `cv/grade_cv_p1/`: `treinar_cv.py`, `executor.py`, `listas_portateis.py`, `abc/treinar_abc.py`, `i0/rodar_i0_portavel.py`, `gr4h/make_gr4h_input_cv.py`, `gr4h/finaliza_gr4h_cv.py`, `t2b_iuh.py`; in `cv/texto_2026-12/scripts/`: `conta_parametros.py`, `conta_param_abc.py`, `confere_tc_si.py`, `confere_pulsos_si.py`; Figure 3 (`cv/texto_2026-12/figuras_texto/fig_arquitetura_sim_pos_p2.py`) |
| analysis | in `cv/grade_cv_p1/`: `consolida_cv.py` and the check of the test T4 (`teste_t4.py`); in `cv/texto_2026-12/scripts/`: `gera_tabelas_artigo.py`, `descritivos_dados.py`, `confere_gr4h_si.py`, `ficha_numeros_reescrita.py`, `ficha_extra_reescrita.py`, `conta_listas_pos_p2.py`; the scripts of `cv/texto_2026-12/si_reescrita/`; `cv/figuras_resultados/gerar_figuras_cv.py`; `cv/figuras/scripts/fig2_serie_vazao.py` and, with the extra `gis`, `fig1_area_estudo.py`; `cv/si_s7/s7_alinhamento.py`; `cv/compare_outputs.py` |
| R | `cv/grade_cv_p1/gr4h/run_gr4h_airgr_cv.R` |
| either Python environment | `cv/grade_cv_p1/gr4h/resumo_gr4h_cv.py` (pandas only) |
| records only | the provenance code (`cv/preto_dados/codigo/`, `cv/jg_dados/codigo/`, `cv/portao_JG/`, `cv/auditoria_final/`); `cv/texto_2026-12/scripts/estaticos_jg.py`; in `cv/grade_cv_p1/`: the list generators `gerar_listas.py`, `abc/gerar_lista_abc.py` and `i0/gerar_lista_i0.py`, `conferir_testes.py` (checks of the tests T0b and T1), `conferir_t2.py` (check of the test T2, which reads the fold file from the path recorded in the configuration of the T1 run, a path of the original workstation) and `_21_train_referencia.py` (the trainer of an earlier study, kept as the reference of test T0) |

`listas_portateis.py`, `compare_outputs.py`, `gera_tabelas_artigo.py`, the two `ficha_*.py` and
`conta_listas_pos_p2.py` use only the standard library. The scripts in the last row are kept as they
ran, as records of how the data, the lists and the tests were made; they are not part of the
reproduction, several of them read files outside this package through absolute paths of the
authors' machine, and the list generators would overwrite the published lists.

## Reproducing the manuscript without training

The order of [cv/MANUSCRIPT_MAP.md](cv/MANUSCRIPT_MAP.md), from the root of the repository:

    # analysis environment
    cd cv/grade_cv_p1
    python -B consolida_cv.py --saida resultados_check          # optional check of the consolidation
    cd ../texto_2026-12
    python -B scripts/gera_tabelas_artigo.py                    # Tables 3 and 4
    python -B si_reescrita/gerar_tabelas_si.py                  # Tables S7, S8, S11 and S12
    python -B si_reescrita/numeros_si_reescrita.py              # numbers of the SI text
    python -B si_reescrita/gerar_figuras_si.py                  # Figures S2, S3 and S5
    python -B si_reescrita/numeros_recessao_fisica.py           # numbers of the SI text
    cd ../figuras_resultados
    python -B gerar_figuras_cv.py --json ../grade_cv_p1/resultados/numeros_artigo.json --runs ../grade_cv_p1/runs --saida figuras_finais --figuras cadeia,parametros,fdc,serie,abc,fisica
    cd ../..
    python -B cv/figuras/scripts/fig2_serie_vazao.py            # Figure 2
    python -B cv/figuras/scripts/fig1_area_estudo.py            # Figure 1 (extra gis, external layers)
    # training environment
    python -B cv/texto_2026-12/figuras_texto/fig_arquitetura_sim_pos_p2.py   # Figure 3

`gerar_figuras_cv.py` draws Figures 4 to 7, S1 and S4.

- The last three scripts of `si_reescrita` must run in this order: `gerar_figuras_si.py` reads the
  file written by `numeros_si_reescrita.py`, and `numeros_recessao_fisica.py` reads the file written
  by `gerar_figuras_si.py`. Out of order, they stop with FileNotFoundError.
- The table and figure generators read the shipped `cv/grade_cv_p1/resultados/numeros_artigo.json`,
  not the output of the consolidation check. `gera_tabelas_artigo.py` and `si_comum.py` stop if its
  SHA-256 is not `8338db0d4c2d4845f3ae52f01c9b2517680010d860b0d2917e7a273257738bb8`;
  `gerar_figuras_cv.py` compares the JSON and `painel_por_ano.csv` with
  `cv/grade_cv_p1/resultados/numeros_artigo.sha256` and lists any difference in its file
  `pendencias_figuras.txt`.
- Consolidation check: with the analysis environment as locked,
  `resultados_check/numeros_artigo.sha256` is expected to equal `resultados/numeros_artigo.sha256`.
  The JSON records the versions of Python, numpy, scipy and h5py under the key `ambiente`, so with
  other versions compare the two files by content with `cv/compare_outputs.py`, which leaves out
  the keys that change on every run (`gerado_em`, `script`, `script_sha256`, `fonte_ref`,
  `ambiente`, the GR4H calibration time and absolute paths). From the root:
  `python -B cv/compare_outputs.py --referencia cv/grade_cv_p1/resultados --teste cv/grade_cv_p1/resultados_check --arquivos numeros_artigo.json painel_por_ano.csv`
- The commands above write only to folders and file names listed in `.gitignore`. Other scripts
  rewrite tracked files in place, with the volatile keys above: `descritivos_dados.py`
  (`cv/texto_2026-12/numeros_dados.json`), `conta_parametros.py` (`numeros_parametros.json`),
  `confere_gr4h_si.py` (`numeros_si_gr4h.json`), `s7_alinhamento.py` (the three output files of
  `cv/si_s7/`), `t2b_iuh.py` (`cv/grade_cv_p1/resultados/t2b/`) and the GR4H chain, whose
  `resumo_gr4h_cv.py` also rewrites four lines of instructions in `RESUMO_GR4H.md` (see
  [Records](#records)). `git status` lists the rewritten files; compare them by content with `cv/compare_outputs.py` and an untouched
  copy of the repository.
- Figure 1 needs the layers listed in [cv/figuras/README.md](cv/figuras/README.md) and the variable
  `GDAL_PAM_ENABLED=NO` (Linux: `GDAL_PAM_ENABLED=NO python -B ...`; PowerShell:
  `$env:GDAL_PAM_ENABLED = "NO"` before the command). Figure 3 writes into `cv/figuras/saida/`,
  which its script does not create: run it after Figure 1 or 2.
- The figures are checked against those of the manuscript (see [Records](#records)).
- GR4H chain (Table S10), from `cv/grade_cv_p1/gr4h`, in series: `python -B make_gr4h_input_cv.py`
  (training environment); for each fold, `Rscript run_gr4h_airgr_cv.R entrada/<catchment>/fold_<year>.csv saida/<catchment>/fold_<year>`;
  `python -B finaliza_gr4h_cv.py`; optionally `python -B resumo_gr4h_cv.py`. Details in
  [cv/MANUSCRIPT_MAP.md](cv/MANUSCRIPT_MAP.md).
- `cv/texto_2026-12/scripts/descritivos_dados.py` also reads the Preto dataset of version 1.1.0,
  `data/dataset_58585000_telem.h5`, which is not in this version; it serves only the numbers that
  compare with the earlier version (`fontes.h5_P1_submetido` in `numeros_dados.json`). From a git
  clone: `git restore --source v1.1.0 -- data/dataset_58585000_telem.h5`. From the Zenodo archive,
  which has no git tags: take `data/dataset_58585000_telem.h5` from the archive of version 1.1.0
  ([10.5281/zenodo.23404030](https://doi.org/10.5281/zenodo.23404030)), save it at the same path
  (the folder `data/` is listed in `.gitignore`) and check its SHA-256,
  `e0024964f97a33a307dc9d051d9205bf6fccb7a42527f49eb03813648dec39bb`.
- `cv/grade_cv_p1/t2b_iuh.py` joins its paths with Windows separators and runs on Windows only.

## Retraining

New runs go to a new folder; the published runs in `cv/grade_cv_p1/runs/` are not overwritten. The
examples write to `cv/grade_cv_p1/runs_retreino/`, listed in `.gitignore`.

One run, from `cv/grade_cv_p1`, in the training environment:

    python -B treinar_cv.py --model lstm_duh_base_topmodel_peonly --seed 42 --data-path ../preto_dados/dataset_v2c/folds/fold_2021.h5 --output-dir runs_retreino/preto/fold_2021/LSTM_DUH_Topmodel_PeOnly/seed42 --lookback 240

This is the command that `executor.py` builds from a row of `listas/preto.json` or `listas/jg.json`
(`model_type`, `seed`, `data_path` and `lookback` of the row; `executor.py`, l. 136 to 144), with
the data path of this copy and a new output folder. The other arguments default to Table 2;
`--epochs 2` gives a short test. The Jacaré-Guaçu folds are
`../jg_dados/dataset_v2c3/folds/fold_<year>.h5`. The ABC runs use `abc/treinar_abc.py` with the same
arguments and `--model lstm`, `gru`, `transformer`, `mlp` or `dlinear` (batch 1024 by default). The
I0 test runs on the published checkpoints with
`python -B i0/rodar_i0_portavel.py --bacia preto --ano 2021 --seed 42 --saida i0/saida_clone`.
Exit codes: 0 when the run is complete, or when its `i0.json` already exists and `--refazer` is not
given; 1 on any other error; 2 when the gate fails (the evaluation of the trainer does not
reproduce the predictions of the checkpoint) or on a usage error; 3 when a proof or control of the
I0 fails; 4 when code, environment or data do not match; 5 when the checkpoint is incomplete.

Configurations, with the median wall-clock time and the median peak GPU memory of the published
runs. The memory is `vram_pico_mb` of `results.json`, the peak allocated by PyTorch, without the
CUDA context. The times were recorded while other runs could share the card (`paralelo` 2 in
`listas/preto.json` and 3 in `listas/jg.json`).

| Table 1 | `config` | `model_type` | Input | Preto: time, memory | Jacaré-Guaçu: time, memory |
|---|---|---|---|---|---|
| 1 | LSTM_Lumped_CalOnly | lstm_lumped_calonly | calendar only | 2.5 min, 1,501 MiB | 6.1 min, 1,514 MiB |
| 2 | LSTM_Lumped_RainOnly | lstm_lumped_rainonly | mean rainfall, no calendar | 3.6 min, 1,498 MiB | 8.2 min, 1,512 MiB |
| 3 | LSTM_Lumped | lstm_lumped_wmean | mean rainfall | 3.3 min, 1,503 MiB | 8.2 min, 1,517 MiB |
| 4 | LSTM | lstm | rainfall (n) | 3.3 min, 1,842 MiB | 6.9 min, 1,773 MiB |
| 5 | LSTM_DUH | lstm_duh_base | rainfall (n); Tc learnable | 11.7 min, 1,932 MiB | 62.0 min, 1,839 MiB |
| 6 | LSTM_DUH_Fixed | lstm_duh_base_fixed | rainfall (n); Tc fixed | 5.3 min, 1,845 MiB | 16.0 min, 1,774 MiB |
| 7 | LSTM_DUH_SCS | lstm_duh_base_scs | rainfall (n); SCS-CN | 22.9 min, 2,383 MiB | 94.0 min, 2,178 MiB |
| 8 | LSTM_DUH_SCS_PeOnly | lstm_duh_base_scs_peonly | Pe (n); SCS-CN | 20.0 min, 2,380 MiB | 92.5 min, 2,176 MiB |
| 9 | LSTM_DUH_Topmodel | lstm_duh_base_topmodel | rainfall (n); TOPMODEL | 50.5 min, 2,583 MiB | 179.7 min, 2,312 MiB |
| 10 | LSTM_DUH_Topmodel_PeOnly | lstm_duh_base_topmodel_peonly | Pe (n); TOPMODEL | 57.8 min, 2,581 MiB | 163.3 min, 2,310 MiB |
| 11 | LSTM_DUH_Topmodel_Baseflow | lstm_duh_base_topmodel_baseflow | rainfall (n) and state; TOPMODEL and Qb | 54.6 min, 2,394 MiB | not run |
| 12 | Phys_DUH_SCS | phys_duh_base_scs | no network; SCS-CN | 59.4 min, 1,247 MiB | not run |
| 13 | Phys_DUH_Topmodel | phys_duh_base_topmodel | no network; TOPMODEL | 152.7 min, 1,082 MiB | not run |
| C1 | LSTM_PET | lstm_pet | rainfall (n) and mean PET | 4.4 min, 1,845 MiB | 6.3 min, 1,774 MiB |
| C2 | LSTM_PETdist | lstm_petdist | rainfall (n) and PET (n) | 5.1 min, 2,349 MiB | 7.2 min, 2,110 MiB |
| C3 | LSTM_DUH_Topmodel_PeDist | lstm_duh_base_topmodel_pedist | rainfall (n) and Pe (n); TOPMODEL | 50.7 min, 3,002 MiB | 163.2 min, 2,584 MiB |
| 720 h | LSTM_L720 | lstm, `--lookback 720` | as LSTM | 4.7 min, 5,037 MiB | 12.6 min, 4,715 MiB |
| 720 h | LSTM_PETdist_L720 | lstm_petdist, `--lookback 720` | as LSTM_PETdist | 6.7 min, 6,551 MiB | 13.3 min, 5,721 MiB |
| ABC | ABC_lstm, ABC_gru, ABC_transformer | lstm, gru, transformer | mean rainfall and calendar | 2.0, 3.9 and 5.6 min; 2,252, 2,456 and 2,400 MiB | 10.0, 10.1 and 24.6 min; 2,254, 2,457 and 2,402 MiB |
| ABC | ABC_mlp, ABC_dlinear | mlp, dlinear | mean rainfall and calendar | 0.2 and 0.1 min; 80 and 78 MiB | 0.3 and 0.3 min; 82 and 80 MiB |

n is the number of sub-catchments; Pe is the effective precipitation of the generator. Every
configuration with an LSTM except rung 2 also receives the two calendar variables, and every one
with routing and an LSTM also receives the routed flow. Over all published runs, the median is
5.6 min and 2,252 MiB in the Preto and 11.0 min and 2,110 MiB in the Jacaré-Guaçu.

The whole grid, with the executor and portable lists, from `cv/grade_cv_p1`:

    python -B listas_portateis.py                    # writes listas/portateis/retreino_preto.json and retreino_jg.json
    python -B executor.py --lista listas/portateis/retreino_preto.json
    python -B executor.py --lista listas/portateis/retreino_jg.json

Run each executor command in its own process, with `CUDA_VISIBLE_DEVICES` set to the card of that
catchment on your machine (the published runs used the RTX 3000 Ada for the Preto and the RTX 2000
Ada for the Jacaré-Guaçu): the executor and the trainers it starts inherit that setting, and the
option `--placa` only names the card whose free memory the executor checks.

The portable lists keep the rows, seeds, configurations and windows of the published lists, point
`data_path` to the folds of this copy after checking their SHA-256 against `folds.json`, write to
`runs_retreino/` and run the I0 rows with the portable wrapper on the retrained checkpoints;
`--so <id>` keeps chosen rows and `--epocas N` shortens the training (see the header of
`listas_portateis.py`). The executor skips the runs that already have a valid `.done` marker. The
published lists themselves are not run again: they define the grid that the consolidation expects,
and the executor would append to their published logs.

Cards: the Preto runs used an NVIDIA RTX 3000 Ada Generation Laptop GPU and the Jacaré-Guaçu runs
an NVIDIA RTX 2000 Ada Generation (`gpu_name` of each `results.json`), with torch 2.6.0+cu124.
Section S8 of the Supplementary Information reports that, with code, data, seed and card fixed,
training is reproducible, and that it is not reproducible bit for bit across distinct hardware;
compare a retrained run with the published one only on the same card class. Without a CUDA GPU the
trainer falls back to the CPU (`treinar_cv.py`, l. 66), and the results are then not bit-identical
to the recorded runs.

## Data dictionary

[cv/DATA_DICTIONARY.md](cv/DATA_DICTIONARY.md) describes each type of data and result file, with an
English translation of the Portuguese names of keys, columns and attributes, and the unit and time
reference of each field. The fold files (`fold_<year>.h5`) have a group `ottobacia`, with the static
attributes of the sub-catchments, and the groups `train`, `val` and `test`. Each split holds the
whole hourly forcing grid (`precipitation`, `pet`, `timestamps`), the discharge of the split's years
only (`streamflow`, NaN elsewhere), the mask of those years (`split_mask`) and the pulse mask
(`pulse_mask`, zero everywhere in the Preto). Hours are in UTC, labelled at the start of the hour.
The file `folds.json` of each `folds/` folder gives the years of each split and the SHA-256 of each
fold file.

## Where each table, figure and number comes from

[cv/MANUSCRIPT_MAP.md](cv/MANUSCRIPT_MAP.md) links each table and figure of the article and of its
Supplementary Information to the script, environment, command and output behind it, and gives the
source of the values of the typed tables. [cv/NUMBERS_PROVENANCE.tsv](cv/NUMBERS_PROVENANCE.tsv)
gives, for each number quoted in the text, the file of this repository that holds it (or "not
redistributed", for the numbers from checks kept outside it) and, where available, the key or
column and the script behind it; the notes say where the numbers not redistributed come from and,
in rows marked "Divergence", where an archived calculation gives a different value. In
`numeros_artigo.json` the five contrasts of the main family are labelled C1 to C5; the article calls
them F1 to F5 and uses C1 to C3 for the information controls (see the map).

## Records

- The analysis plan (`cv/grade_cv_p1/ANALISE_PLANO.md`, in Portuguese) was saved on 2 December 2026
  at 19:33, before the first training run on the data of this study (19:35);
  `ANALISE_PLANO.sha256` holds its SHA-256 and the time it was recorded (19:33:54). Items 1 to 6 of
  `cv/grade_cv_p1/ANALISE_PLANO_ESCLARECIMENTOS.md` were saved at 20:32, after the first runs of the
  attribution experiment had started (20:29) and before any of them had finished (20:33), and were
  not changed afterwards. The header of that file gives 20:35 and states that runs had already
  finished, and `cv/grade_cv_p1/LEIA-ME_CONSOLIDA.md` also gives 20:35; these are approximations
  made when the files were written, and the times above come from the session record. The addenda
  carry the headers 3 December, 06:32, and 5 December, 14:05 and 14:15. The addendum of 3 December
  mentions one line with an NSE value displayed in the session before it was written; 19 such
  lines, of 15 Preto runs, had been displayed. That addendum fixed when cuts for machine time would
  be decided, from projections of machine time only, and no run was cut in the end.
- The clarifications of the analysis plan were drafted in AI-assisted sessions. The addendum of 3
  December, on the machine-time cut rule, records its approval by two AI models (Claude Opus and
  Claude Fable) under a standing rule set by the first author; the two addenda of 5 December are
  decisions of the first author, which replaced its deadline and restored the full grid. The first
  author is responsible for the protocol and its application.
- `cv/grade_cv_p1/resultados/numeros_artigo.json` records the SHA-256 of the plan (`plano.sha256`,
  1ac67e5e…) and of the clarifications (`plano.esclarecimentos.sha256`, 937d0b9a…), equal to those
  of the files in this package; the consolidation checks the plan before computing any number.
- On 5 December 2026, between 08:41 and 09:20, while the driver of the external RTX 2000 Ada card
  (the card of the Jacaré-Guaçu runs) was reporting repeated errors, 13 Jacaré-Guaçu runs of seed
  44 failed twice, with CUDA errors. Since the failures were attributed to the card and not to the
  runs, they were quarantined and repeated with seed 44 on the same card once the errors had
  stopped. This is a deviation from the failure rule of the analysis plan, which replaces a seed
  after two failures; `cv/grade_cv_p1/quarentena_egpu_2026-12-05/manifesto.json` lists the
  quarantined attempts.
- Three Jacaré-Guaçu runs of seed 43 failed twice and were replaced by seed 45 in both arms of the
  affected contrasts (see the study design); their folders keep the two failure markers and the
  `config.json`.
- Ten runs failed once and succeeded when repeated with the same seed: nine of the attribution chain
  and controls (two in the Preto, seven in the Jacaré-Guaçu) and one of the architecture sweep
  (`ABC_transformer`, Jacaré-Guaçu 2021, seed 42). Their `.falha_1` markers are kept in the run
  folders.
- The `gpu_name` column of the 105 I0 rows of `resultados/rodadas.csv`, and the same key of these
  runs in `extras_rodadas` of `numeros_artigo.json`, are empty; the card of each I0 run is recorded
  in its `i0.json` (`gpu_name`) and in its `treino.log`.
- The tests run before the grid (T0, T0b, the paired test and T1, in `cv/grade_cv_p1/runs_teste/`
  and `cv/grade_cv_p1/resultados/t0/`) are kept as records. They are not redone from this package:
  `conferir_testes.py`, which checked them, reads the grid of version 1.x through absolute paths
  (l. 24 and 39).
- Files cited in the records and not included, because they are working notes or lists with paths
  of the authors' machine: the execution diary `REGISTRO_EXECUCAO.md`, cited in the clarifications
  (l. 74 and 78); the design note `EXPERIMENTO_M3_pedist.md`, cited in the plan (l. 40); and
  `listas/cortadas.json`, the list of the 299 runs set aside under the cut rule of 3 December, all
  of which ran after the addenda of 5 December. `cv/texto_2026-12/scripts/conta_listas_pos_p2.py`
  prints the counts of the run lists and then stops with FileNotFoundError, because it also reads
  that file.
- The records keep the absolute paths of the machine where the study ran
  (`D:\Artigo_JOH\artigo_simulacao\nova_versao\...`, `D:\TTD_SCS_LSTM\...` and others), which contain
  no user name: for example, the `data_path` of each row of the published lists and of each
  `config.json`. The portable lists and the I0 wrapper map these paths to the copy of the
  repository.
- The model code is in three copies of the same code, each required by an entry point:
  `src/ttd_scs_lstm` (the package of `pyproject.toml`), `cv/grade_cv_p1/vendor/ttd_scs_lstm` (the
  trainer and the I0 put it first on `sys.path`, and the I0 refuses another origin) and
  `cv/modelo/origem/importados/ttd_scs_lstm` (checked by `p1nv` against `cv/modelo/ORIGEM.md`). The
  two copies under `cv/` keep the bytes with which they ran.
- Fifteen scripts differ from those that produced the results only in fixed paths, made relative to
  the repository; commit `5f5733e` of this repository holds these edits, and
  [CHANGELOG.md](CHANGELOG.md) lists the files. Two more files entered the repository already
  edited, because their original text named a user folder: `cv/grade_cv_p1/gr4h/resumo_gr4h_cv.py`,
  whose instructions for `RESUMO_GR4H.md` give paths relative to the repository and take the path of
  Rscript from the variable `RSCRIPT` (default `Rscript`, read with a new `import os`), and
  `cv/grade_cv_p1/gr4h/RESUMO_GR4H.md`, in which only the path of Rscript was replaced by
  `<RSCRIPT>`. Run again, `resumo_gr4h_cv.py` writes these instructions with relative paths, so four
  lines of `RESUMO_GR4H.md` change.
- The reference for the figures is the manuscript: `cv/figuras/expected_sha256.tsv` gives the
  SHA-256 of its 24 figure files (PNG and PDF of Figures 1 to 7 and S1 to S5). The PDF files embed
  their creation date and list their fonts in the order of the paths of the font files, which for
  Figures 3 to 7, S3 and S4 depends on the folder where the environment is installed: compare the
  PNG or the rendered page (notes in that file). The generators ask for Times New Roman and fall
  back to DejaVu Serif, which changes bytes and appearance. The working sheets of the numbers (`FICHA_*.md`) and the
  working outputs of the Supplementary Information are not included; the scripts that write them
  are, and their outputs are listed in `.gitignore`.

## Provenance of the datasets

[cv/PROVENANCE.md](cv/PROVENANCE.md) describes how each dataset was built: the code in
`cv/preto_dados/codigo/`, `cv/jg_dados/codigo/`, `cv/portao_JG/` and `cv/auditoria_final/`, its
inputs and the order of the steps, and the rules applied to the data, in place of the Portuguese
working notes of the data folders. The code is kept as it ran, except that personal paths and the
identifier of the Earth Engine cloud project are replaced by the markers listed in
`cv/PROVENANCE_REDACTIONS.tsv`; it reads raw inputs that are not in the package and does not run
from it. The small outputs of this code that the article cites are in `cv/provenance_outputs/`.

## Licences

Code (`src/` and the `.py` and `.R` files under `cv/`): MIT ([LICENSE](LICENSE)). The other files
under `cv/` (data, model weights, predictions, results, records, the analysis plan and the
documentation): CC BY 4.0, with the third-party attributions listed in
[LICENSE-DATA.md](LICENSE-DATA.md) (ANA; SP Águas; Copernicus ERA5-Land; NASA IMERG; CHIRPS;
TerraClimate and MOD16; ANADEM and Copernicus WorldDEM-30; MapBiomas; ANEEL and SNISB; Natural
Earth). Two exceptions: the Natural Earth layer is in the public domain, and no MSWEP series is
redistributed; the annual and June-to-September MSWEP totals of the acceptance summaries remain
under the GloH2O terms.

## Citation

Cite the version you used with its version DOI, shown on its Zenodo page, or the concept DOI, which
covers all versions and resolves to the latest one:

> Azevedo, V., Oliveira, P. T. S., & Fagundes, H. O. (2026). DUH-SCS-TOPMODEL-LSTM (Continuous
> Simulation): a differentiable hybrid rainfall-runoff model for hourly continuous streamflow
> simulation [Software]. Zenodo. https://doi.org/10.5281/zenodo.21016682

and the article once published. Machine-readable metadata: [CITATION.cff](CITATION.cff).

## Previous versions

Versions 1.0.0 and 1.1.0 accompany an earlier, single-catchment version of the study (the Preto
River with 245 sub-catchments, a single split and 10 seeds). Their data, outputs and scripts are
no longer in the main branch: version 1.1.0 remains at
[10.5281/zenodo.23404030](https://doi.org/10.5281/zenodo.23404030) and in the git tag `v1.1.0`, and
version 1.0.0 at [10.5281/zenodo.21016683](https://doi.org/10.5281/zenodo.21016683). Version 2.0.0
corrects two errors of those versions, described in [CHANGELOG.md](CHANGELOG.md): the hourly
discharge of gauge 58585000 was in local time although labelled UTC, and the slope used in the
topographic wetness index was in percent and read as degrees.

## Use of generative AI

During this work, the first author used the following generative AI tools. Claude Code
(Anthropic), a command-line interface, was used with the models Claude Opus 5.5, Claude Sonnet 5.5
and Claude Fable 5.2 in the current version of the study (November and December 2026), and with
models whose versions were not recorded in its earlier stages (until October 2026), to write, run
and test the data-processing, model, training and analysis code, to draft and edit the English
text, to translate drafts between Portuguese and English, to check the bibliographic metadata of
the references against Crossref records and, in separate sessions, to review the protocol, the data
rules, the code and the numbers. Codex (OpenAI), also a command-line interface, was used with the
models GPT-6 Astra, GPT-6.2 Astra, GPT-6.1 Sol and GPT-6.2 Sol in the current version, for read-only
reviews of the plans, the code, the text and its Portuguese translation, and, with models whose
versions were not recorded, in the earlier stages, to assist with code, translation, language
editing and consistency checks of the text. Claude Science (Anthropic; version not recorded) was
used for an adversarial review of an earlier draft, and LeapSpace (Elsevier; version not recorded)
to support the literature search. The datasets used here result from scripts applied to the source
records; no data value was produced by a generative model. The LSTM and the other neural networks
trained in this study are predictive models that constitute its method, described in the Methods
of the article. The first author tested all code. Comments in the code that name a tool record its
use, not authorship. The authors take full responsibility for the content of this repository; the
AI tools are not authors. This summary follows the declaration of generative AI use in the article.
In addition, Claude Code, with Claude Opus 5.5, assembled version 2.0.0 of this repository from the
files of the study and drafted its documentation.
