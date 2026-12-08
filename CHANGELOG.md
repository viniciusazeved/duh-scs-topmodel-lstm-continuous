# Changelog

## v2.0.0 (2026-12-10): two catchments, calendar-year cross-validation

Version 2.0.0 accompanies the revised article and replaces the experiment of versions 1.x; the
numbers of the two versions are not comparable. Version 1.1.0 remains citable at
doi:10.5281/zenodo.23404030 and in the git tag `v1.1.0`.

### Changed (breaking)

- Design: calendar-year cross-validation, one held-out test year per fold (test years: Preto 2021
  to 2025; Jacaré-Guaçu 2017 to 2023), three seeds (42, 43 and 44) per configuration and test year,
  instead of a single split with 10 seeds. Exceptions: the purely physical TOPMODEL baseline (Preto
  only) and the Jacaré-Guaçu PeDist control were trained with one seed; seed 45 replaced, in both
  arms of the affected contrasts, three Jacaré-Guaçu runs of seed 43 that failed twice.
- Preto data rebuilt: 182 sub-catchments (245 in versions 1.x), discharge in UTC, topographic
  wetness index from ANADEM-derived rasters with slope in degrees, new rainfall forcing.
- Entry points: `cv/grade_cv_p1/treinar_cv.py`, `executor.py` and `consolida_cv.py` replace
  `scripts/train.py`, `scripts/run_sim.py`, `scripts/run_all.sh` and `scripts/consolida_sim.py`.

### Added

- Jacaré-Guaçu catchment (gauge 62776800; 2,432 km²; 137 sub-catchments).
- The 12 fold datasets with their SHA-256 (`folds.json`), per-sub-catchment static data, gauge
  discharge and hydropower-pulse masks, per-sub-catchment rainfall and forcing, daily CHIRPS and
  ERA5-Land series per catchment and the summaries of the rainfall acceptance tests and rules.
- Data dictionary (`cv/DATA_DICTIONARY.md`), a map from each table, figure and number of the
  article to its script and output (`cv/MANUSCRIPT_MAP.md`, `cv/NUMBERS_PROVENANCE.tsv`) and the
  expected SHA-256 of the figures (`cv/figuras/expected_sha256.tsv`).
- Predictions, records and weights of the 747 completed training runs of the attribution chain,
  the controls, the 720 h window and the architecture sweep; inference-only I0 runs; GR4H
  calibrations per fold.
- The analysis plan and its SHA-256, checked by the consolidation before any number is computed.
- Generators of the tables, numbers and figures of the article and of the Supplementary Information.
- Analysis environment (`environment/analysis`) and the R session of the GR4H calibration
  (`environment/r_session.txt`).
- Provenance code of the datasets, as it ran, with personal paths and the Earth Engine project
  identifier replaced by the markers listed in `cv/PROVENANCE_REDACTIONS.tsv`; its description in
  `cv/PROVENANCE.md`; its small outputs cited in the article (`cv/provenance_outputs/`).
- Portable retraining lists (`cv/grade_cv_p1/listas_portateis.py`), a wrapper that runs the I0
  test from any copy of the repository (`cv/grade_cv_p1/i0/rodar_i0_portavel.py`), a comparer of
  outputs by content (`cv/compare_outputs.py`) and the per-file SHA-256 of `cv/`
  (`cv/MANIFEST_SHA256.tsv`).

### Records

- On 5 December 2026, between 08:41 and 09:20, while the driver of the external RTX 2000 Ada card
  (the card of the Jacaré-Guaçu runs) was reporting repeated errors, 13 Jacaré-Guaçu runs of seed
  44 failed twice, with CUDA errors. Since the failures were attributed to the card and not to the
  runs, they were quarantined and repeated with seed 44 on the same card once the errors had
  stopped. This is a deviation from the failure rule of the analysis plan, which replaces a seed
  after two failures; `cv/grade_cv_p1/quarentena_egpu_2026-12-05/manifesto.json` lists the
  quarantined attempts.
- Ten runs failed once and succeeded when repeated with the same seed: nine of the attribution
  chain and controls (two in the Preto, seven in the Jacaré-Guaçu) and one of the architecture
  sweep (`ABC_transformer`, Jacaré-Guaçu 2021, seed 42).
- The `gpu_name` column of the 105 I0 rows of `cv/grade_cv_p1/resultados/rodadas.csv`, and the
  same key of these runs in `extras_rodadas` of `numeros_artigo.json`, are empty; the card of each
  I0 run is recorded in its `i0.json` and in its `treino.log`.
- The analysis plan (`cv/grade_cv_p1/ANALISE_PLANO.md`, in Portuguese) was saved on 2 December 2026
  at 19:33, before the first training run on the data of this study (19:35). Items 1 to 6 of
  `cv/grade_cv_p1/ANALISE_PLANO_ESCLARECIMENTOS.md` were saved at 20:32, after the first runs of
  the attribution experiment had started (20:29) and before any of them had finished (20:33), and
  were not changed afterwards. The header of that file gives 20:35 and states that runs had
  already finished, and `cv/grade_cv_p1/LEIA-ME_CONSOLIDA.md` also gives 20:35; these are
  approximations made when the files were written, and the times above come from the session
  record. The addendum of 3 December mentions one line with an NSE value displayed in the session
  before it was written; 19 such lines, of 15 Preto runs, had been displayed. That addendum fixed
  when cuts for machine time would be decided, from projections of machine time only, and no run
  was cut in the end.
- The clarifications of the analysis plan were drafted in AI-assisted sessions. The addendum of 3
  December, on the machine-time cut rule, records its approval by two AI models (Claude Opus and
  Claude Fable) under a standing rule set by the first author; the two addenda of 5 December are
  decisions of the first author, which replaced its deadline and restored the full grid. The first
  author is responsible for the protocol and its application.

### Removed

- `data/`, `outputs/` and `scripts/` of versions 1.x (kept in the tag `v1.1.0`).
- The link to the package of the forecasting study, which uses the data of versions 1.x.

### Unchanged

- `src/ttd_scs_lstm` and the pinned dependencies of the training environment (`pyproject.toml`,
  `uv.lock`); `.python-version` now gives 3.13.10, the Python version that ran the grid.

### Path-only edits

- The following files differ from those that produced the results only in fixed paths, made
  relative to the repository (commit `5f5733e`): `cv/grade_cv_p1/t2b_iuh.py`,
  `cv/texto_2026-12/scripts/descritivos_dados.py`, `cv/texto_2026-12/scripts/conta_parametros.py`,
  `cv/texto_2026-12/scripts/conta_listas_pos_p2.py`, `cv/texto_2026-12/scripts/confere_tc_si.py`,
  `cv/texto_2026-12/scripts/confere_pulsos_si.py`, `cv/texto_2026-12/si_reescrita/si_comum.py`,
  `cv/texto_2026-12/si_reescrita/numeros_recessao_fisica.py`,
  `cv/texto_2026-12/si_reescrita/gerar_figuras_si.py`,
  `cv/texto_2026-12/si_reescrita/_abc_por_ano.py`,
  `cv/texto_2026-12/figuras_texto/fig_arquitetura_sim_pos_p2.py`,
  `cv/figuras_resultados/gerar_figuras_cv.py`, `cv/figuras/scripts/fig1_area_estudo.py`,
  `cv/figuras/scripts/fig2_serie_vazao.py` and `cv/si_s7/s7_alinhamento.py`. In
  `confere_tc_si.py` and `confere_pulsos_si.py` the path of the Python interpreter in the usage line
  of the docstring also changed, although the message of that commit says that comments are
  unchanged.
- Two more files were committed already edited, so that no personal path enters the git history:
  `cv/grade_cv_p1/gr4h/resumo_gr4h_cv.py`, whose instructions for `RESUMO_GR4H.md` give paths
  relative to the repository and take the path of Rscript from the variable `RSCRIPT` (default
  `Rscript`, with a new `import os`), and `cv/grade_cv_p1/gr4h/RESUMO_GR4H.md`, in which only the
  path of Rscript was replaced by `<RSCRIPT>`.

### Correction to versions 1.0.0 and 1.1.0

- In versions 1.0.0 and 1.1.0, the hourly discharge of gauge 58585000 is in local time (UTC-3)
  although labelled UTC, and the slope used in the topographic wetness index was in percent and
  read as degrees. Version 2.0.0 corrects both.

## v1.1.0 (2026-10-15): version of the manuscript submitted to the Journal of Hydrology

The manuscript "Understanding the role of physics in differentiable hydrological models for hourly
streamflow prediction" was submitted to the Journal of Hydrology on 13 October 2026.

### Added

- Model weights (`best_model.pt`) of the 172 completed runs. Version 1.0.0 stated that they were
  archived on Zenodo, which was not the case.
- Processed per-sub-catchment MERGE, ERA5-Land and IMERG datasets used in the rainfall-product
  sweep; rain-gauge metadata and hourly series; catchment and sub-catchment geometry.
- Analysis scripts for the tables, tests and statistics of the manuscript and of the Supplementary
  Information (`scripts/analysis/`): Table 3 and Table S3, seed-paired Wilcoxon contrasts with the
  tails reported in the text, Brown-Forsythe and bootstrap spread tests, FLV and Yilmaz signatures,
  learned-parameter summaries, test-period diagnostics and the validation panel of Table S4.
- GR4H benchmark (R, airGR), the script that rebuilds its input from the h5, and its evaluation on
  the common 6,323-hour mask.
- Figure generators of the submitted version and their inputs (`scripts/figures/`, `data/gis/`).
- Provenance of the processed datasets (`scripts/data_prep/`, with a README).
- Training logs of the grid and the launcher used (150 epochs, patience 25); frozen environment.
- `scripts/run_all.sh`, which trains every configuration with the protocol of the manuscript.
- `LICENSE-DATA.md` (CC BY 4.0 for data and weights, with third-party attributions) and
  `.zenodo.json`.

### Changed

- `README.md` and `CITATION.cff`: title and status of the manuscript, concept DOI, table and figure
  numbers of the submitted version, metrics with two decimals as in the manuscript, run commands
  (150 epochs and patience 25 instead of 100 and 20), dataset description.
- Runners: defaults set to the protocol of the manuscript; new `--out` option; the smoke test writes
  to `outputs/smoke` and no longer overwrites shipped results.
- `scripts/abc/lumped_lstm.py`: the default data folder is `data/`, and its docstring gives the
  commands of Tables S5 and S6 (batch 512, checked by rerunning seed 0 on the GPUs of the logs).
- Figure and analysis scripts use paths relative to the repository.
- `pyproject.toml`: direct and indirect dependencies pinned to the versions of the environment that
  ran the grid (Python 3.12 or later; optional `gis` extra for Figures 1 and S2); `uv.lock`
  regenerated.

### Unchanged

- Model code (`src/`), `scripts/train.py`, the processed telemetric dataset, the TWI file and all
  per-run results of v1.0.0.
