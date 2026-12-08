# Data dictionary of `cv/`

This document describes the data and result files under `cv/` in release v2.0.0. For each type of file it
gives the location, an English translation of the Portuguese names of keys, columns and attributes, and the
type, unit and time reference of each field. Companion documents:

- `cv/PROVENANCE.md`: which code produced each file, from which inputs and in which order;
- `cv/MANUSCRIPT_MAP.md`: the script, environment, command and output behind each table and figure of the
  manuscript;
- `cv/NUMBERS_PROVENANCE.tsv`: the file, key or column and script behind each number quoted in the text;
- `cv/MANIFEST_SHA256.tsv`: size and SHA-256 of every other file under `cv/` (paths relative to `cv/`).

How to read this dictionary:

- The files are distributed byte for byte as the runs wrote or read them. Names, attribute texts and internal
  notes are in Portuguese and were not edited after the runs; this document translates them.
- A unit is given only where the code or a stored attribute fixes it. Elsewhere the entry says "as recorded".
- Section, table and figure numbers (Section 2.3, Table S5, Figure S5) refer to the manuscript that cites this
  release and to its Supplementary Information, whose sections are cited as S2, S7 and so on. Sections of this
  dictionary are cited with the sign § (§5.6).
- "Version 1.x" means releases v1.0.0 and v1.1.0 of this study. The stored texts call it "P1".
- The catchments appear as `preto` (Rio Preto at Manuel Duarte, ANA gauge 58585000; 182 sub-catchments,
  3,117.13 km², metric reference EPSG 31983) and `jg` (Jacaré-Guaçu at Gavião Peixoto, ANA gauge 62776800;
  137 sub-catchments, 2,431.65 km², EPSG 31982) in folder names and keys, and by the gauge code in file names.

## 1. Conventions

### 1.1 Time reference

| Item | Convention |
|---|---|
| Hourly grid | UTC, labelled at the start of the hour, step 3600 s. Preto: 2020-01-01 00:00 to 2025-12-31 23:00 (52,608 h). Jacaré-Guaçu: 2016-01-01 00:00 to 2025-12-31 23:00 (87,672 h). The folds, the bases, the rainfall and forcing files and the discharge and pulse tables share this grid. |
| Integer timestamps | int64, seconds since 1970-01-01 00:00 UTC (`timestamps`, `timestamp_s`, `target_ts`, `dias_convencionais`). |
| Discharge | 15 min readings of ANA, stamped in fixed UTC-3 and converted to UTC; each hourly value is the mean of the finite readings within the UTC hour (Section 2.2 and S7). Version 1.x stored the Preto discharge in local time labelled as UTC: the value of this release at t + 3 h equals the version 1.x value at t (attribute `convencao_vazao`). |
| Conventional rain day | The conventional gauges are read at 07:00 local time. The day labelled D (00:00 UTC of D in `dias_convencionais`) covers D-1 10:00 UTC to D 10:00 UTC, that is 07:00 to 07:00 local time, labelled by the reading date. |
| Daily gridded products | ERA5-Land and the PET of the forcing files use the UTC day; CHIRPS uses its product day. |
| Test year | The calendar year in UTC. |

Local time (UTC-3) appears only in fields that record when a file or run was written. They play no role in the
data:

| Field | Where | Format |
|---|---|---|
| `created` | root attribute of the folds and bases | `YYYY-MM-DD HH:MM:SS -0300` |
| `created` | root attribute of the rainfall files | ISO 8601 without offset (local time) |
| `criado` | root attribute of the statics and forcing files | ISO 8601 with `-03:00` (statics); `YYYY-MM-DD HH:MM:SS -0300` (forcings) |
| `quando` | `.done`, `.falha_k`, quarantine manifest (also its `janela`) | ISO 8601 with `-03:00` |
| `timestamp` | `config.json` | `YYYYMMDD_HHMMSS`, local time, no offset |
| `ambiente.inicio`, `ambiente.fim` | `i0.json` | ISO 8601 without offset (local time) |
| first line | `MANIFESTO.tsv` | `-0300` |
| line prefix | `_executor_*.log` (ISO 8601 with `-03:00`); I0 `treino.log` (`[HH:MM:SS]`) | |
| `hora` | `runs_teste/par/vram_amostras.csv` | `HH:MM:SS`, local time, no date |

### 1.2 Units

Units come from three places: the stored attributes (`descricao` of `precipitation` and `precipitation_v1`,
mm/h; `unidade` of `pet` and `imerg`, mm/h), the names of fields (`_m3s`, `_km2`, `_h`, `_mm`, `_s`) and the
code that wrote them. The fold files have no unit attributes; their units follow from the input files, which
they copy bit for bit (§5).

### 1.3 File formats

- HDF5: written with h5py; open read-only (`h5py.File(path, "r")`). Several text attributes hold JSON
  (`fontes`, `qc_params`, `status_gee`, `c2_corrigidos_codigo_ano_k`, `c3_retirados_codigo_dia_mm`,
  `fonte_por_coluna`, `regra_sha256_cadeia`).
- CSV: comma separator, header in the first row, dot as decimal mark; an empty field is a missing value;
  booleans are `True` and `False`. Where the first header field is empty, the first column holds the row
  label (year or date) written by pandas.
- JSON: written by Python. `results.json` holds the bare token `NaN` where a metric is undefined; Python's
  `json` module reads it, strict parsers reject it.
- Encoding: UTF-8 without byte-order mark. Exception: the four `treino.log` files under
  `grade_cv_p1/runs_teste/` contain two bytes in Windows-1252 (the letter á); the rest of each is ASCII.
  Line ends are CRLF or LF, depending on the writer.
- NumPy `.npz`: plain arrays; they load with `allow_pickle=False`. `best_model.pt`: PyTorch state dict.
- Paths inside files: several attributes and keys hold absolute paths of the machine where the files were
  assembled or the runs executed (`base`, `plano` and `fontes` of the folds and bases; `criterios` of the
  statics and rainfall files, `criterios_etapa3`, `criterios_v2c` and `regra` of the rainfall files; `origem`
  in `folds.json`; `data_path` in the lists; `data_path` and `saida` in `.done`; `data_path` and `pacote` in
  `config.json`; several keys of `i0.json`; the I0 logs and the executor logs). They are kept as written. The
  file meant is the one with the same name under `cv/`; where a SHA-256 is stored next to the path (`fontes`,
  `folds.json`, `fold_sha256` of `.done`), it identifies the file. The `criterios` attribute of the forcing
  files holds a file name and its SHA-256, without a path.

### 1.4 Referenced but not distributed

| Item | Referenced by | Note |
|---|---|---|
| Criteria and rule documents of the assembly (`CRITERIOS_ETAPA1.md` to `CRITERIOS_ETAPA4.md`, `CRITERIOS_V2C_P.md`, `CRITERIOS_V2C.md`, `CRITERIOS_V2C3.md`, `REGRA_FONTE_E_C2_CHUVA.md`) | attributes `plano`, `criterios*`, `precip_criterios_sha256`, `regra*` | Working notes in Portuguese; the SHA-256 values identify the version used. The rules are described in Supplement S2 and `cv/PROVENANCE.md`. |
| Folder notes and reports (`LEIA-ME.md`, `relatorio_*.json`) | `MANIFESTO.tsv` of the dataset folders | Working notes in Portuguese. |
| 15 min discharge file of ANA for 58585000 | `fontes`, key `csv_vazao_15min` (Preto folds and base) | Raw data of ANA. |
| `estado_i0.npz` | `i0.json`, key `arquivos` | States of the I0 continuous pass; no script reads it. |
| `treino.log` of the grid runs and `treino_falha{k}.log` | none | Redundant with `results.json`. The 35 I0 logs and the 4 test-run logs are distributed. |
| Inputs of the GR4H calibration (`gr4h/entrada/`) | `run_gr4h_airgr_cv.R` | Regenerated by `gr4h/make_gr4h_input_cv.py`. |
| Files of the 13 attempts set aside on 5 December 2026 | quarantine manifest | Listed there by name, size and SHA-256 (§15.7). |
| TWI archive of version 1.x (SHA-256 prefix d2082522) and the ANADEM rasters conditioned by the CABra-H chain | `pendencias` (Jacaré-Guaçu), `twi_source`, `description` | CABra-H is the label of the processing chain that conditioned the ANADEM rasters (500 m buffer around the catchment, depression filling, D8 flow directions; Section 2.4). |
| Jacaré-Guaçu forcings `s1`, `s2`, `s2c3`, `V2 degrau 1`, `V2 etapa 3`, `V2c` and the Preto `V2_P` | `precip_fonte`, rows of the acceptance and support tables | Earlier or sensitivity versions of the forcing; no cross-validation run used them. |

## 2. Glossary of Portuguese words

| Portuguese | English |
|---|---|
| `ano`, `anos` | year, years |
| `anos_vazao` | years in which the split has discharge |
| `bacia` | catchment |
| `base` | base file: one chronological split, kept for the keys of version 1.x (§7) |
| `braço` | arm (of the I0 experiment) |
| `camada` | grid layer, a batch of runs in the lists (§4) |
| `cobacia` | Otto-Pfafstetter code of a sub-catchment |
| `cobertura` | coverage |
| `conferencia`, `conferencias` | check, checks |
| `conjunto` | ensemble: the mean of the seed predictions of a configuration |
| `contraste` | contrast, A minus B (§3) |
| `convencional`, `convencionais` | conventional rain gauge(s): daily totals read at 07:00 local time |
| `criterios` | criteria document of an assembly stage |
| `decisivo` | decisive: in `periodo`, a year whose acceptance tests count; in `A3_decisivo`, the year that decides test A3 (2024 in the Preto) |
| `defeito` | defect |
| `degrau` | step (an earlier rainfall version of the Jacaré-Guaçu) |
| `dentro` | inside the catchment |
| `deslocado` | shifted (day test of the third rule, Supplement S2) |
| `efeito` | effect: mean over paired seeds of A minus B |
| `emenda` | amendment of the rule document, named by its time ("emenda das 04:11") |
| `estado` | status |
| `estaticos` | static attributes |
| `etapa` | assembly stage: 1 statics, 2 forcings, 3 rainfall, 4 dataset |
| `falha`, `falhou` | failure, failed |
| `fonte`, `fontes` | source, input files |
| `forcante` | forcing |
| `fuso` | time zone |
| `grade` | time grid; in `n_grades` and `mediana_grades`, gridded rainfall products |
| `indefinido` | undefined (day test) |
| `inicio`, `fim` | start, end |
| `janela` | window: of the model input (240 or 720 h); in `marcacoes_qc`, the quality-control window; in the quarantine manifest, a time interval |
| `lead-in (so relato)` | warm-up year, reported only |
| `leitura` | reading of a gauge; in the results, the verdict of a contrast |
| `limite` | limit |
| `mascara` | mask |
| `media`, `mediana` | mean, median |
| `metrica` | metric |
| `motivo` | reason |
| `nivel` | level (I0 arm) |
| `nome` | name |
| `ottobacia` | sub-catchment (Otto-coded unit) |
| `padrao` | hourly pattern of the daily volume; in the I0, the default arm |
| `passa`, `passa_do_limite` | passes the test; exceeds the limit |
| `passada` | pass (of the merging of pieces, or the continuous run of the I0) |
| `peca` | piece of a sub-catchment before merging |
| `pendencias` | items open when a file was assembled (§5.6) |
| `periodo` | period |
| `posto`, `posto-ano` | rain gauge, gauge-year |
| `precip_fonte` | source and rules of the rainfall forcing |
| `provisorio` | provisional; `False` in every distributed table |
| `pulso`, `vale` | pulse (upward excursion of a regulation release), dip (downward excursion) |
| `quando` | when |
| `rede` | gauge network |
| `regra` | rule |
| `reposicao`, `reposta_por` | replacement of a seed, replaced by |
| `rodada` | run |
| `segundos` | seconds |
| `semente` | seed |
| `sem_posto` | without a gauge: an hour with no telemetric gauge reporting; for the `padrao_v2` codes 4 and 5, a day with such an hour |
| `sem teste` | not tested |
| `sintese` | synthesis across the two catchments |
| `split` | training, validation or test part of a fold (`train`, `val`, `test`) |
| `sustentacao` | support share of the day-alignment check (Supplement S2, paragraph after Table S5) |
| `telemetrico` | telemetric (hourly) rain gauge |
| `teste do dia` | day test (lag test of the third rule) |
| `transportado` | carried (I0 arm) |
| `treino`, `validacao`, `teste` | training, validation, test |
| `uniforme` | uniform (hourly distribution) |
| `unidade` | sub-catchment unit after merging |
| `vazao` | discharge |
| `versao` | version label |

Names of rainfall forcings: V1 is the hourly inverse-distance field of the telemetric gauges after quality
control; V2 is the forcing of the study, the daily conventional volume distributed by the V1, IMERG or uniform
pattern (Section 2.3). V2c3 (Jacaré-Guaçu) and V2c_P (Preto) are the final V2 of each catchment, after the
four rules of Supplement S2; they are the rainfall of every fold. Other names (V2_P, V2c, V2 degrau 1, V2 etapa
3, s1, s2, s2c3) are earlier or sensitivity versions kept as record. P0 is the analysis plan,
`grade_cv_p1/ANALISE_PLANO.md`, recorded on 2 December 2026 before any training on these data, with its SHA-256
kept beside it (it was not registered externally); "P0 n" cites its item n. T0, T2b and T3 are checks of the grid (§18.6);
T0b, T1 and the paired test are test runs made before the grid (§15.8).

## 3. Labels and their correspondence

The same letters are used for different things in the manuscript and in the files.

| Label | Where it appears | Meaning |
|---|---|---|
| C1 to C5 | `numeros_artigo.json` (`holm_familia_nse`, `leituras_familia`, `reposicoes`, `contrastes`); column `contraste` of `efeitos_por_ano.csv` and `familia_principal.csv` | The five contrasts of the main family. In the manuscript they are F1 to F5 (Table 4, Section 4.3), in the same order: C1 is F1, C2 is F2, C3 is F3, C4 is F4, C5 is F5. |
| C1, C2, C3 | manuscript (Table 1) and `cv/texto_2026-12/si_reescrita/si_comum.py` (line 33) | The three information controls: C1 `LSTM_PET`, C2 `LSTM_PETdist`, C3 `LSTM_DUH_Topmodel_PeDist`. They are configurations, not contrasts. |
| D1 to D4, PD1, PD2 | files and manuscript | The same contrasts in both (§3.1). |
| G1 to G3, R1, R2, E2, J1, J2 | `numeros_artigo.json`, `efeitos_por_ano.csv`, `familia_principal.csv` | Descriptive contrasts (§3.1). Unrelated to the defects G1 to G7 of Table S6 and to the quality-control rules R0 to R4 of Table S3. |
| R0 to R4 | column `regra` of `marcacoes_qc*.csv`; keys `cap` and `r1_*` to `r4_*` of `qc_params`; attribute `postos_fora_r4` | Quality-control rules of the telemetric gauges (Table S3); R0 is the cap of 305 mm/h (`cap`, `cap_mm_h`). |
| C1, C2, C3 and "item 1" | rainfall attributes (`descricao`, `fonte_item1`, `rede_do_qc`, `rede_do_volume`), `precip_fonte`, `c2_corrigidos*.csv`, `c3_retirados*.csv` | The rules for the conventional gauges (Supplement S2): C1 is the first rule (series not read at 07:00 removed), "item 1" of the rule document is the second rule (gauges of the São Paulo water agency read from its own database), C2 the third rule (one-day shift corrected when the two lag tests agree) and C3 the fourth rule (isolated daily values above 100 mm removed; Table S4). |
| A1 to A4 | acceptance tables (§14) | Acceptance tests of the forcing (Supplement S2, Table S5). |
| I0_padrao, I0_nivel, I0_transportado | results tables | The three arms of the I0 experiment (§16). |

### 3.1 Contrasts

The effect of a contrast is the metric of A minus the metric of B, averaged over the seeds paired within each
catchment and test year. For the `abs_*` metrics a negative effect favours A. Holm's correction is applied only
to the NSE synthesis of C1 to C5 (`holm_familia_nse`, column `p_holm`).

| Group (`tipo`) | ID in the files | In the text | A | B | Note |
|---|---|---|---|---|---|
| `familia` | C1 | F1 | LSTM_DUH_Topmodel_PeOnly | LSTM | |
| `familia` | C2 | F2 | LSTM_DUH_Topmodel | LSTM | |
| `familia` | C3 | F3 | LSTM_DUH_SCS | LSTM | |
| `familia` | C4 | F4 | LSTM_DUH_SCS_PeOnly | LSTM_DUH_SCS | |
| `familia` | C5 | F5 | LSTM_DUH_Topmodel_PeOnly | LSTM_PETdist | |
| `descritivo_com_p` | D1 | D1 | LSTM_DUH_Topmodel_PeOnly | LSTM_DUH_SCS_PeOnly | |
| `descritivo_com_p` | D2 | D2 | LSTM_DUH_Topmodel_PeOnly | LSTM_DUH_Topmodel | |
| `descritivo_com_p` | D3 | D3 | LSTM_DUH_Topmodel_Baseflow | LSTM_DUH_Topmodel | Preto only |
| `descritivo_com_p` | D4 | D4 | LSTM_PET | LSTM | |
| `pedist` | PD1 | PD1 | LSTM_DUH_Topmodel_PeOnly | LSTM_DUH_Topmodel_PeDist | |
| `pedist` | PD2 | PD2 | LSTM_DUH_Topmodel_PeDist | LSTM_DUH_Topmodel | |
| `descritivo` | G1 | | LSTM_Lumped | LSTM_Lumped_CalOnly | |
| `descritivo` | G2 | | LSTM_Lumped | LSTM_Lumped_RainOnly | |
| `descritivo` | G3 | | LSTM | LSTM_Lumped | |
| `descritivo` | R1 | | LSTM_DUH | LSTM | |
| `descritivo` | R2 | | LSTM_DUH_Fixed | LSTM_DUH | |
| `descritivo` | E2 | | LSTM_PETdist | LSTM | |
| `descritivo` | J1 | | LSTM_L720 | LSTM | 720 h window |
| `descritivo` | J2 | | LSTM_PETdist_L720 | LSTM_PETdist | 720 h window |
| `extra` | I0_memoria | | I0_transportado | I0_nivel | Section 4.4, Figure S5 |
| `extra` | I0_volume | | I0_nivel | I0_padrao | Section 4.4, Figure S5 |

## 4. Configurations

A configuration name appears in the run folders (`runs/{bacia}/fold_{Y}/{config}/seed{s}/`), in `config` of
the lists, in `nome` of `rodadas.csv` and in `config` of the other tables. The thirteen rungs and three
controls of the attribution chain are those of Table 1 (inputs as printed there; n is the number of
sub-catchments). Every configuration with an LSTM except rung 2 also receives the two calendar variables, and
every one with routing and an LSTM also receives the routed flow.

| Table 1 | `config` | `model_type` | Spatial input | Routing | Generation | LSTM | Runs |
|---|---|---|---|---|---|---|---|
| 1 | LSTM_Lumped_CalOnly | lstm_lumped_calonly | calendar only | | | yes | both catchments |
| 2 | LSTM_Lumped_RainOnly | lstm_lumped_rainonly | mean rainfall (1), no calendar | | | yes | both |
| 3 | LSTM_Lumped | lstm_lumped_wmean | mean rainfall (1) | | | yes | both |
| 4 | LSTM | lstm | rainfall (n) | | | yes | both |
| 5 | LSTM_DUH | lstm_duh_base | rainfall (n) | Tc learnable | | yes | both |
| 6 | LSTM_DUH_Fixed | lstm_duh_base_fixed | rainfall (n) | Tc fixed | | yes | both |
| 7 | LSTM_DUH_SCS | lstm_duh_base_scs | rainfall (n) | learnable | SCS-CN | yes | both |
| 8 | LSTM_DUH_SCS_PeOnly | lstm_duh_base_scs_peonly | Pe (n) | learnable | SCS-CN | yes | both |
| 9 | LSTM_DUH_Topmodel | lstm_duh_base_topmodel | rainfall (n) | learnable | TOPMODEL | yes | both |
| 10 | LSTM_DUH_Topmodel_PeOnly | lstm_duh_base_topmodel_peonly | Pe (n) | learnable | TOPMODEL | yes | both |
| 11 | LSTM_DUH_Topmodel_Baseflow | lstm_duh_base_topmodel_baseflow | rainfall (n) + state | learnable | TOPMODEL + Qb | yes | Preto, layer `1b` |
| 12 | Phys_DUH_SCS | phys_duh_base_scs | none | learnable | SCS-CN | no | Preto, layer `1b` |
| 13 | Phys_DUH_Topmodel | phys_duh_base_topmodel | none | learnable | TOPMODEL | no | Preto, layer `1b`, seed 42 only |
| C1 | LSTM_PET | lstm_pet | rainfall (n) + mean PET (1) | | | yes | both |
| C2 | LSTM_PETdist | lstm_petdist | rainfall (n) + PET (n) | | | yes | both |
| C3 | LSTM_DUH_Topmodel_PeDist | lstm_duh_base_topmodel_pedist | rainfall (n) + Pe (n) | learnable | TOPMODEL | yes | Preto (3 seeds); Jacaré-Guaçu, layer `1c`, seed 42 only |

Other configurations:

- `LSTM_L720` and `LSTM_PETdist_L720`: LSTM and LSTM_PETdist with a 720 h window. In the lists their `config`
  is `LSTM` or `LSTM_PETdist`, with `lookback` 720 and `camada` `2_L720`; the folders and tables use the
  `_L720` names.
- `ABC_lstm`, `ABC_gru`, `ABC_transformer`, `ABC_mlp`, `ABC_dlinear`: the architecture comparison (Section
  4.1). List `tipo` `abc`, `camada` `ABC`, `model_type` lstm, gru, transformer, mlp or dlinear; script
  `abc/treinar_abc.py`. Inputs (`canais`): log1p of the area-weighted mean rainfall, hour/23 and
  (month-1)/11 (mode B, the lumped regime of rung 3); batch 1024.
- `I0_padrao`, `I0_nivel`, `I0_transportado`: inference with the trained LSTM_DUH_Topmodel_PeOnly weights
  under three initial TOPMODEL storage deficits (Section 3.6, Section 4.4, Figure S5). List `tipo` `cmd`,
  `camada` `I0` (§16).
- `GR4H`: the lumped conceptual benchmark, calibrated with airGR (Section 4.6; §17).

Seeds are 42, 43 and 44 (`sementes_base`). A run that fails twice is replaced by seed 45, then 46
(`sementes_reposicao`), in both arms of every contrast that uses it. Seed 45 replaced seed 43 in three
Jacaré-Guaçu cells: LSTM_DUH_Topmodel in 2018, LSTM_DUH_SCS and LSTM_DUH_Topmodel_PeOnly in 2019; nine seed-45
runs exist in all (LSTM 2018 and 2019, LSTM_DUH_SCS 2019, LSTM_DUH_SCS_PeOnly 2019, LSTM_DUH_Topmodel 2018
and 2019, LSTM_DUH_Topmodel_PeOnly 2018 and 2019, LSTM_PETdist 2019), because each replacement enters both
arms of the contrasts.

Run counts: the grid has 570 runs (Preto 260, Jacaré-Guaçu 310); the extras have 297 (ABC 180, of which 75 in
the Preto and 105 in the Jacaré-Guaçu; I0 105; GR4H 12). `rodadas.csv` lists the 867 runs: 864 `ok` and the 3
definitive failures.

### 4.1 Learned parameters

Keys of `learned_params` in `results.json` (Section 4.5). Ranges and initial values are those of the model
code in `grade_cv_p1/vendor/ttd_scs_lstm/`.

| Key | Meaning | Unit | Range | Initial value |
|---|---|---|---|---|
| `tc_scale` | multiplier of the base concentration time in the routing (s_tc in the text and in `rodadas.csv`) | dimensionless | 0.1 to 5.0 | 1.0 |
| `sigma` | spread of the Gaussian unit hydrograph | h | 0.5 to 15 | 3.0 |
| `lambda_scs` | initial abstraction ratio of SCS-CN | dimensionless | 0.01 to 0.40 | 0.205 |
| `topmodel_m` | TOPMODEL decay parameter m | mm | 5 to 200 | 30 |
| `topmodel_T_0` | TOPMODEL transmissivity T0 | mm/h | 0.001 to 0.5 | 0.02 |
| `topmodel_sigmoid_temp` | temperature of the saturation sigmoid, sigmoid(-S_i / temp) with the local deficit S_i in mm | mm | 0.5 to 50 | 5.0 |
| `topmodel_S_bar_init_fixed` | mean storage deficit at the start of every window (fixed, not learned) | mm | fixed | 70 |
| `baseflow_m3s` | constant base flow of the physics-only models (softplus of a learned parameter) | m³/s | positive | softplus(0) = 0.69 |

Other TOPMODEL constants of the code: deficit bounds of -50 and 800 mm, evapotranspiration scale of 100 mm.

| `model_type` | Keys of `learned_params` |
|---|---|
| lstm_duh_base, lstm_duh_base_fixed | `sigma`, `tc_scale` (fixed at 3.0 and 1.0 in lstm_duh_base_fixed) |
| lstm_duh_base_scs, lstm_duh_base_scs_peonly | `lambda_scs`, `sigma`, `tc_scale` |
| lstm_duh_base_topmodel and its `_baseflow`, `_pedist` and `_peonly` variants | `sigma`, `tc_scale`, `topmodel_S_bar_init_fixed`, `topmodel_T_0`, `topmodel_m`, `topmodel_sigmoid_temp` |
| phys_duh_base_scs | `baseflow_m3s`, `lambda_scs`, `sigma`, `tc_scale` |
| phys_duh_base_topmodel | `baseflow_m3s`, `sigma`, `tc_scale`, `topmodel_T_0`, `topmodel_m`, `topmodel_sigmoid_temp` |
| lstm, lstm_lumped_*, lstm_pet, lstm_petdist, ABC | empty |

## 5. Fold files

Location: `preto_dados/dataset_v2c/folds/fold_{Y}.h5` (Y = 2021 to 2025, about 35.8 MB each) and
`jg_dados/dataset_v2c3/folds/fold_{Y}.h5` (Y = 2017 to 2023, about 32.6 MB each). Fold Y tests on year Y,
validates on year Y+1 (cyclic: the last fold validates on the first test year) and trains on the remaining
years (three in the Preto, five in the Jacaré-Guaçu) (Section 2.5). These are the files the runs read.

Each split (`train`, `val`, `test`) holds the whole forcing grid; discharge is present only in the hours of the
split's years. The forcing of other years serves as lead-in for windows and states, and the discharge of
another split never enters.

### 5.1 Group `ottobacia`

| Dataset | Type and shape | Unit | Meaning |
|---|---|---|---|
| `area_km2` | float32 (n) | km² | area of the sub-catchment |
| `cn_2022` | float32 (n) | dimensionless | curve number, area-weighted mean of the BHAE 2022 values of ANA (`CN2.ANA_med`) |
| `cobacia` | bytes, `S9` (Preto) or `S8` (Jacaré-Guaçu) (n) | | Otto code of the sub-catchment; the order of all per-unit arrays |
| `tc_base_h` | float32 (n) | h | base concentration time (modified Maidment method of version 1.x, downstream flow length) |
| `tc_manning_h` | float32 (n) | h | concentration time scaled per pixel by Manning n / 0.035 (MapBiomas Collection 9, 2022) |
| `twi_centers` | float32 (20) | dimensionless | centres of the 20 TWI classes of width 1.5 from -5 to 25 (-4.25 to 24.25) |
| `twi_dist` | float32 (n, 20) | fraction | share of the sub-catchment cells in each TWI class (rows sum to 1) |
| `twi_mean` | float32 (n) | dimensionless | mean TWI of the sub-catchment |

Group attributes `cn_source`, `tc_base_source`, `tc_manning_source` and `twi_source` describe the method of
each attribute in Portuguese (Section 2.4):

- `cn_source`: BHAE 2022 CN of ANA (`CN2.ANA_med`), area-weighted mean over the pieces of each unit (Preto:
  the version 1.x pieces, areas in EPSG 31983; Jacaré-Guaçu: the clipped areas of the pieces).
- `tc_base_source`: the modified Maidment method of version 1.x, with the velocity written as
  `V=0,2*(raiz(S%)*raiz(A))^0,8/media^0,8 limitada a [0,02;3] m/s`, that is,
  V = 0.2 (sqrt(S%) sqrt(A))^0.8 / mean^0.8, bounded to [0.02, 3] m/s, applied along the downstream flow length
  (`FlowLength a jusante`) of the WhiteboxTools routing on the rasters of the CABra-H chain.
- `tc_manning_source`: Tc base times n / 0.035 per pixel, MapBiomas Collection 9, 2022, with the 7 classes of
  version 1.x.
- `twi_source`: the `twi.py` of version 1.x with the corrected unit, on the rasters of the CABra-H chain (Wang
  and Liu filling, D8), in 20 fixed classes from -5 to 25.

### 5.2 Groups `train`, `val`, `test`

| Dataset | Type and shape | Unit | Meaning |
|---|---|---|---|
| `precipitation` | float32 (T, n) | mm/h | rainfall forcing V2c_P (Preto) or V2c3 (Jacaré-Guaçu), copied from the rainfall file (§11) |
| `pet` | float32 (T, n) | mm/h | potential evapotranspiration, copied from the forcing file (§12) |
| `streamflow` | float32 (T) | m³/s | discharge at the outlet; NaN outside the split's years and in gaps |
| `timestamps` | int64 (T) | s | UTC seconds of the start of each hour |
| `split_mask` | uint8 (T) | | 1 for every hour of the split's years, 0 elsewhere |
| `pulse_mask` | uint8 (T) | | 1 for hours in a regulation pulse event (§10); identical in the three splits |

T is the whole grid (52,608 or 87,672 h); all datasets are gzip level 4. Group attributes: `anos_vazao`
(comma-separated years of the split), `start` and `end` (first and last hour of the grid, ISO 8601 with
`+00:00`) and `n_samples` (T). Hours with `split_mask` 1 and NaN discharge are gaps; no hour has `split_mask`
0 and finite discharge. In the Preto, `pulse_mask` is zero everywhere; in the Jacaré-Guaçu it has 385 ones.

How the trainer uses a split (`grade_cv_p1/treinar_cv.py`): a window starting at hour i takes the forcing of
hours i to i+239 (or i+719 with the 720 h window) and predicts the discharge of hour i+240. A window is skipped
if its target is NaN or any rainfall in it is NaN. In training and validation, windows whose target lies in the
pulse mask are also dropped and counted in `n_train_excluidas_mascara` and `n_val_excluidas_mascara`; the test
keeps every window and scores only the targets outside the mask.

### 5.3 Root attributes

The fold files carry 32 (Preto) or 31 (Jacaré-Guaçu) root attributes, 33 distinct names in all. They are a
record of how each file was assembled, written by the assembly scripts on 22 November 2026. The trainer reads
none of them; the I0 script reads the three `cv_*` attributes. The bases (§7) carry the same
attributes except `base` and the three `cv_*` (28 and 27).

| Attribute | Type | Present in | Meaning |
|---|---|---|---|
| `area_total_km2` | float64 | both | total area of the sub-catchments, km² |
| `bacia` | text | both | catchment name |
| `base` | text | folds | absolute path of the base file the fold was assembled with (§1.3) |
| `cap_mm_h` | float64 | both | 305, the hourly cap of rule R0, mm/h |
| `codigo` | text | both | ANA gauge code |
| `convencao_vazao` | text | both | discharge convention. Preto: "utc: mean of the 15 min readings with finite numeric discharge of the ANA file, stamp read as fixed UTC-3 and converted to UTC, labelled at the start of the UTC hour; the version 1.x file had local time labelled as UTC, and Q_new(t + 3 h) = Q_v1(t) in every hour (difference 0.0); discharge from 2021-01-01 00:00 to 2025-12-31 03:00 UTC (last reading of the file), NaN elsewhere". Jacaré-Guaçu: "utc: mean of the 15 min readings (finite `Vazao_Adotada`) with the ANA stamp read as fixed UTC-3 and converted to UTC, labelled at the start of the UTC hour (the written convention of version 1.x)". |
| `created` | text | both | when the file was written, local time (§1.1) |
| `criterios_sha256` | text | both | SHA-256 of the stage 4 criteria document when the file was written |
| `criterios_sha256_texto_original` | text | Preto | SHA-256 of the original text of the same document |
| `cv_ano_teste` | int64 | folds | test year |
| `cv_ano_validacao` | int64 | folds | validation year |
| `cv_anos_treino` | text | folds | comma-separated training years |
| `defeito_sensor` | text | Preto | "no sensor defect recorded at 58585000; no period removed" |
| `defeito_2017` | text | Jacaré-Guaçu | "discharge NaN from 2017-03-13 01:00 to 2017-04-05 15:00 UTC, inclusive (12/03 22:00 to 05/04 12:00 local time; 567 h, 424 of them with a reading)"; Section 2.2 and Supplement S2 |
| `description` | text | both | summary of the inputs: rainfall, Hargreaves-Samani PET of version 1.x, Tc base (modified Maidment) and Tc with Manning (MapBiomas C9 2022), CN BHAE 2022, and the TWI (Preto: from the rasters of the CABra-H chain, with the count of 182 units after the merging of §9.5; Jacaré-Guaçu: "TWI corrigido", corrected TWI). It names the rainfall generically as "chuva V2"; the forcing actually used is identified by `versao`, `precip_fonte` and the `chuva_v2` entry of `fontes`. |
| `estrutura` | text | both | "fold by calendar year: each split keeps the whole forcing grid and the discharge only in the split's years (`split_mask`); the forcing of another split enters only as lead-in of windows, channels and state" |
| `fontes` | JSON text | both | input files, each with `arquivo` (absolute path) and `sha256`: `chuva_v2` (rainfall file), `forcantes`, `estaticos`, `vazao` (hourly discharge table), `pulsos` (pulse mask table); the Preto adds `csv_vazao_15min` (raw ANA file, not distributed). The SHA-256 of the five inputs equal those of the distributed files. |
| `grade` | text | both | "hourly UTC, int64 seconds, label at the start of the hour, step 3600 s", with the first and last hour and the count |
| `n_ottobacias` | int64 | both | number of sub-catchments |
| `pendencias` | text | both | items open at assembly time; see §5.6 |
| `periodo_inicio`, `periodo_fim` | text | both | first and last day of the grid |
| `periodo_vazao_inicio`, `periodo_vazao_fim` | text | both | first and last day of the discharge period (Preto 2021-01-01 to 2025-12-31; Jacaré-Guaçu 2017-01-01 to 2023-12-31) |
| `plano` | text | both | absolute path of the stage 4 criteria document (not distributed) |
| `postos_fora_r4` | text | both | telemetric gauges removed whole by rule R4 (Preto: 02143087 and 02244157; Jacaré-Guaçu: none) |
| `precip_criterios_sha256` | text | both | SHA-256 of the criteria document of the rainfall construction |
| `precip_fonte` | text | both | source and rules of the rainfall forcing; see §5.6 |
| `pulsos` | text | both | "`{split}/pulse_mask` (uint8): 1 = hour in a regulation pulse event (factor 1.5, J 3 h, margin 1 h; pulse study of 21/11/2026); removed from the loss and from the hourly metrics; the discharge does not change". The Preto adds "no event from 2021 to 2025 (all-zero mask)" and the SHA-256 of the mask table. |
| `qc_params` | JSON text | both | parameters of the telemetric quality control (§5.5) |
| `split_mask` | text | both | "`{split}/split_mask` (uint8): 1 = hour of the split's years (discharge exists only there)" |
| `versao` | text | both | version label of the dataset: `preto-v2c-2026-11-22`, `jg-v2c3-2026-11-22` |
| `version` | text | both | format version, `2.0` |

### 5.4 Hours with discharge per fold

From `folds.json` (`horas_com_vazao`): test, validation and training hours with finite discharge, and the mean
test discharge (`q_media_m3s`, m³/s).

| Preto fold | Test | Validation | Training | Test mean |
|---|---|---|---|---|
| 2021 | 8,068 | 8,432 | 23,834 | 65.47 |
| 2022 | 8,432 | 6,694 | 25,208 | 81.08 |
| 2023 | 6,694 | 8,752 | 24,888 | 66.98 |
| 2024 | 8,752 | 8,388 | 23,194 | 65.21 |
| 2025 | 8,388 | 8,068 | 23,878 | 54.08 |

| Jacaré-Guaçu fold | Test | Validation | Training | Test mean |
|---|---|---|---|---|
| 2017 | 7,927 | 8,373 | 42,656 | 31.11 |
| 2018 | 8,373 | 8,436 | 42,147 | 28.77 |
| 2019 | 8,436 | 8,078 | 42,442 | 27.01 |
| 2020 | 8,078 | 8,673 | 42,205 | 27.53 |
| 2021 | 8,673 | 8,739 | 41,544 | 20.81 |
| 2022 | 8,739 | 8,730 | 41,487 | 25.66 |
| 2023 | 8,730 | 7,927 | 42,299 | 33.61 |

In every one of the 747 completed runs, `n_train_janelas` + `n_train_excluidas_mascara` equals the training
hours with discharge, the same holds for validation, and `n_test_janelas` equals the test hours with discharge.

### 5.5 Quality-control parameters (`qc_params`)

The same 22 values in both catchments (Table S3 gives the rules in words).

| Key | Value | Meaning |
|---|---|---|
| `cap` | 305.0 | R0: hourly cap, mm/h |
| `r1_cob`, `r1_razao`, `r1_excesso` | 0.5, 3.0, 50.0 | R1: minimum share of hours in the month; ratio to the reference; excess over the reference, mm |
| `r2_cob`, `r2_ref_min`, `r2_razao` | 0.8, 40.0, 0.2 | R2: minimum share of hours; minimum monthly reference, mm; ratio below which the month is removed |
| `r3_hora`, `r3_viz_frac`, `r3_n_viz`, `r3_dia_razao` | 50.0, 0.2, 3, 3.0 | R3: hourly threshold, mm/h; share of the value that the nearest telemetric gauges must reach; number of nearest gauges; daily ratio to the reference |
| `r3_par_km`, `r3_par_frac` | 2.0, 1/3 | R3 is not applied when a conventional gauge of the same code or within this distance (km) recorded at least this share of the daily total |
| `r4_alto`, `r4_min_anos`, `r4_frac_anos`, `r4_cob_ano`, `r4_min_meses_ref` | 2.0, 3, 0.6, 0.8, 9 | R4: ratio of the annual total to the reference; minimum years and share of valid years above the ratio; minimum hourly coverage of a valid year; minimum months with a reference |
| `n_conv`, `min_conv`, `dmin_ref` | 8, 3, 500.0 | reference field: nearest conventional gauges used; minimum reporting; minimum distance, m |
| `par_km` | 5.0 | distance, km, of the telemetric and conventional pairs used to check the day convention |

### 5.6 Notes stored in `pendencias` and `precip_fonte`

These two attributes were written when the files were assembled (22 November 2026) and record what was still
to be checked or decided at that moment, including notes such as "decision of the first author pending"
(the stored text names the first author). They are not open data issues: each point was settled afterwards by
the rule or section listed below, and none of those decisions changed the files, which were used as built.

| File | Note (translated) | Settled by |
|---|---|---|
| Preto, `pendencias` | "independent check of V2c_P not yet done" | Supplement S2, "Defects found by the final audit" and Table S6: an independent audit of both final forcings reproduced the construction and the tests; no rule was added and the forcings were used as built. |
| Preto, `pendencias` | "the shifted gauge-years left by the day test (02143016 2024; 02144001 2022; 02244030 2023; 02244036 2024) stay as they are, decision of the first author (item 4 of the rule)" | Supplement S2: third rule (a gauge-year is corrected only when the two lag tests agree) and the paragraph after Table S5, which lists these four gauge-years as left uncorrected. |
| Preto, `pendencias` | "IMERG of October to December 2025 provisional in Earth Engine (enters the reserve pattern of V2)" | Not a rule: a record of the state of the IMERG input when it was downloaded (attribute `status_gee` of `imerg` in the forcing file, §12). IMERG only shapes the hourly pattern on days when the telemetric field does not qualify; the daily volume always comes from the conventional gauges (Section 2.3). |
| Jacaré-Guaçu, `pendencias` | "V2c3 rainfall with listed failures and decision of the first author pending" | Supplement S2, "Acceptance of the forcing", Table S5 and the paragraph after it: the forcing fails four tests and was used with these departures; the support share flags 2019 and 2022, with a descriptive check without these years. Section 2.3 states the same. |
| Jacaré-Guaçu, `pendencias` | "TWI of the Preto (d2082522 or the CABra-H rasters, stage 1)" | Section 2.4: the concentration time and the TWI of both catchments come from ANADEM rasters conditioned in the same way; `twi_source` records the rasters of the CABra-H chain. |
| Jacaré-Guaçu, `pendencias` | "tail of the Tc of the Jacaré-Guaçu (stage 1)" | Section 2.4 (nine sub-catchments with 62 to 85 h, 8% of the catchment, compatible with the Broa reservoir), Section 3.2.3 (unit hydrograph within the 240 h window) and Section 4.5 (key `parametros_aprendidos.jg_s_tc_acima_de_2_8` of `numeros_artigo.json`; `resultados/t2b/`). |
| Jacaré-Guaçu, `pendencias` | "time zone of the Preto discharge in version 1.x (local time labelled UTC, stage 4)" | Sections 2.2 and S7; the files of this release are in UTC (`convencao_vazao`). |
| Preto, `precip_fonte` | "V2c_P of the Preto (telemqc-preto-v2c-2026-11-22): source rule, C2 and C3 of the rule document of 22/11/2026 (item 1 without case in the Preto; C2: 02143016 2025 k=-1; 02244036 2025 k=-1; C3 removed 02244039 2021-02-09 288.2 mm, 02244039 2021-02-20 118.9 mm, 02244064 2022-02-11 318.3 mm, 02243202 2023-02-22 134.0 mm, 02244044 2023-11-11 121.2 mm); daily volume of the conventional network (IDW p=2), hourly pattern of V1 (telemetric QC in two windows, 2020 and version 1.x), IMERG or uniform; ACCEPTED by the recorded criteria of stage 3 (A1 to A4 in 2021 to 2025, limits of version 1.x); day test on the final network: shifted only against V1 at 02143016 2024, 02144001 2022, 02244030 2023, 02244036 2024; support share (limit 0.102): no year above; 2020 is forcing lead-in; NaN only on 2025-12-31 10:00 to 23:00 UTC; main forcing of the Preto (V2_P kept as record)" | Supplement S2: second to fourth rules, Table S4, acceptance and Table S5, and the paragraph after Table S5; Section 2.3. |
| Jacaré-Guaçu, `precip_fonte` | "V2c3 of the Jacaré-Guaçu (telemqc-jg-v2c3-2026-11-22): source rule (São Paulo agency gauges with a copy in SIBH read from SIBH; ANA copy dropped), C2 and C3 (rule document of 22/11/2026, amendment of 04:11); daily volume of the conventional network (IDW p=2), hourly pattern of V1 (telemetric QC), IMERG or uniform. Acceptance failures in 2016 to 2023: A1 (2017-05 2.038; 2020-06 2.027), A2 (2020 1.276), A3 (2020 81.8), day test (3 gauge-years shifted in one of the two tests); support share (amendment of 03:28): years above 0.102: 2019, 2022; accepting the failures is a decision of the first author; main forcing of the rule (s1 and s2 are sensitivities)" | Supplement S2: rules, Table S4, Table S5 and the paragraph after it ("used with these departures"; the three gauge-years shifted in one test left uncorrected; 2019 and 2022 flagged); Section 2.3. |

## 6. `folds.json`

Location: `folds/folds.json` next to the fold files. Summary written with the folds.

| Key | Meaning |
|---|---|
| `origem` | absolute path of the assembly folder (§1.3) |
| `regra` | the fold rule, in Portuguese. Preto: "test in year Y (2021 to 2025); validation in year Y+1, cyclic (2025 validates on 2021); training in the 3 remaining years; each split with the whole forcing grid (2020 to 2025) and the discharge only in the split's years; no NaN gap". Jacaré-Guaçu: the same with test years 2017 to 2023, 2023 validating on 2017, 5 training years and the grid 2016 to 2025. |
| `convencao_vazao` | `utc` |
| `criterios_sha256` | as the root attribute of the folds |
| `folds.{Y}.{train,val,test}.anos` | years of the split |
| `folds.{Y}.{split}.horas_grade` | hours stored in the split (the whole grid) |
| `folds.{Y}.{split}.horas_anos_split` | hours of the split's years (sum of `split_mask`) |
| `folds.{Y}.{split}.horas_com_vazao` | hours with finite discharge |
| `folds.{Y}.{split}.horas_pulso_com_vazao` | hours with finite discharge inside the pulse mask |
| `folds.{Y}.{split}.q_media_m3s` | mean discharge of the hours with discharge, m³/s |
| `folds.{Y}.arquivo` | `nome` (file name), `sha256`, `mb` (size in MB, 10^6 bytes) |
| `base` | the base file (§7): `arquivo` (file name), `sha256`, `mb`, and `splits` with the keys above per split (here `horas_grade` counts the hours of that split only) |

The SHA-256 stored for each fold and for the base equal those of the distributed files.

## 7. Bases without cross-validation

`preto_dados/dataset_v2c/dataset_58585000_v2.h5` (12.2 MB) and `jg_dados/dataset_v2c3/dataset_62776800_v2.h5`
(11.5 MB). Same groups, datasets and root attributes as the folds (without `base` and `cv_*`), but each hour
appears in one split only: a chronological partition kept so that the files have the keys of version 1.x
(attribute `estrutura`: "the design is the folds"). Preto: training 2020 to 2023 (discharge 2021 to 2023),
validation 2024, test 2025. Jacaré-Guaçu: training 2016 to 2021 (discharge 2017 to 2021), validation 2022,
test 2023 to 2025 (discharge 2023 only). Group attribute `n_samples` is the number of hours of the split. No
training run reads the bases; descriptive scripts do (`cv/si_s7/s7_alinhamento.py` and scripts in
`cv/texto_2026-12/scripts/`).

## 8. `MANIFESTO.tsv` of the dataset folders

`preto_dados/dataset_v2c/MANIFESTO.tsv` and `jg_dados/dataset_v2c3/MANIFESTO.tsv`, read by
`cv/si_s7/s7_alinhamento.py`. A comment line (`# MANIFESTO gerado em <local time> por <script>`, "generated at
... by ...") is followed by the header `caminho` (path relative to the folder), `bytes`, `sha256`, tab
separated. The entries for the base, the folds and `folds.json` equal the distributed files; the entries
`LEIA-ME.md` and `relatorio_*.json` refer to working notes that are not distributed.

## 9. Statics

Location: `preto_dados/estaticos/` and `jg_dados/estaticos/` (Section 2.4). All per-unit arrays follow the
order of `cobacia` (increasing code of the merged unit); the forcing and rainfall files use the same order.

### 9.1 `estaticos_{code}.h5`

Group `ottobacia` with the datasets of §5.1 (float32, uncompressed; `cobacia` as variable-length text).
Root attributes: `area_total_km2`, `codigo`, `criado` (local time with `-03:00`), `criterios` (absolute path of
the stage 1 criteria document), `epsg_area` (31983 or 31982, the projection of the area computation) and
`n_ottobacias`.

### 9.2 `estaticos_{code}.csv`

One row per sub-catchment.

| Column | Meaning | Unit |
|---|---|---|
| `cobacia` | code of the unit | |
| `area_km2`, `cn_2022`, `tc_base_h`, `tc_manning_h`, `twi_mean` | as in §5.1 | km², dimensionless, h, h, dimensionless |
| `tc_factor` | `tc_manning_h` / `tc_base_h` | dimensionless |
| `n_celulas_tc` | raster cells in the zonal mean of the Tc (Preto only) | count |
| `n_celulas_twi` | valid TWI cells | count |
| `frac_piso_declividade` | share of cells at the slope floor (tan beta at most 1e-3) | fraction |
| `frac_twi_fora_intervalo` | share of TWI values outside -5 to 25 | fraction |
| `frac_celulas_fora_bacia_d8` | share of the unit's cells outside the D8 catchment (Preto only) | fraction |
| `n_pecas_p1` (Preto), `n_pecas_bhae` (Jacaré-Guaçu) | number of pieces merged into the unit | count |
| `cobacia_originais` | comma-separated codes of the pieces | |

### 9.3 `twi_attrs_{code}.npz`

The TWI in the format of version 1.x: `ottobacia_idx` (int64, 0 to n-1, the unit order), `twi_dist` (float32,
n by 20), `twi_mean` (float32, n) and `twi_centers` (float32, 20); equal to the arrays of the h5.

### 9.4 `ottobacias_{code}.gpkg`

GeoPackage, layer `ottobacias`, MULTIPOLYGON in SIRGAS 2000 / UTM zone 23S (EPSG 31983, Preto) or zone 22S
(EPSG 31982, Jacaré-Guaçu). Columns: `fid`, `geom`, `cobacia_merged` (code of the unit), `cobacia_originais`
(codes of its pieces), `n_originais` (number of pieces), `area_km2`, `cn_2022`, `tc_base_h`, `tc_manning_h`,
`twi_mean`.

### 9.5 `mapa_pecas_unidades_58585000.csv` (Preto only)

Map from the 245 sub-catchment pieces of version 1.x, in the order of its h5, to the 182 units of this
release. The Jacaré-Guaçu has no such map, because version 1.x had no Jacaré-Guaçu.

| Column | Meaning |
|---|---|
| `idx_p1` | index of the piece in the version 1.x file |
| `cobacia` | code of the piece |
| `area_h5_km2` | area in the version 1.x file, km² |
| `area_p1_km2` | geometric area of the version 1.x piece in EPSG 31983, km² |
| `area_rec_km2` | area of the piece reconstructed by the clipping rule, km² |
| `area_clipada_km2` | clipped area, km² |
| `dif_simetrica_km2` | area of the symmetric difference between the version 1.x piece and the reconstruction, km² |
| `frac_dentro` | clipped area over original area |
| `grupo` | `interna` (inside, `frac_dentro` at least 0.999; 130 pieces), `borda_ok` (edge piece kept: `frac_dentro` at least 0.80 and clipped area at least 0.5 km²; 52), `sliver` (edge remnant; 63) |
| `passada` | `propria` (the piece is its own unit; 182) or `B` (merged into the neighbour with the longest shared boundary; 63). The code (`preto_dados/codigo/e01_unidades.py`) also defines `A` (merged into the Otto parent code) and `orfa` (orphan); neither occurs |
| `cobacia_merged` | code of the unit that contains the piece |
| `idx_unidade` | index of that unit in the files of this release |

## 10. Hourly discharge and pulses

Location: `preto_dados/dataset/` and `jg_dados/dataset/`. Section 2.2 and Supplement S2 ("Operational pulses
of the Jacaré-Guaçu").

### 10.1 `vazao_{code}_horaria.csv`

The target discharge on the whole grid.

| Column | Meaning | Unit |
|---|---|---|
| `hora_utc` | start of the hour, `YYYY-MM-DD HH:MM:SS`, UTC | |
| `timestamp_s` | the same, UTC seconds | s |
| `vazao_m3s` | hourly mean discharge; empty outside the discharge period and in gaps | m³/s |
| `n_leituras` | number of 15 min readings in the hour (0 to 4); filled also where `vazao_m3s` is empty (outside the discharge period, and in the hours removed for the 2017 sensor defect) | count |
| `defeito_2017` | Jacaré-Guaçu only: 1 for the 567 hours set to NaN by the sensor defect of 2017 | |

Preto: 52,608 rows, discharge from 2021-01-01 00:00 to 2025-12-31 03:00 UTC. Jacaré-Guaçu: 87,672 rows,
discharge in 2017 to 2023.

### 10.2 `pulsos/pulsos_mascara_{code}.csv`

Columns `hora_utc`, `timestamp_s`, `vazao_m3s` (as above) and `pulse_mask` (1 = hour in a pulse event). The
folds copy this mask into `pulse_mask`. Preto: no event (all zero). Jacaré-Guaçu: 385 hours.

### 10.3 `pulsos/pulsos_eventos_{code}.csv`

Jacaré-Guaçu, 93 events:

| Column | Meaning |
|---|---|
| `evento` | event number |
| `n_pos`, `n_neg` | hours flagged as upward and as downward excursion |
| `inicio_pico`, `fim_pico` | first and last flagged hour, UTC |
| `inicio_mascara`, `fim_mascara` | first and last masked hour (the flagged span plus the margin), UTC |
| `horas_mascara` | masked hours (3 to 15) |
| `tipo` | `pulso` (upward only; 24), `vale` (downward only; 38), `pulso e vale` (both; 31) |

Preto: header only, in the raw format of the detector (`evento`, `i0`, `i1`, `m0`, `m1`, `n_pos`, `n_neg`, where
`i0` and `i1` would be the positions of the first and last flagged hour and `m0` and `m1` those of the masked
span); the detector found no event.

## 11. Rainfall per sub-catchment

`preto_dados/chuva_v2c/chuva_v2c_58585000.h5` (V2c_P) and `jg_dados/chuva/v2c3/chuva_v2c3_62776800.h5` (V2c3).
Section 2.3 and Supplement S2. The folds copy `precipitation` from these files.

| Dataset | Type and shape | Unit | Meaning |
|---|---|---|---|
| `cobacia` | `S9` or `S8` (n) | | unit codes, in the order of the statics |
| `timestamps` | int64 (T) | s | UTC seconds, start of the hour ("grid of stage 2") |
| `precipitation` | float32 (T, n) | mm/h | the forcing (attribute `descricao`). NaN only from 2025-12-31 10:00 to 23:00 UTC (14 h, after the last conventional reading) |
| `precipitation_v1` | float32 (T, n) | mm/h | V1: telemetric field after quality control (R0 to R4), hourly inverse-distance interpolation (p = 2, distance at least 50 m); NaN = hour without any gauge (none in the Preto, 4,384 values in the Jacaré-Guaçu) |
| `dias_convencionais` | int64 (D) | s | label of each conventional day, 00:00 UTC of D (§1.1); D = 2,193 (Preto) or 3,654 (Jacaré-Guaçu) days, up to 2026-01-01 |
| `convencional_ottobacia_mm_dia` | float32 (D, n) | mm/day | daily conventional volume interpolated to each unit (07:00 to 07:00 local time) |
| `convencionais_no_dia` | int16 (D) | count | conventional gauges reporting on the day |
| `padrao_v2` | int8 (D, n) | | hourly pattern used for the day and unit (attribute `codigos`): 0 no conventional volume (the volume is NaN); 1 telemetric (V1); 2 IMERG; 3 uniform; 4 IMERG and 5 uniform "por hora sem posto", which the code applies to a day with at least one hour without any telemetric gauge |

The last conventional day, 2026-01-01, has no reading in either catchment: `convencionais_no_dia` is 0,
`convencional_ottobacia_mm_dia` is NaN in every unit, and `padrao_v2` is 0 in every unit on that day and on no
other. The Preto uses codes 0 to 3; the Jacaré-Guaçu 0 to 5.

Root attributes (25 in the Preto, 22 in the Jacaré-Guaçu):

| Attribute | Meaning |
|---|---|
| `bacia` | gauge code |
| `versao` | `telemqc-preto-v2c-2026-11-22` or `telemqc-jg-v2c3-2026-11-22` |
| `created` | when the file was written, local time without offset |
| `cap_mm_h`, `qc_params`, `postos_fora_r4` | as in the folds (§5.5) |
| `convencionais`, `telemetricos` | comma-separated codes of the conventional (Preto 30, Jacaré-Guaçu 41) and telemetric (27 and 15) gauges |
| `telemetricos_2020` | Preto: telemetric gauges of the 2020 quality-control window (22) |
| `janelas_qc` | Preto: "2020: hours before 2021-01-01 00:00 UTC; P1: from then on (as in version 1.x)", the two windows of the telemetric quality control |
| `borda_2021_01_01` | Preto: "conventional day 2021-01-01 complete (incomplete in version 1.x)" |
| `c2_corrigidos_codigo_ano_k` | JSON list of gauge, year and lag k (days) corrected by the third rule (Preto 2, Jacaré-Guaçu 15, all k = -1) |
| `c3_retirados_codigo_dia_mm` | JSON list of gauge, day and value (mm) removed by the fourth rule (5 per catchment; Table S4) |
| `fonte_item1` | Preto: why the second rule has no case (no São Paulo agency gauge within 20 km; the nearest, D1-009, at 21.3 km) |
| `fonte_por_coluna` | Jacaré-Guaçu: source of each conventional series, `ANA` or `SIBH:<prefix>` |
| `rede_do_qc` | network on which the quality control ran (Preto: the stage 3 network; Jacaré-Guaçu: the network after the second rule, before the third) |
| `rede_do_volume` | network of the daily volume (after the third and fourth rules) |
| `epsg_metrico` | projection used for distances (31983 or 31982) |
| `criterios`, `criterios_sha256`, `criterios_sha256_original` | path and SHA-256 of the criteria document of this construction (Preto: also the original text) |
| `criterios_etapa3`, `criterios_etapa3_sha256`, `criterios_etapa3_sha256_original` | Preto: the same for the stage 3 document |
| `criterios_v2c`, `criterios_v2c_sha256` | Jacaré-Guaçu: the same for the V2c document |
| `regra` | path of the rule document (not distributed) |
| `regra_sha256_cadeia` | Preto: JSON of the SHA-256 of each successive version of the rule document, keyed by size in bytes |
| `regra_sha256_texto_original`, `regra_sha256_com_emenda`, `regra_sha256_com_emenda_0411` | Jacaré-Guaçu: SHA-256 of the original rule document and of its amended versions |

## 12. Forcings per sub-catchment

`preto_dados/forcantes/forcantes_58585000.h5` and `jg_dados/forcantes/forcantes_62776800.h5`. The folds copy
`pet` from these files; `imerg` is the IMERG pattern used by the rainfall construction.

| Dataset | Type and shape | Unit | Meaning |
|---|---|---|---|
| `cobacia` | text (n) | | unit codes |
| `timestamps` | int64 (T) | s | UTC seconds, start of the hour |
| `pet` | float32 (T, n) | mm/h | Hargreaves-Samani PET (attribute `metodo`): Tmin, Tmax and Tmean of the UTC day from hourly ERA5-Land 2 m temperature at the unit centroid; FAO-56 extraterrestrial radiation; daily PET divided by 24 in each hour of the UTC day |
| `imerg` | float32 (T, n) | mm/h | IMERG V07 (Earth Engine `NASA/GPM_L3/IMERG_V07`, band `precipitation`): mean over the unit polygon simplified to 0.003 degree, scale 1000 m; hour H is the mean of the half-hours starting at H:00 and H:30; remaining NaN set to 0 |
| `imerg_meias_horas` | int8 (T) | count | half-hourly IMERG images in each hour (2 = complete; 2 everywhere) |
| `imerg_reserva_centroide` | bool (n) | | unit whose polygon gave no value at 1000 m and received the centroid value |

Attribute `status_gee` of `imerg` (JSON) records the state of the IMERG images at download: counts of
`permanent` and `provisional` half-hourly images (`status_total`), provisional images per month
(`meses_com_provisional`: October to December 2025), the latest image version (`versao_mais_recente_utc`), the
number of images with a 2026 version and, in the Preto, of images replaced after 2026-06-01. Root attributes:
`bacia`, `codigo`, `criado` (local time, `YYYY-MM-DD HH:MM:SS -0300`), `criterios` (the file name of the stage 2
criteria document with its SHA-256 at assembly, no path), `grade` (grid description), `n_ottobacias`,
`ordem_ottobacias` (the unit order is that of the statics).

## 13. Daily gridded series

`preto_dados/chuva/grades/chirps_diario_58585000.csv`, `era5land_diario_utc_58585000.csv` and the same two for
62776800 under `jg_dados/chuva/grades/`. Catchment-mean daily rainfall used in the acceptance of the forcing:
an unnamed first column with the date (`YYYY-MM-DD`) and `p_mm` (mm/day). CHIRPS uses its product day,
ERA5-Land the UTC day. Preto 2,192 rows (2020 to 2025); Jacaré-Guaçu 3,653 rows (2016 to 2025). The MSWEP
series of the same folder is not distributed.

## 14. Acceptance and rule summaries

Location: `preto_dados/chuva_v2c/` (10 tables, suffix `_58585000`) and `jg_dados/chuva/v2c3/` (9 tables).
Supplement S2 and Tables S4 and S5.

MSWEP: the columns `MSWEP` of the annual and June to September tables are catchment totals computed from
MSWEP, used only in the median of the gridded products, from 2021. No MSWEP series is distributed (see the
README and LICENSE-DATA for the terms of each source).

| Table | Columns |
|---|---|
| `aceitacao_anual_v2c*` | unnamed year column; `V2` (the forcing of the file: V2c_P or V2c3), `V1`, `IMERG`, `MSWEP`, `CHIRPS`, `ERA5-Land`, `IDW convencional` (inverse-distance interpolation of the conventional gauges): catchment totals per year, mm; `n_grades` (gridded products in the median: 3 before 2021, 4 from 2021); `mediana_grades` (their median, mm); `P_menos_Q_V2` (rainfall minus discharge, mm). Empty cells: product not available (MSWEP before 2021). |
| `aceitacao_jun_set_v2c*` | unnamed year column; `CHIRPS`, `IMERG`, `ERA5-Land`, `MSWEP`, `V2`, `V1`: June to September totals, mm |
| `aceitacao_lado_a_lado*` | one row per year and forcing: `ano`; `forcante`; `periodo` (`decisivo`, decisive year; otherwise reported only: `lead-in (so relato)` in the Preto, `so relato` in the Jacaré-Guaçu); `A1_meses_fora` (months outside 0.5 to 2.0 with the ratio, or `nenhum`, none); `A2_razao` (annual total over the gridded median), `A2_passa`; `A3_jun_set_mm` (Preto) or `A3_total_mm` (Jacaré-Guaçu), June to September total; `A3_limite_mm` (1.3 times the largest gridded total); `A3_passa`; `A3_decisivo` (Preto: the year that decides A3, 2024); `A4_P_menos_Q_mm`, `A4_cobertura_q` (share of the year's hours with discharge), `A4_passa` (A4 applies with coverage of at least 0.95); `P_ano_mm` (annual total); `mediana_grades_mm`. Preto: V2c_P and V2_P, 2020 to 2025. Jacaré-Guaçu: V2 degrau 1, V2 etapa 3, V2c, V2c3, s2 and s2c3, 2016 to 2025. |
| `c2_corrigidos*` | gauge-years corrected by the third rule: `codigo`, `nome`, `ano`, `k_c2` (lag applied, days), `dias_conv` (days with a value); the Preto adds `ottobacia` (unit of the gauge), the Jacaré-Guaçu `operadora`, `fonte`, `prefixo_sibh`; for each test against V1 (`_v1`) and against IMERG (`_im`): `n_k+0` (days compared), `r_k-1`, `r_k+0`, `r_k+1` (correlations at lags -1, 0 and +1 day), `classe` (`deslocado`, shifted) and `k_melhor` (best lag) |
| `c3_retirados*` | daily values removed by the fourth rule: `codigo`, `nome`, `dia`, `ano`, `valor_mm`, `k_c2_no_ano` (lag of the third rule in that year), `ottobacia`, `postos_com_valor_no_dia`, `vizinhos_com_valor`; for the three nearest gauges `viz1` to `viz3`: code, `_dist_km`, the values on `_D-1`, `_D` and `_D+1` (mm) and `_max_sobre_V` (largest of them over the removed value); `cond_a_vizinhos` (condition a, neighbours), the V1 values of the unit (`v1_*`, with `v1_dia_D_valido`) and `cond_b_v1` (condition b), the IMERG values (`imerg_*`) and `cond_c_imerg` (condition c); `sai` (removed) and `motivo_fica` (reason to keep, empty here). The Jacaré-Guaçu adds `operadora` and `fonte`. |
| `convencionais_por_ano_v2c` (Preto) | `ano`; `min`, `mediana`, `max`: conventional gauges reporting per day; `postos_com_dado`: gauges with any value in the year |
| `fracao_volume_por_ano_v2c` (Preto) | `ano` (year of the local day D-1), `peso` (`sem_peso` unweighted or `area` area-weighted), `dias`, `volume_total` (mm summed over units and days), and the share of the volume carried by each `padrao_v2` code: `telemetrico`, `imerg`, `uniforme`, `imerg_sem_posto`, `uniforme_sem_posto`. The 2019 row is the first conventional day of the grid, with 10 hours. |
| `frac_padrao_por_ano` (Jacaré-Guaçu) | `forcante`, `ano` (year of the label day D), and the area-weighted share of the daily conventional volume carried by each `padrao_v2` code: `telemetrico` (1), `imerg` (2), `uniforme` (3), `sem_posto` (4 and 5); written by `jg_dados/codigo/v2c3/w03_aceitacao.py` |
| `marcacoes_qc_v2c*` | values removed by the quality control: `codigo`, `periodo` (UTC hour, or `série inteira`, whole series), `regra` (R0 to R4, or `R3 mantida pelo par`, an R3 case kept by the pair condition), `valor_mm`, `referencia_mm`, `nome` (gauge name); the Preto adds `janela` (quality-control window: `2020 (antes de 2021-01-01 00:00 UTC)`, before, or `P1 (desde 2021-01-01 00:00 UTC)`, from then on) and `vale_na_serie` (applies to the series; `True` in every row) |
| `rede_por_ano_v2c` (Jacaré-Guaçu) | conventional network after the second rule: `ano`, `coluna` (gauge code), `fonte` (`ANA` or `SIBH`), `grupo` (operator group: `SGB-CPRM`, `SP Águas`, `demais`, others), `dentro` (inside the catchment), `dias` (days with a value) |
| `sustentacao_por_ano*` | support share: `forcante` (Preto: V2c_P and V2_P; Jacaré-Guaçu: V2c and V2c3), `ano`, `nao_alinhado_v1` (share of the daily catchment volume carried by gauge-years not confirmed as aligned by the test against V1), `nao_alinhado_imerg_so_relato` (the same against IMERG, reported only), `limite` (0.102), `passa_do_limite` (exceeds the limit); the Preto adds `periodo` (`com vazao`, with discharge, or `lead-in (so relato)`) and `nao_alinhado_v1_sem_arredondar` (the unrounded value) |
| `telemetricos_por_ano_v2c` (Preto) | `ano`, `codigo`, `dentro`, `frac_bruta` (share of the hours of the local year with raw data), `frac_aprovada` (the same after R0 to R4) |

## 15. Runs of the grid and of the ABC

### 15.1 Lists

`grade_cv_p1/listas/preto.json` (350 rows: ABC 75, I0 15, grid 260; `paralelo` 2) and `jg.json` (436 rows:
ABC 105, I0 21, grid 310, of which the 9 seed-45 replacement runs, appended in layer `1`; `paralelo` 3) drove
the executor; `abc_preto.json` and `abc_jg.json` repeat the ABC
rows; `teste_par.json` and `teste_t0b.json` are the test lists of §15.8. `i0/listas_i0/i0_{bacia}.json`
and `i0_{bacia}_entradas.json` hold the I0 rows alone. `listas_portateis.py` derives retraining lists from
these.

| Key | Meaning |
|---|---|
| `nome` | list name |
| `paralelo` | runs at the same time on one card |
| `vram_padrao_mb` | default memory estimate of a run, as recorded (MB) |
| `rodadas` | the rows |
| `id` | run identifier, `{bacia}/fold_{Y}/{config}/seed{s}` (I0: `i0/{bacia}/fold_{Y}/seed{s}`) |
| `camada` | grid layer: `1` main grid; `1b` Preto rungs 11 to 13; `1c` Jacaré-Guaçu control C3; `2_L720` the 720 h runs; `ABC`; `I0`; `Tpar`, `T0b` tests |
| `bacia`, `fold`, `config`, `model_type`, `seed`, `lookback` | catchment, test year, configuration (§4), model type (absent in `cmd` rows), seed, window length (h) |
| `data_path` | fold file, absolute path at run time |
| `saida` | output folder, relative to `grade_cv_p1/` |
| `vram_mb` | memory estimate of the run, as recorded (MB) |
| `tipo` | `abc` or `cmd`; absent for training rows |
| `args` | command of a `cmd` row |
| `checkpoint` | run folder whose weights a `cmd` row uses |
| `depende_de` | ids that must be complete before the row starts |
| `produto` | file whose existence marks a `cmd` row as done |
| `extra` | additional command-line arguments (test lists) |

### 15.2 Run folder

`runs/{bacia}/fold_{Y}/{config}/seed{s}/`. A completed run has `config.json`, `results.json`,
`predictions.npz`, `best_model.pt` and `.done` (747 runs: 567 of the grid, 180 ABC). A run that failed once
and then completed also has `.falha_1` (10 runs). The 3 definitive failures have only `config.json`,
`.falha_1` and `.falha_2`.

### 15.3 `config.json`

Written by the trainer at start: `config` (the hyperparameters of §15.4), `model_types`, `timestamp`
(local time, `YYYYMMDD_HHMMSS`), `seed`, `data_path` and `pacote` (absolute path of the model package; absent
in ABC runs).

### 15.4 `results.json`

| Key | Meaning | Unit |
|---|---|---|
| `model_name`, `model_type` | model class and type | |
| `n_params` | trainable parameters | count |
| `config` | grid runs, 11 keys: `hidden_size` 64, `num_layers` 2, `dropout` 0.1, `lr` 0.001, `weight_decay` 1e-5, `batch_size` 512, `epochs` 150, `patience` 25, `grad_clip` 1.0, `lookback` (h), `horizon` 1 (h). ABC runs, 12 keys: `modo` (`B`), `canais` (the three input channels), `lookback`, `horizon`, `epochs`, `patience`, `batch_size` 1024, `lr`, `weight_decay`, `grad_clip`, `dropout`, `use_deterministic_algorithms`; no `hidden_size` or `num_layers` | |
| `protocolo` | ABC only: origin of the protocol, input, batch 1024, deterministic algorithms, cuBLAS workspace `:4096:8`, optimizer (AdamW, lr 1e-3, weight decay 1e-5), scheduler (ReduceLROnPlateau on the maximum, factor 0.5, patience 7, minimum 1e-6), stopping (validation NSE at 1 h, improvement above 1e-5, patience 25), loss and gradient clip | |
| `test_metrics` | test metrics over the scored hours (outside the pulse mask): `nse`, `kge`, `rmse`, `pbias`, `r` | rmse m³/s; pbias % |
| `test_metrics_todas` | the same over all test hours with discharge | |
| `test_by_horizon` | `1h`: the same values as `test_metrics_todas`. Grid runs add `3h`, `6h`, `12h` and `24h`, each with `nse`, `kge` and `rmse` set to `NaN` (one-step model); ABC runs have `1h` only | |
| `n_test_janelas`, `n_test_pontuadas` | test windows; test windows outside the pulse mask | count |
| `n_train_janelas`, `n_val_janelas` | training and validation windows used | count |
| `n_train_excluidas_mascara`, `n_val_excluidas_mascara` | training and validation windows dropped because the target is in the pulse mask | count |
| `learned_params` | §4.1 | |
| `best_val_nse` | best validation NSE, the epoch of `best_model.pt` | |
| `epochs_trained` | epochs run before early stopping | count |
| `gpu_name` | card | |
| `vram_pico_mb` | peak GPU memory allocated by PyTorch | MiB |
| `elapsed_s`, `epoch_time_mean_s`, `epoch_time_median_s`, `epoch_times_s` | training time; mean, median and list of epoch times | s |
| `val_nse_por_epoca`, `train_loss_por_epoca` | validation NSE and mean training loss per epoch | |
| `lotes_pulados_por_epoca`, `lotes_total_por_epoca` | batches skipped (non-finite loss) and total batches per epoch | count |
| `fracao_pulada_max` | largest share of skipped batches in an epoch (failure above 0.01) | fraction |
| `previsoes_finitas` | all test predictions finite | |
| `torch` | PyTorch version (2.6.0+cu124) | |

The training loss is mse(prediction, log1p(Q)) + 0.01 mse(expm1(relu(prediction)), Q); physical parameters
use a learning rate of 1e-2 (Section 3.5, Table 2). The ABC clamps relu(prediction) at 15 before expm1
(`protocolo`, key `perda`).

### 15.5 `predictions.npz`

| Array | Type and shape | Unit | Meaning |
|---|---|---|---|
| `pred` | float32 (N, 1) | m³/s | predicted discharge at the target hour |
| `target` | float32 (N, 1) | m³/s | observed discharge at the target hour |
| `target_idx` | int64 (N) | | index of the target hour in the fold grid (0 = first hour of the grid); window start plus lookback |
| `target_ts` | int64 (N) | s | UTC seconds of the target hour |
| `pulse_mask` | bool (N) | | True for targets in the pulse mask, left out of the metrics |

N is `n_test_janelas`: every test hour with discharge. Example: Preto, fold 2021, `target_idx` 8,784 to
17,543. GR4H files have no `target_idx` (§17).

### 15.6 `.done` and `.falha_k`

`.done` (JSON, written atomically when a run passes the checks): `id`; `quando` (local time); `segundos`
(duration, s); `nse` (test NSE over the scored hours); `gpu` (card); `epochs_trained`; `model_type`; `seed`;
`lookback`; `data_path`; `fold_sha256` (SHA-256 of the fold file read); `saida` (absolute output folder). In
the I0 rows (`cmd`), which the executor accepts when the product file exists, `nse` is 0.0 and `gpu`,
`epochs_trained` and `model_type` are null; the I0 values are in `i0.json` (§16).

`.falha_k` (k = 1 or 2): `id`, `quando`, `motivo` (reason), `segundos`. A run is repeated once after a
failure; two markers make the failure definitive (the docstring of `executor.py` names a `.falha_definitiva`
marker, which was never written). Reasons the executor can record: `código de saída N` (process exit code N),
`sem results.json`, `results.json ilegível` (unreadable), `NSE não finito`, `previsão não finita`, `lotes
pulados acima de 1%` (more than 1% of batches skipped), `sem predictions.npz`, and `código N` for `cmd` rows.
Recorded: `código de saída 1` in 15 markers and `código de saída 4294967295` (0xFFFFFFFF) in the one of
`jg/fold_2021/ABC_transformer/seed42`, which completed when repeated.

### 15.7 Executor logs and quarantine manifest

`runs/_executor_{preto,jg,teste_par,teste_t0b}.log`: one line per event (start, completion with duration,
NSE and epochs, failure, end of list), prefixed by local time.

`quarentena_egpu_2026-12-05/manifesto.json`: on 5 December 2026, while the driver of the RTX 2000 card used
for the Jacaré-Guaçu reported errors, 13 Jacaré-Guaçu runs of seed 44 failed twice; their files were set aside
and the runs were repeated with seed 44 on the same card (Supplement S8). Keys: `quando`, `motivo` (the card fault and its
interval), `janela` (start and end of the set-aside attempts), `lista_sha256`, and `rodadas`, one entry per run
with `id`, `saida`, `marcas` (the failure markers, each with its local time of day) and `arquivos` (`arquivo`,
`bytes`, `sha256` of each set-aside file; 75 files in all). The 13 runs are complete in `runs/`.

### 15.8 Test runs (`runs_teste/`)

Checks made before the grid (Supplement S8, "Reproducibility"), with the same file types as §15.2 plus
`treino.log`:

- `par/`: two 2-epoch LSTM_DUH_Topmodel_PeOnly runs, Preto 2021, seeds 42 and 43, trained at the same time on
  one card (list `teste_par.json`), with `vram_amostras.csv`: `hora` local time, `indice` card index,
  `mem_usada_mb` memory in use as recorded, `util_pct` utilization in percent;
- `t1/`: the run of test T1 with the same configuration, fold and seed 42 (T1 trained every configuration of
  both catchments for 2 epochs with seed 42 before the grid; only this run is distributed); its test NSE equals
  that of seed 42 in `par/`;
- `t0b/LSTM/seed42/`: the LSTM trained by `treinar_cv.py` on the Preto dataset file of version 1.x
  (`dataset_58585000_telem.h5`, not in `cv/`; list `teste_t0b.json`, fold 0), which reproduced the test NSE of
  version 1.x (0.7292888) in 39 epochs (test T0b, `resultados/t0/T0.md`).

## 16. I0 runs

Location: `grade_cv_p1/i0/saida/{bacia}/fold_{Y}/seed{s}/` (35 folders; Jacaré-Guaçu 2019 has seeds 42 and 44
only, because seed 43 of its LSTM_DUH_Topmodel_PeOnly failed). Each holds `.done` (§15.6), `i0.json`,
`treino.log` (the run log, prefixed by local time; with `i0.json`, it records the card of the I0 run, which
`rodadas.csv` leaves empty for the I0 rows) and three prediction files with the arrays of §15.5:
`predictions_padrao.npz`, `predictions_nivel.npz` and `predictions_transportado.npz`.

The arms differ only in the initial mean storage deficit of each window: `padrao` (default), 70 mm in every
unit, as in training; `nivel` (level), the per-unit mean deficit at the start of each hour of a continuous
pass over the training years; `transportado` (carried), the per-unit deficit of the continuous pass at the end
of the hour before the window.

Keys of `i0.json`:

| Key | Meaning |
|---|---|
| `versao`, `status`, `parcial` | code version label, status (`ok`), partial run (False) |
| `bacia`, `ano_teste`, `semente`, `config_checkpoint` | catchment, test year, seed, configuration of the weights used |
| `gpu_name` | card of the I0 run |
| `ambiente` | environment: card, torch, CUDA and cuDNN versions, Python, command line, working folder, `inicio` and `fim` (local time), same card as the training, determinism settings |
| `codigo` | SHA-256 of the code files and of the model package |
| `checkpoint` | folder, SHA-256 of `best_model.pt` and `predictions.npz`, training card and torch, epochs, best validation NSE, `.done` |
| `dados` | fold file, its SHA-256, agreement with `folds.json` and `.done`, number of units |
| `portao` | gate: the default arm reproduces the trained run's test predictions (windows, targets, times, mask and NSE) before the arms run |
| `registro` | record of the continuous pass: grid hours, first and last hour, hours of the pass (it ends at 2025-12-31 09:00 UTC, the last hour with rainfall), hours cut at the end |
| `unidades_cobacia` | unit codes in model order |
| `aquecimento` | warm-up: start of the pass, `s0_mm` (initial deficit, 70 mm), hours before the first window and before the first target, first window and first target (UTC) |
| `provas` | checks A, B and C that the pass reproduces the model state (tolerances: deficit 0.001 mm, effective rainfall 0.0001 mm/h) |
| `controles` | controls: the default arm equals the trainer's evaluation bit for bit; 70 mm set explicitly equals the default; predictions finite |
| `parametros` | TOPMODEL values used: `m_mm`, `T_0_mm_h`, `sigmoid_temp`, `et_scale_mm`, `S_bar_init_mm`, `S_bar_min_mm`, `S_bar_max_mm`, and the `learned_params` of the trained run |
| `nivel` | definition and values of the level arm: training years, hours used, per-unit level (mm), unit and area-weighted means, saturated area fraction (`a_sat_area`) at the level and at 70 mm |
| `transportado` | definition and summaries of the carried arm: deficit at window start across units, share of windows above 70 mm and above the level, saturated fraction at start, the same by month of the target in local time (`por_mes_do_alvo_utc3`) and the share of unit-hours at the deficit bounds (`batente`) |
| `arquivos` | SHA-256 of the output files (`estado_i0.npz` is not distributed) |
| `configuracoes` | names of the three arms |
| `tempos_s` | durations of each phase, s |
| `vram_pico_mb` | peak GPU memory, MiB |

## 17. GR4H

Location: `grade_cv_p1/gr4h/`. Calibration by `run_gr4h_airgr_cv.R` (airGR, Michel's calibration on the NSE;
the first 8,760 h of the input are warm-up; the calibration target is set only in the training hours with
discharge outside the pulse mask). Inputs and outputs of the R script are in mm/h: area-weighted rainfall and
PET, and the discharge converted as Q x 3.6 / total area. Per fold, `saida/{bacia}/fold_{Y}/` holds:

| File | Content |
|---|---|
| `params.json` | `X1`, `X2`, `X3`, `X4`: the four GR4H parameters as returned by airGR, units as recorded (the files do not state them); `NSE_calibracao` (calibration NSE); `tempo_calibracao_s` (s); `area_km2` (total area); `n_horas_teste` (test hours with discharge); `n_horas_fora_mascara` (scored test hours) |
| `params_r.txt` | the same parameters, NSE and time as written by R |
| `sim_continua.csv` | `"Dates"` (UTC hour, written without zone) and `"Qsim_mm"` (simulated discharge, mm/h), from the end of the warm-up to the last hour of the input |
| `predictions.npz` | `pred` and `target` (m³/s; `pred` = `Qsim_mm` x `area_km2` / 3.6, written by `finaliza_gr4h_cv.py`), `target_ts`, `pulse_mask`; no `target_idx` |

`saida/{bacia}/fold_{Y}.log` is the R console log of the calibration. `metricas_gr4h_cv.csv` gathers `bacia`,
`ano`, `nse`, `kge` and the content of `params.json` for the 12 folds; `erros.json` is an empty list. The GR4H
inputs (`gr4h/entrada/`) are regenerated by `make_gr4h_input_cv.py`.

## 18. Consolidated results

Location: `grade_cv_p1/resultados/`, written by `consolida_cv.py`. The column `provisorio` is `False` in every
row (final mode). Metric names are defined in §20.

### 18.1 `rodadas.csv`

One row per run (867). Columns: `provisorio`; `id`; `bacia`; `ano` (test year); `nome` (configuration);
`semente` (empty for GR4H); `estado` (`ok` or `falhou`); `gpu_name` (empty for the 105 I0 rows, the 12 GR4H
rows and the 3 failures); `s_tc` (learned `tc_scale`) and `massa_fora_240h` (area-weighted share of the
unit-hydrograph mass beyond 240 h), filled in the 276 completed grid runs with routing and empty in all other
rows, the I0 rows included; the 18 metrics of §20 (empty for the 3 failures);
`n_horas` (scored hours); `n_dias_jul_out` and `n_dias_jul_out_i0b` (days in the July to October biases).
Seeds: 42 (291 rows), 43 (276), 44 (279), 45 (9).

### 18.2 `painel_por_ano.csv`

One row per catchment, test year and configuration with `semente` `media` (the mean of the seed metrics; 303
rows) and one with `semente` `conjunto` (the metrics of the mean prediction of the seeds; 291 rows, none for
GR4H). Columns: `provisorio`, `bacia`, `ano`, `config`, `semente`, `n_sementes` (3; 1 for Phys_DUH_Topmodel,
the Jacaré-Guaçu LSTM_DUH_Topmodel_PeDist and GR4H; 2 for the three I0 arms of the Jacaré-Guaçu in 2019), and
the 18 metrics. 594 rows.

### 18.3 `efeitos_por_ano.csv`

One row per contrast, catchment, test year and metric (4,410 rows; 216 per contrast, 90 for D3): `provisorio`,
`contraste`, `A`, `B`, `bacia`, `ano`, `metrica`, `efeito` (A minus B, mean over paired seeds), `n_sementes`,
`sementes` (space-separated seeds paired: `42 43 44`; `42 44 45` in the 8 contrast-years where seed 45 replaced
43; `42 44` in the I0 contrasts of the Jacaré-Guaçu in 2019; `42` in PD1 and PD2 of the Jacaré-Guaçu, where
LSTM_DUH_Topmodel_PeDist has one seed).

### 18.4 `familia_principal.csv`

The NSE statistics of the 11 contrasts with a test (C1 to C5, D1 to D4, PD1, PD2). For each catchment
(`preto_`, `jg_`): `k` (test years), `media` (mean effect), `ic90_inf` and `ic90_sup` (90% interval by
inversion of the permutation test), `p` (exact sign-permutation test, two-sided), `anos_favoraveis` (years
with an effect favouring A) and `tost_p` (equivalence test against the margin). Synthesis across catchments:
`sintese_estimativa`, `sintese_ic90_inf`, `sintese_ic90_sup`, `sintese_p_principal` (mean of the two catchment
means, calendar year as unit), `sintese_p_doze` (mean of the twelve catchment-years), `sintese_equivalente`
(equivalence by inversion). `p_holm`: Holm-adjusted p of C1 to C5; `leitura`: verdict (`inconclusivo`,
inconclusive, for C1 to C5); both are empty in the D and PD rows. In the D3 row the `jg_` columns are empty.
Column `tipo` is the group of §3.1.

### 18.5 `tab3_preto.csv`, `tab3_jg.csv` and the `.tex` files

Rows of Table 3 per configuration: `provisorio`, `config`, `grupo` (`principal`, `descritivo`, `fisica_pura`
physics only, `janela_720`, `extra`), `k_anos`, `anos` (space-separated test years), `n_rodadas`,
`sementes_por_ano`, `nse`, `lognse`, `kge`, `pbias`, `fhv`, `flv`, `abs_pbias_jul_out` (means over runs),
`nse_conjunto` (NSE of the seed ensemble; empty for GR4H), `delta_nse_lstm` (NSE effect against LSTM), its 90%
interval `ic90_inferior` and `ic90_superior`, `anos_favoraveis`, `k_delta`, `sementes_delta_por_ano`,
`pares_recusados_delta`, `pares_sem_reposicao_delta`. In the LSTM row the delta columns hold the character
U+2014 (no contrast with itself). `familia_principal.tex`, `painel_por_ano_nse_{preto,jg}.tex` and
`tab3_{preto,jg}.tex` are LaTeX renderings of the same tables.

### 18.6 Checks

- `t0/T0.md` and `t0/diff_treinar_cv_contra_21_train.diff`: test T0, the difference between `treinar_cv.py`
  and the trainer of version 1.x, and the hashes of the vendored package.
- `t2b/`: test T2b, the unit-hydrograph mass inside the 240 h window (Section 3.2.3), computed with s_tc in
  {1, 2, 2.8, 5} and sigma 3 h. `t2b_iuh.csv`: `bacia`, `tc_tipo` (base or Manning Tc), `s_tc`, `cobacia`,
  `area_km2`, `tc_h`, `tc_efetivo_h` (h), `n_bins` (hourly bins of the unit hydrograph), `frac_240h` (mass in
  the first 240 bins), `frac_240h_massa_total`, `massa_dentro_n_bins`, `pico` (peak ordinate), `t_pico_h` (h).
  `t2b_resumo.csv`: per `tc_tipo`, `bacia` and `s_tc`: `n_unid`, `n_bins`, `min`, `mediana`, `max` of the
  fraction, `abaixo_099` and `abaixo_095` (units below 0.99 and 0.95), `min_massa_n_bins`, `tc_max_h`,
  `tc_efetivo_max_h`. `RESUMO_T2B.md` is the summary in Portuguese.
- `numeros_artigo.sha256`: SHA-256 of `numeros_artigo.json` and of the other output files of the
  consolidation.

## 19. `numeros_artigo.json`

The machine-readable record of the consolidation (23 top keys). Translation and content:

| Key | Content |
|---|---|
| `descricao` | description |
| `provisorio` | False (final mode) |
| `bloqueantes` | blocking problems; empty |
| `plano` | path and SHA-256 of the analysis plan `ANALISE_PLANO.md` and of its clarifications `ANALISE_PLANO_ESCLARECIMENTOS.md`, both checked against the distributed files |
| `ambiente` | versions: Python 3.14.1, numpy 2.5.5, scipy 1.18.1, h5py 3.16.0, the analysis package `p1nv` 0.1.0; torch not loaded |
| `argumentos` | arguments of the consolidation (`runs`, `listas`, `base_extras`, `extras`, `provisorio`) |
| `definicoes` | definitions (in Portuguese) of the scored hours, each metric, the ensemble, the effect, the favourable years, the tests, the intervals, equivalence, Holm, the verdict rule, the PeDist reading and the unit-hydrograph replica (§20) |
| `constantes` | constants: equivalence margins (`nse` 0.047, `lognse` 0.035, `abs_pbias_jul_out` 8 points) and the NSE margins of the sensitivity; `alfa` 0.05; `nivel_ic` 0.9; base and replacement seeds; `limite_pulados` 0.01; `min_horas_dia` 18; July to October months; `janela_h` 240; `limiar_s_tc_jg` 2.8; `tolerancia_t3`; the contrast lists (`familia`, `descritivos_com_p`, `pedist`, `descritivos`, `contrastes_extras`, `bacias_do_contraste`) and the specification of the nine extra configurations |
| `referencias` | per catchment and test year: fold file, SHA-256 (checked against `folds.json`), hours with discharge, masked hours, scored hours and number of units |
| `cobertura` | coverage: `grade` (the grid configurations per catchment: Preto 18, Jacaré-Guaçu 15), `extras` (the nine extra configurations), `rodadas_na_grade` (570), `fora_da_lista` (run folders found in `runs/` that no list names, replacement seeds aside; empty) and `listas_ignoradas` (the 216 ABC and I0 rows of `preto.json` and `jg.json`, with the reason "tipo ou bacia fora da grade", type or catchment outside the grid; these runs enter as extras) |
| `problemas` | missing, failing, invalid and unpaired runs; `falhas_definitivas` holds the 3 definitive failures |
| `reposicoes` | the 11 seed replacements (8 contrast-years and 3 configuration cells) |
| `lotes_pulados` | runs with skipped batches (none) and the limit |
| `conferencias` | T3 (test NSE recomputed from `predictions.npz` against `results.json`, 567 runs, largest difference 1.4e-7) and the unit-hydrograph replica against `t2b/t2b_iuh.csv` (8 cases, 3.6e-7) |
| `holm_familia_nse` | Holm correction over the NSE synthesis of C1 to C5 (m = 5) |
| `leituras_familia` | verdict of C1 to C5 with its components |
| `pedist` | the PeDist reading per catchment (PD1 and PD2) |
| `tab3` | the rows of Table 3 (§18.5) |
| `contrastes` | the 21 contrasts: definition, per metric and catchment statistics, synthesis and pairing |
| `por_config_ano` | per catchment, configuration and test year: seeds, replacements, mean metrics |
| `parametros_aprendidos` | summary of the learned parameters per catchment and configuration; `jg_s_tc_acima_de_2_8` (the 9 Jacaré-Guaçu runs with s_tc above 2.8, Section 4.5); `t2b_referencia` (rows of the T2b summary) |
| `rodadas` | the 570 runs of the grid: identification, status, card, epochs, parameters, SHA-256 of `predictions.npz`, hours, skipped batches, the 21 metric values, 16 checks against the fold and `results.json`, learned parameters and unit-hydrograph summary |
| `extras_rodadas` | the 297 extra runs (ABC, I0, GR4H), with the same keys; `camada` is null, and the set of checks depends on the run type (15 in the ABC runs) |

## 20. Metrics

Definitions as stored in `numeros_artigo.json` (`definicoes`; Section 3.6 and Supplement S11). o is the
observed and s the simulated discharge over the scored hours: test-year hours with finite discharge outside
the pulse mask.

| Name | Definition |
|---|---|
| `nse` | 1 - sum((o - s)^2) / (sum((o - mean(o))^2) + 1e-10) |
| `kge`, `r`, `alpha`, `beta` | KGE = 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2), with r the correlation, alpha = std(s) / (std(o) + 1e-10) (ddof 0) and beta = mean(s) / (mean(o) + 1e-10) |
| `lognse` | NSE of ln(Q + eps), eps = 0.01 mean(o) |
| `pbias` | 100 (sum(s) - sum(o)) / (sum(o) + 1e-9), % |
| `fhv` | bias of the top 2% of each sorted series, % |
| `flv` | Eq. S1: bias of the lowest 30% in ln(x + 0.001), % |
| `flv_y` | Eq. S2 (Yilmaz et al., 2008, Eq. A4); null when undefined |
| `abs_*` | absolute value of the signed metric (lower is better) |
| `pbias_jul_out` | PBIAS of daily means, UTC days with at least 18 scored hours, months 7 to 10 |
| `pbias_jul_out_i0b` | sensitivity: local days (UTC-3) with at least 18 hours, masked hours included, local months 7 to 10 |
| `n_horas`, `n_dias_jul_out`, `n_dias_jul_out_i0b` | scored hours; days entering the two July to October biases |

Tests: exact two-sided sign-permutation test with the test year as unit; 90% intervals by inversion of the
permutation test; equivalence by TOST per catchment and by inversion in the synthesis, with the margins of
`constantes`.
