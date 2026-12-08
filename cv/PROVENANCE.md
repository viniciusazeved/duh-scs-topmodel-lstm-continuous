# Provenance of the processed datasets

This document records how the processed per-sub-catchment datasets of the two catchments were assembled: the
Preto River at Manuel Duarte (ANA 58585000, `cv/preto_dados/`) and the Jacaré-Guaçu River (ANA 62776800,
`cv/jg_dados/`). The contents of the datasets are described in `cv/DATA_DICTIONARY.md`. The numbers of Sections 2
and S2 of the manuscript are mapped to files and scripts in `cv/NUMBERS_PROVENANCE.tsv`, and the small outputs
that support them are in `cv/provenance_outputs/`.

The code listed here is a record of how the data were assembled, kept as it ran. It does not run from this
package: it needs the raw records of the providers, which are not redistributed (ANA, the SIBH database of the São
Paulo state water agency, SP Águas, formerly DAEE, INMET and MSWEP), the credentials of the ANA HidroWebService and
of Google Earth Engine, inputs from earlier projects of the first author (Section 8) and the absolute paths of the
workstation where it ran. Comments, docstrings, messages and file names are in Portuguese, as written. All runs took
place on 21 and 22 November 2026.

## 1. Folders

| Folder | Files | Content |
|---|---:|---|
| `cv/preto_dados/codigo/` | 67 | Preto chain: stages 1 to 4 at the root (42 files); the final forcing V2c_P and its folds in `v2c/` (25) |
| `cv/jg_dados/codigo/` | 87 | Jacaré-Guaçu chain: stages 1 to 4 at the root (44); step 1, with the SIBH series, in `degrau1/` (13); the forcing V2c in `v2c/` (13); the final forcing V2c3 and its folds in `v2c3/` (17) |
| `cv/portao_JG/codigo/` | 15 | data gate of the second catchment: downloads from ANA, hourly discharge, rating curve and scale screening, rain-gauge counts and verdict |
| `cv/portao_JG/usinas_pulsos/codigo/` | 8 | study of the operational pulses of the small hydropower plant upstream of the Jacaré-Guaçu gauge |
| `cv/auditoria_final/` | 31 | final audit of the two forcings, independent and read-only |

The 208 files are Python; these folders hold no R code. Apart from the redactions of Section 2, each file is byte
for byte the file that ran. The modules `*_lib.py`, `chuva_comum.py`, `chuva_preto.py`, `forcantes_proj.py`,
`c3_preto.py`, `comum.py`, `aceit.py`, `v2_proprio.py`, `series.py` and `pulsos_comum.py` are imported by the
scripts; the order in which the scripts ran is given in Section 4. The construction followed written criteria, with
dated amendments, several of them made after the data were inspected and all of them before any model was run; the
criteria, the rule files and the run notes are working notes in Portuguese and are not included. Section 6 gives
the rules.

In the code, `D:\Artigo_JOH\artigo_simulacao\nova_versao` is the working root of the chains: its folders
`preto_dados`, `jg_dados` and `auditoria_final` correspond to `cv/preto_dados`, `cv/jg_dados` and
`cv/auditoria_final`, and `D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG` corresponds to
`cv/portao_JG`. In `cv/preto_dados/codigo/v2c/`, `origem/jg_dataset_lib.py` (its `vazao_horaria_bruta` is used by
the A4 test) and `origem_jg/c3_lib.py` (used only to check the Preto implementation of C3 against that of the
Jacaré-Guaçu) are byte copies of Jacaré-Guaçu modules.

## 2. Redactions

Before the files entered the repository, personal and machine-specific paths and the identifier of the Earth
Engine project were replaced by four markers:

| Marker | Stands for | Replacements |
|---|---|---:|
| `<CABRA_H_ROOT>` | root folder of the CABra-H project of the first author, which holds the ANA client, its credential file (a dotenv file) and the CABra-H rasters, polygons and tables | 39 |
| `<GEE_PROJECT>` | the Google Earth Engine cloud project passed to `ee.Initialize` | 7 |
| `<TEMP>` | a temporary folder of the working sessions | 5 |
| `<USER_HOME>` | the user folder of the workstation | 3 |

The 54 replacements, in 27 files, are listed in `cv/PROVENANCE_REDACTIONS.tsv` (file, line, marker). Paths on
drive `D:` carry no user name and were kept, because they show where each input was read. No credential is
written in the code: the ANA client reads it at run time from the dotenv file of the CABra-H project.

## 3. Conventions shared by both chains

- Time. The hourly grid is in UTC, with each value labeled at the start of its hour. Local time is UTC-3, fixed,
  without daylight saving. The conventional rain gauges are read at 07:00 local time, and their day D runs from
  07:00 of D-1 to 07:00 of D, local time.
- ANA telemetry and 15-min discharge files. Timestamps are read as local time (UTC-3) and converted to UTC. Hourly
  rainfall is the sum of the non-null `Chuva_Adotada` values within the UTC hour. Hourly discharge is the mean of
  the 15-min readings whose converted timestamp falls in [t, t + 1 h); one reading suffices, and a repeated
  timestamp keeps its first reading.
- Units, grids and periods:

| | Preto (58585000) | Jacaré-Guaçu (62776800) |
|---|---|---|
| Sub-catchment units | 182, with 3,117.13 km² | 137, with 2,431.65 km² (ANA inventory: 2,430 km²) |
| Projected CRS for distances and areas | EPSG:31983 | EPSG:31982 |
| Forcing grid (UTC) | 2020-01-01 00:00 to 2025-12-31 23:00, 52,608 h; 2020 is lead-in | 2016-01-01 00:00 to 2025-12-31 23:00, 87,672 h |
| Discharge used | 2021 to 2025 | 2017 to 2023 |
| Folds | test year Y from 2021 to 2025; validation in Y + 1 (2025 validates in 2021); training in the other three years | test year Y from 2017 to 2023; validation in Y + 1 (2023 validates in 2017); training in the other five years |

- Units. Both catchments follow the rule of the CABra-H project (its scripts 19 and 20): the ottobasins of the
  BHAE_CN2022 layer are clipped by the ANADEM polygon of the gauge, and the border remnants are merged into the
  neighbour with the longest shared boundary. In the Preto, the clip gives the same 245 pieces as version 1, and
  the merge of 63 remnants gives the 182 units (`mapa_pecas_unidades_58585000.csv` maps the pieces to the units).
- Folds. Each split keeps the whole forcing grid and the discharge only in the years of the split (missing
  elsewhere). Unlike the thesis folds from which the rule comes, no 240-h gap of missing values separates
  non-contiguous training years. The base file `dataset_<gauge>_v2.h5` keeps a chronological train, validation and
  test partition only to keep the keys of the version 1 files; the experimental design is the folds.
- The conventional day of 1 January 2026 is not in the series used, so the rainfall of the last 14 hours of both
  grids (2025-12-31 10:00 to 23:00 UTC) is missing; no hour with discharge is affected.
- "P1" in the code is the earlier single-catchment study of the Preto. Here, "version 1" means versions 1.x of this
  package (scripts in the git tag `v1.1.0`; Zenodo record of version 1.1.0, https://doi.org/10.5281/zenodo.23404030),
  and "the thesis" means the experiments of the first author's thesis that later rebuilt the Preto rainfall with
  quality control (`chuva_qc`, with the V1 and V2 forcings of the Preto) and its yearly folds (`cv_anual`).

## 4. Order of the chains

V1 is the hourly interpolation of the telemetric gauges, and V2 rescales it to the daily volume of the
conventional gauges (Section 6.3). The code names each pass of the rainfall: V2 of stage 3 (in the Preto, V2_P),
V2_deg1 (step 1 of the Jacaré-Guaçu), V2c (source rule and C2), V2c3 (V2c with C3) and, in the Preto, V2c_P
(source rule, C2 and C3).

### 4.1 Preto (58585000), 22 November 2026

The Preto chain reuses the code of the Jacaré-Guaçu chain. Its libraries are the Jacaré-Guaçu libraries with only
the docstring and the block of constants changed (paths, gauge code, periods), with the syntax tree checked equal,
except `chuva_lib.py`, which is a byte copy, and `dataset_lib.py`, which also changes the two functions that read
the discharge (`leituras_15min` and `vazao_alvo`). `chuva_preto.py` holds what is specific to the Preto and only
calls the functions of `chuva_lib.py`.

1. Stage 1, static attributes. `c00_copiar_origem.py` (copies the reference code to `origem/` and writes
   `estaticos_lib.py`), `c01_copiar_insumos.py` (copies of the CABra-H rasters, polygon and table rows),
   `e01_unidades.py` (units, and map from the 245 pieces of version 1), `e02_cn.py`, `e03_tc.py`, `e04_twi.py`
   (each with a gate on the 245 pieces), `e05_monta.py` (`estaticos_58585000.h5`, table and GeoPackage),
   `e06_conferencias.py`, `e07_manifesto.py`.
2. Stage 2, PET and IMERG. `c02_copiar_origem_etapa2.py` (writes `forcantes_lib.py`), `f01_extrai_p1_245.py`
   (Earth Engine extraction on the 245 pieces of version 1, one stack per month), `f02_portoes_245.py` (gates G1 to
   G3 of the reproduction of version 1; the first run failed G1), `f01b_t2m_por_projecao_245.py` (temperature
   again, with one stack per projection, through `forcantes_proj.py`), `f02_portoes_245.py --rota-t2m
   t2m_centroide_por_projecao` (second run), `f03_extrai_182.py`, `f04_etp_182.py`, `f05_imerg_182.py`,
   `f06_monta_forcantes.py` (`forcantes_58585000.h5`), `f07_manifesto.py`.
3. Stage 3, rainfall V2_P. `c03_copiar_origem_etapa3.py` (copies `chuva_lib.py` and writes `chuva_comum.py`),
   `v01_telemetria_2020.py` and `v02_convencionais_2020.py` (only 2020 is downloaded; 2021 to 2025 use the copies
   of the rain-gauge series kept by the thesis), `v03_portao_245.py` (gate: on the 245 pieces of version 1, the
   library reproduces the thesis V1 and V2 of 2021 to 2025 with a difference of 0.0), `v04_v1_v2_preto.py` (QC in
   two windows spliced at 2021-01-01 00:00 UTC, a gate on the splice, and V1 and V2 on the 182 units),
   `v05_grades_gee.py` (daily CHIRPS and ERA5-Land), `v05b_mswep.py` (not included, Section 11),
   `v06_aceitacao.py`, `v07_conferencias.py`, `v08_relatorio.py`, `v09_manifesto.py`.
4. Stage 4, dataset. `c04_copiar_origem_etapa4.py` (writes `dataset_lib.py`), `d01_vazao_preto.py`
   (`vazao_58585000_horaria.csv`), `d02_pulsos_preto.py` (pulse mask; no event detected), `d03_monta_dataset.py`,
   `d06_portao_dataset.py`, `d04_carga_folds.py` (the data class of the trainer loads the folds, and the models run
   forward and backward on the CPU), `d07_manifesto.py`. The folds of this stage use V2_P and are not in the
   package.
5. V2c_P, in `v2c/`: `c00_copia.py` (copies and their differences), `w00_fonte.py` (source rule; it does not
   trigger in the Preto), `w01a_confere_testes.py` (the functions of the C2 tests reproduce, in the Preto, the
   day-alignment diagnostic from which the rule came), `w02_portao.py` (runs `w01_construcao.py --sem-regra` and
   `w03_aceitacao.py` in temporary folders and checks that they reproduce V2_P bit for bit),
   `w01_construcao.py` (C2, C3 in `c3_preto.py`, and V2c_P), `w03_aceitacao.py`, `w04_relatos.py` (day test,
   support check and fractions by hourly pattern), `w05_conferencias.py`, `w06_folds.py` (runs the copies in
   `etapa4/` with V2c_P), `w07_compara_v2p.py`, `w09_manifesto.py`. `diag_lib.py`, `c2_lib.py` and `fonte_lib.py`
   are function-by-function copies from the Jacaré-Guaçu code, with the syntax tree checked equal by `c00_copia.py`.
   Outputs: `cv/preto_dados/chuva_v2c/` and `cv/preto_dados/dataset_v2c/`.

The earlier Preto datasets, built by the version 1 script `01_vazao_eda.py`, label the local clock hours of the
discharge as UTC; the new series satisfies Q_new(t + 3 h) = Q_earlier(t) in all hours with data.

### 4.2 Jacaré-Guaçu (62776800), 21 and 22 November 2026

1. Data gate, `cv/portao_JG/codigo/`, 21 November. Downloads: `s01_inventario.py`, `s01b_vizinhos_fluvio.py`,
   `s02_telemetria.py`, `s03_fluvio_convencional.py`, `s04a_postos_chuva.py`, `s04b_chuva_convencional.py`.
   Analyses, in the order they ran: `s05a_horario.py`, `s05b_fluvio_tabelas.py`, `s05e_medicoes_vs_curva.py`,
   `s05c_escala.py`, `s05d_quebra_2024.py`, `s06_chuva_contagem.py`, `s08_resultado.py`, `s07_manifesto.py`.
   `comum.py` holds the paths, the ANA client and the recording of every raw call in compressed JSON Lines. The
   gate also screened the Buri catchment, which did not pass.
2. Operational pulses, `cv/portao_JG/usinas_pulsos/codigo/`, 21 November: `u08_niveis_reservatorios.py`,
   `u10_chuva_horaria.py`, `u13_pulsos.py` (detector in `pulsos_comum.py`, series in `series.py`),
   `u14_tabela_usinas.py`, `u15_diario_diel.py`, `u18_resumo.py`.
3. Stage 1, static attributes. `c00_copiar_origem.py`, `j01_ottobacias.py`, `j02_cn.py`, `j03_tc_preto.py`
   (checks that the aggregation per piece reproduces the Tc of version 1, and the candidate method M1, which stopped
   with an error on the CABra-H rasters; kept as record), `j03b_tc_p1_receita.py` (the Tc recipe of version 1),
   `j04_terreno_jg.py`, `j05_tc_jg.py`, `j06_twi.py`, `p01_copia_preto.py`, `c01_copiar_rasters_cabrah.py`,
   `j07_monta.py` (`estaticos_62776800.h5`, the TWI attribute file, the table and the GeoPackage),
   `j08_conferencias.py`. Common functions in `estaticos_lib.py`.
4. Stage 2, PET and IMERG. `c02_copiar_origem_etapa2.py`, `f01_reproduz_pet_preto.py` (the PET of version 1 in
   the Preto, recomputed from its temperature CSV files, without Earth Engine), `f02_reproduz_gee_preto.py` (the
   Earth Engine extraction of this stage on the 245 pieces of version 1, in January 2021 and July 2024, compared
   with the version 1 files), `f02b_e1c_versoes.py` (test E1c of `f02` again, only on the IMERG images that Earth
   Engine had not replaced), `f02c_proveniencia_p1.py` (SHA-256 of the version 1 files read in these
   reproductions), `f03_extrai_jg.py`, `f04_etp_jg.py`, `f05_imerg_jg.py`, `f06_monta_forcantes.py`
   (`forcantes_62776800.h5`).
5. Stage 3, rainfall V2. `c03_copiar_origem_etapa3.py`, `v01_telemetria.py`, `v02_convencionais.py`,
   `v03_reproduz_preto.py` (gate: the generalized `chuva_lib.py` must reproduce the thesis V1 and V2 of the Preto
   within 1e-4 mm/h; the difference was 0.0), `v04_v1_v2_jg.py` (C1, QC, V1 and V2), `v05_grades_gee.py`,
   `v05b_mswep.py` (not included), `v06_aceitacao.py`, `v07_diagnostico_recusa.py`, `v08_relatorio.py`,
   `v09_manifesto.py`. This V2 failed the acceptance tests.
6. Stage 4, dataset. `c04_copiar_origem_etapa4.py`, `d01_vazao_jg.py` (`vazao_62776800_horaria.csv`),
   `d02_pulsos_jg.py` (pulse mask), `d03_monta_dataset.py`, `d06_portao_dataset.py`, `d04_carga_folds.py` (also on
   the Preto fold of 2022 of the thesis, as a control), `d05_pulsos_preto.py` (the same detector on the hourly
   discharge of version 1 in the Preto), `d07_manifesto.py`. These scripts accept `--convencao p1_literal`, a
   variant in the time convention of the version 1 discharge; the package holds only the UTC convention. The folds
   of this stage use the stage-3 V2 and are not in the package.
7. Step 1, `degrau1/`, 22 November: `s00_universo.py`, `s00b_confere_metadados.py`, `s01_baixa_sibh.py`
   (abandoned route: it does not return the old daily readings), `s01b_baixa_historico.py` (route
   `historical_measurements`), `s02_series_sibh.py`, `s03_v2_deg1.py`, `s04_aceitacao_deg1.py`,
   `s05_rede_estavel.py` (informative), `s06a_baixa_inmet.py` and `s06_inmet.py` (informative),
   `s07_manifesto.py`; functions in `deg1_lib.py` and `deg1_pipeline.py`. V2_deg1 failed its criteria; the step
   supplied the SIBH series and the matching of SIBH and ANA gauges that the source rule uses.
8. V2c, `v2c/`: `w01_rede_fonte.py` (network of the source rule, with C1), `w02_construcao.py` (identity checks,
   QC and V1 on the new network, the C2 tests and decision, V2c and a sensitivity variant), `w03_aceitacao.py`,
   `w04_hashes.py`, `w05_conferencia_copia_etapa4.py`, `w06_folds.py` (runs the copies in `etapa4/`),
   `etapa4/d07_manifesto.py`, `w09_manifesto.py`. V2c failed A1, A2 and A3.
9. V2c3, `v2c3/`: `w01_rede_fonte.py`, `w02_construcao.py --sem-c3` into a temporary folder and
   `w02b_portao_reproducao.py` (reproduces V2c byte for byte), `w02_construcao.py` (with C3, `c3_lib.py`, and the
   sensitivity variant without four southern conventional gauges), `w03_aceitacao.py`, `w04_hashes.py`,
   `w05_conferencia_copia_etapa4.py`, `w06_folds.py`, `w07_compara_v2c.py`, `w08_diffs_copias.py`,
   `etapa4/d07_manifesto.py`, `w09_manifesto.py`. Outputs: `cv/jg_dados/chuva/v2c3/` and
   `cv/jg_dados/dataset_v2c3/`.

In both catchments, the static attributes (`estaticos/`) and the PET and IMERG (`forcantes/`) of the package come
from stages 1 and 2, the daily grid series (`chuva/grades/`) from stage 3, and the discharge and pulse mask
(`dataset/`) from stage 4; the rainfall and the folds come from the last pass of each chain. SHA-256 of the final
rainfall forcings, also recorded in the attributes of the folds: V2c_P
`725d467750ef7aa5efb298b364ab059f054b0d06798d5776d57bb6cc021a2c8f`, V2c3
`8fe9da6f02bf5ab7b6415325e4aa5c4e916136ee4ded83be3a010b93972ef918`.

### 4.3 Final audit, 22 November 2026

After C3 and V2c_P, an independent agent examined the final forcings of both catchments with its own code,
read-only. `a00_estrutura.py` to `a04_inventario.py` inspect the structure of the files; `b01_base.py` checks the
hashes and reproduces the inverse-distance volume; `b02` to `b06` go through the fixed list of Section 6.6 (b02:
item d; b03: items a and b, with an independent rerun of C3; b04: items c, f, g and h; b05: item e; b06: the folds
against the final forcings); `b07` to `b23` detail the findings and measure the effect of each defect (Table S6
of the Supplementary Information). `comum.py`, `aceit.py` and `v2_proprio.py` are the auditor's own functions,
including a reconstruction of V2 from the daily volume. The scripts read the project files by absolute path,
including the parquet files of the gauge networks, which are not redistributed, and, outside the project, the ANA
inventory kept by the CABra-H project, the gauge metadata of the thesis and the 15-min discharge file of the Preto;
they write to `saidas/` next to them. They were written in a temporary folder and copied, with their outputs, into
the project; the outputs cited in the manuscript are in `cv/provenance_outputs/auditoria_final/`.

## 5. Sources

| Source | Access | Used for | In the package |
|---|---|---|---|
| ANA HidroWebService, `https://www.ana.gov.br/hidrowebservice/EstacoesTelemetricas` | account, through the `cabra_h` client | inventory; telemetric rainfall, stage and discharge; daily conventional rainfall; conventional stage and discharge, rating curves, discharge measurements and cross sections (gate) | derived series only |
| SIBH of SP Águas, `https://cth.daee.sp.gov.br/sibh/api/v1/` | public | station prefixes and historical daily series (`historical_measurements`) | derived series only |
| INMET, `https://portal.inmet.gov.br/uploads/dadoshistoricos/` | public | automatic stations near the Jacaré-Guaçu (informative) | no |
| Google Earth Engine | account and cloud project | ERA5-Land hourly 2-m temperature (`ECMWF/ERA5_LAND/HOURLY`), IMERG V07 (`NASA/GPM_L3/IMERG_V07`), CHIRPS (`UCSB-CHG/CHIRPS/DAILY`), ERA5-Land daily (`ECMWF/ERA5_LAND/DAILY_AGGR`), TerraClimate (`IDAHO_EPSCOR/TERRACLIMATE`, check of the PET and actual evapotranspiration for the scale of the water-balance acceptance test), MOD16A2GF version 6.1 (`MODIS/061/MOD16A2GF`, actual evapotranspiration for the same scale), MapBiomas Collection 9 (land use of 2022) | derived series only |
| MSWEP | hourly files kept by version 1 | acceptance tests from 2021 | annual and June-to-September catchment totals only, in the acceptance summaries (see `LICENSE-DATA.md`) |
| ANA public telemetry service (`telemetriaws1.ana.gov.br`), ANEEL registers (SIGEL, SIGA) and the SNISB dam register | public | pulses study (reservoir levels and upstream plants) | summary tables only (`cv/provenance_outputs/usinas_pulsos/`) |
| BHAE_CN2022 layer (`D:\Tensor_Hydro`) | earlier project | ottobasins and curve number | derived attributes |
| ANADEM DEM and CABra-H rasters, polygons and tables (`<CABRA_H_ROOT>`) | earlier project | units, Tc and TWI routing | derived attributes |
| Version 1 and the thesis (Section 8) | earlier projects | Preto discharge, rain-gauge series of 2021 to 2025, reproduction gates | derived series only |

Earth Engine reprocesses its collections. Three facts were recorded during the extractions:

- In January 2024, the hourly ERA5-Land images change grid (x origin of -180.05 in the first 251 images and
  -360.05 in the next 493). A monthly stack is reduced on the projection of its first band, so points near a pixel
  edge fall in the neighbouring pixel. In the Preto, the first run of gate G1 failed for this reason, and the
  temperature was extracted with one stack per projection (`forcantes_proj.py`), which matches the image-by-image
  reduction of version 1. The Jacaré-Guaçu forcing had been extracted before and was not redone: in January 2024,
  outside its discharge years, 2 of its 137 units keep temperatures up to 0.93 K away from the image-by-image
  reduction, and the catchment-mean PET of that month would change from 5.0759 to 5.0771 mm per day.
- On 18 September 2026, Earth Engine replaced the IMERG image of the first half hour of each month up to August
  2023 (44 images from January 2020 in the Preto period; in the Jacaré-Guaçu, from January 2016). The new datasets
  use the current images.
- IMERG of October to December 2025 (4,416 half hours) was still flagged as provisional at extraction.

## 6. Rules

The rules below come from the criteria and the rule files of the chains. Section S2 of the Supplementary
Information describes the rules for the conventional gauges as the first (C1), second (source rule), third (C2)
and fourth (C3) rules, and gives the counts in Tables S3 to S6.

### 6.1 Static attributes and forcings

- Curve number: `CN2.ANA_med` of BHAE_CN2022, weighted by the clipped area of the pieces of each unit (the source
  of `cn_2022` in version 1).
- Tc: the recipe of version 1, found in the ArcGIS notebook that produced its raster. Slope in percent (Horn) of the
  raw DEM; area term equal to the square root of the slope times the square root of the flow accumulation;
  velocity V = 0.2 term^0.8 / (catchment mean of the term)^0.8, limited to 0.02 to 3 m/s; Tc is the downstream flow
  length weighted by 1/V. It is re-implemented (`tc_p1`, `flowlength_arcgis` in `estaticos_lib.py`) with the D8
  routing of WhiteboxTools on the CABra-H rasters (ANADEM DEM with a 500-m buffer, `fill_depressions_wang_and_liu`,
  `d8_pointer`). On the 245 pieces of the Preto, this form gives, against version 1, a Pearson correlation of
  0.982 per pixel and 0.992 per unit, with a ratio of 0.962.
- Tc with Manning: Tc times n/0.035 per pixel, with the seven classes and coefficients of version 1 on MapBiomas
  Collection 9 for 2022, downloaded through Earth Engine.
- TWI: `twi.py` of version 1, with tan β floored at 1e-3 and 20 fixed classes of width 1.5 between -5 and 25, on
  the CABra-H rasters in both catchments.
- PET: Hargreaves-Samani, 0.0023 Ra (Tmean + 17.8) (Tmax - Tmin)^0.5, with Tmin, Tmax and Tmean of the UTC day
  from the hourly ERA5-Land temperature at the unit centroid and Ra (FAO-56, in mm per day) from the latitude of the
  centroid and the day of year, by the functions of version 1; the hourly value is the daily value divided by 24.
- IMERG: half-hourly mean over the unit polygon at a 1,000-m scale, with the unit centroid where the polygon gives
  no value; the hourly value is the mean of the two half hours, and remaining gaps become zero, as in version 1.

### 6.2 Quality control of the telemetric gauges (R0 to R4)

The rules and thresholds of the quality control that the thesis defined for the Preto, unchanged, in both
catchments; only the year count of R4 was generalized. The reference of each telemetric gauge is the inverse
distance squared interpolation (distances floored at 500 m) of the 8 nearest conventional gauges, excluding the
gauge of the same code; a conventional month is valid with 28 days or more, and there is no reference with fewer
than 3 valid neighbours. Flagged values become missing, never zero.

- R0: hourly value above 305 mm/h.
- R1: month with at least 50% of the hours, a total above 3 times the reference and an excess above 50 mm; the
  whole month is removed.
- R2: month with at least 80% of the hours, a reference above 40 mm and a total below 0.2 times the reference; the
  whole month is removed.
- R3: hour above 50 mm/h while the 3 nearest telemetric gauges with data stay below 20% of it within 1 h, and the
  daily total of the gauge exceeds 3 times the daily conventional reference; the hour is kept when the conventional
  gauge of the same code, or one within 2 km, recorded at least one third of that daily total.
- R4: a year is valid with at least 80% of the hours and 9 months with a reference; the series is removed when its
  annual total exceeds 2.0 times the reference in at least max(3, ⌈0.6 n⌉) of its n valid years (n of 3 or more),
  or in all of them when n is 1 or 2.
- Date convention: the convention of the network is chosen in the data by the highest median daily correlation
  between telemetric and conventional gauges of different codes within 5 km with more than 200 common days; it
  must give no shift (day D from 07:00 of D-1 to 07:00 of D).
- Preto only: two QC windows keep 2021 to 2025 identical to the thesis construction. The window of 2021 to 2025
  uses the thesis inputs, and its mask applies from 2021-01-01 00:00 UTC; the 2020 window uses the 2020 telemetry,
  the first 10 hours of 2021 and the conventional gauges from 2019-12-01 to 2021-01-07, and its mask applies before
  that instant. The two series that the thesis removed by R4 stay out over the whole period; the other telemetric
  gauges stay in 2020.

### 6.3 V1 and V2

- V1: for each unit and hour, inverse distance squared from the unit centroid (distances floored at 50 m) to the
  telemetric gauges with data in that hour, with weights renormalized and no search radius; an hour with no valid
  gauge is missing.
- Daily volume: for each unit and conventional day, inverse distance squared (distances floored at 50 m) of the
  conventional gauges with a value on that day; missing with fewer than 3 gauges.
- Hourly pattern: f is the daily volume divided by the daily V1. The pattern of V1 is used when the daily V1 is at
  least 1 mm and 0.2 ≤ f ≤ 5; otherwise the hourly pattern of IMERG on that day in the unit, or a uniform
  distribution when IMERG has no rain. A day with at least one hour without any telemetric gauge takes the IMERG
  pattern, or the uniform one, for the whole day and is flagged. Incomplete days at the ends of the grid take a
  volume proportional to their hours (n/24). R0 is applied again after the rescaling.

### 6.4 Rules for the conventional gauges

They act on the daily volume, in this order, before the construction of V2.

1. C1. A conventional series that shares its code with a telemetric gauge leaves the conventional network (daily
   volume, QC reference, R3 pair and date-convention test) when its daily correlation with the telemetry of the
   same gauge (days with 20 h or more of data, after the cap of 305 mm/h) is higher on the local calendar day than
   in the window from 07:00 to 07:00, because it is not a 07:00 reading. The gauge stays as a telemetric gauge.
2. Source rule. Every conventional gauge of SP Águas with a copy in the SIBH (`historical_measurements`) is read
   from the SIBH over the whole period used, and its ANA copy leaves the conventional network (volume, QC reference
   and R3 pair). The copies are matched by the DAEE prefix in the additional ANA code (with its R, M or T suffix) or
   by a distance of up to 200 m; a gauge with conflicting locations stays out. Gauges of SP Águas without a SIBH
   copy, and gauges of other operators, stay with ANA. In the Preto the rule does not trigger: none of its
   conventional gauges belongs to SP Águas, and no SP Águas rain gauge in the SIBH lies within 20 km of its units.
3. C2. Each gauge-year with at least 200 valid days is correlated at lags of -1, 0 and +1 day with two daily
   series of its unit, both summed from 07:00 to 07:00 local time: V1 of the same construction, and IMERG with at
   least 20 hours. A test classes the gauge-year as shifted when the better of the lags -1 and +1 exceeds the correlation
   at lag 0 by at least 0.10 and reaches at least 0.30. The day label D becomes D - k only when both tests class it
   as shifted with the same k; undefined and untested gauge-years stay as they are. At the edge of a year, a value
   that would leave the year is discarded, and a day left without a value stays missing unless the neighbouring
   year receives the same k. QC, C1 and V1 are not redone after C2.
4. C3. A daily value V above 100 mm at gauge s on day D becomes missing when the three conditions hold: (a) each of
   the 3 nearest conventional gauges of the final network with a value on D records, from D-1 to D+1, a maximum
   below 0.20 V; (b) V1 of the unit of s (07:00 to 07:00 local time), from D-1 to D+1, stays below V/3; (c) IMERG
   of the same unit (07:00 to 07:00, at least 20 hours), from D-1 to D+1, stays below V/3. With fewer than 3 neighbours, nothing is removed.
   QC, V1 and the C2 tests are not redone.

### 6.5 Acceptance of the forcing

- Gridded references: CHIRPS and ERA5-Land daily (UTC day for ERA5-Land), as means over the catchment polygon at a
  1,000-m scale, IMERG (the area-weighted mean of the units) and, from 2021, MSWEP (the area-weighted mean of its
  0.1° cells in the polygon). Monthly and annual totals are taken in local time, and the median is taken over the
  products available in each month (three before 2021, four from 2021).
- A1: in every month whose gridded median reaches 20 mm, the ratio of the forcing to the median lies between 0.5
  and 2.0.
- A2: the annual total lies within 20% of the median of the annual gridded totals.
- A3: the total of June to September is at most 1.3 times the largest gridded total of the same period (in the
  Preto, 2024; in the Jacaré-Guaçu, each year from 2016 to 2023).
- A4: annual rainfall minus discharge, in the years with at least 95% discharge coverage, between 750 and
  1,300 mm in the Preto and between 672 and 1,165 mm in the Jacaré-Guaçu. The Jacaré-Guaçu bounds are those of the
  Preto times 0.8958, the ratio between the mean annual actual evapotranspiration of the two catchments (871.7 and
  973.1 mm, means of TerraClimate and MOD16A2GF). The exploratory script that computed the ratio is not included;
  its output is `cv/provenance_outputs/jg_dados/ec05_saida.json`. Discharge of A4: in the Preto, the 15-min file of
  version 1 converted to UTC; in the Jacaré-Guaçu, the hourly series of the gate, above zero, without the hours with
  stage below 80 cm or above 400 cm, the sensor defect of March and April 2017 and runs of constant discharge of
  168 h or more.
- Support check: for each year, the share of the daily catchment volume carried, through the inverse-distance
  weights and weighted by area, by gauge-years not confirmed as aligned by the test against V1 (shifted, undefined
  or untested) in the final network. Limit: 0.102, the largest annual share of the Preto with the conventional
  network of the thesis. A year above the limit is not supported, and the decision returns to the first author.

### 6.6 Lock and final audit

C3 is the last data rule in both catchments. After it, a single final audit, independent and read-only, examined
the final forcings with a fixed list: (a) every remaining daily conventional value above 100 mm, with the
neighbours, V1 and IMERG from D-1 to D+1; (b) the hours of V2 above 100 mm/h per unit, with their origin; (c)
gauge-years with a constant non-zero value for 7 days or more, or with 60 consecutive days of zero between October
and March; (d) the day test (V1 and IMERG) on the final network, with classes and weights per year, and the
support check; (e) A1 to A4 recomputed; (f) duplicated columns, with 95% or more of the rainy days equal; (g)
gauges whose coordinates differ by more than 5 km between the databases; and, only as a report, (h) the annual
ratio of each conventional gauge to the inverse-distance interpolation of its neighbours. Each finding is reported
and no threshold changes. A new defect outside the recorded rules is declared, or the Jacaré-Guaçu is replaced by
the fallback catchment (Itabapoana); no further rule is added.

## 7. Outcome

- Preto: V2c_P is the main forcing by an amendment of the rule recorded before any result of the Preto rainfall
  was read; V2_P remains as the gate that reproduces the thesis construction. V2c_P passed A1 to A4 in 2021 to 2025, and the
  support check stayed below the limit in every year.
- Jacaré-Guaçu: the stage-3 V2, V2_deg1 and V2c failed the acceptance tests. On 22 November 2026, before any model
  was run, the first author kept the catchment with V2c3 and accepted its remaining failures one by one, instead of
  the fallback order recorded in the criteria: A1 in May 2017 and June 2020, A2 and A3 in 2020, three gauge-years
  classed as shifted by only one of the two day tests, and the support check above its limit in 2019 and 2022,
  which are flagged. In the Preto, four gauge-years classed as shifted only against V1 were also accepted.
- The audit reproduced the construction and the tests and found seven gauge-level defects that the rules do not
  cover: in the Jacaré-Guaçu, a duplicated gauge column, zeros in late 2020 while it rained around, and values
  accumulated after gaps (mostly Monday readings after a weekend without reading); in the Preto, zeros, constant
  values while it rained around, under-catch at one gauge in 2022 and 2023, and small accumulations after gaps. The
  first author declared them with their measured effect, without a new rule, and the forcings were used as built.
- Values and lists: Supplementary Information, Section S2 and Tables S3 to S6.

## 8. Manual steps and inputs that cannot be regenerated from this package

Manual steps, outside the scripts:

- The SIBH station-prefix file of 21 November 2026 (`prefixes_plu_all.json`, 3,795 records) was obtained outside
  these scripts and passed as an argument to `degrau1/s00_universo.py`, which copied it byte for byte and recorded
  its SHA-256; `s00b_confere_metadados.py` requested the metadata again on 22 November and found the same universe.
- The SIGA register of 21 November 2026 was obtained outside the scripts and read by `u14_tabela_usinas.py`.
- Criteria, rule amendments and the acceptance decisions were written as working notes, outside the code.

Inputs that cannot be regenerated from this package:

- The GeoPackage `subbacias_anadem_streamlit.gpkg` read by `cv/portao_JG/codigo/comum.py` (lines 27 to 31): a copy
  of the CABra-H catchment polygons in a temporary folder, which gave `s04a_postos_chuva.py` the polygons of the
  Jacaré-Guaçu and Buri for the selection of rain gauges within 20 km. The copy no longer exists.
- The temporary copies of CABra-H files (`bacias_anadem_424.gpkg`, `ottobacias_tc.parquet`) read by
  `j01_ottobacias.py`, `j03_tc_preto.py`, `j03b_tc_p1_receita.py` and `j08_conferencias.py`;
  `c01_copiar_rasters_cabrah.py` records that the polygon copy had the SHA-256 of the original. These copies no
  longer exist.
- The INMET annual files of 2016 to 2023, used only for an informative check, downloaded by `s06a_baixa_inmet.py`
  into a temporary folder outside the project, given as argument, and not kept with the project.
- The ArcGIS geodatabase and notebook that produced the Tc raster of version 1 (under `<USER_HOME>`): the
  geodatabase is read by `j03b_tc_p1_receita.py` and `j08_conferencias.py`, and the notebook by
  `j03b_tc_p1_receita.py`, to reproduce the recipe and measure the error of the re-implementation.
- The SNISB copy kept by the CABra-H project on 28 April 2026, used in the pulses study because the public service
  returned no records on 21 November 2026, and the ANA station inventory kept by the CABra-H project on 25 April
  2026, read by `w00_fonte.py` and by the audit.
- Provider data as served on the download dates: ANA (3,126 calls recorded by the gate on 21 November 2026), SIBH
  and the Earth Engine collections (Section 5).
- Inputs of earlier projects, read in place:
  - `D:\TTD_SCS_LSTM`, the working folder of version 1: the 15-min discharge file of 58585000, the pieces
    `ottobacias_tc.gpkg` and their table, the DEM and the Tc raster, the CSV extractions of temperature and IMERG
    (`encruzilhada`) and a national rain-gauge inventory (`big_ablacao`);
  - `D:\Tensor_Hydro`: BHAE_CN2022, the ANADEM DEM of version 1 and its land-use and Manning Tc rasters;
  - `D:\TopModel_HUD_LSTM`: the terrain rasters and the pieces of the TWI of version 1;
  - `D:\Artigo_JOH\artigo_simulacao\zenodo_v110`: the release check of version 1.1.0, with the corrected TWI
    attribute file of the Preto;
  - thesis experiments in `D:\Tese\experimentos`: `chuva_qc` (the Preto datasets with the V1 and V2 rainfall, the
    IMERG file of version 1, the copies of the rain-gauge metadata and series of the Preto for 2021 to 2025, with 27
    telemetric and 30 conventional gauges, and the CHIRPS series of its diagnostic of 5 October 2026), `cv_anual`
    (the Preto fold of 2022, read as a control by `d04_carga_folds.py`) and `mclstm_p3` (the trainer and its copy
    of the model package);
  - `D:\PUB_Horario\data\telem_cache`: a telemetry cache of another project, read only for a check by the `v01`
    scripts;
  - the CABra-H rasters, polygons and tables under `<CABRA_H_ROOT>`.

## 9. Code inherited from other projects

The `c0*` scripts copied the code that the chains read or replicate into `codigo/origem/`, with the SHA-256 of
each origin; that folder is not included. One line per file (Preto and Jacaré-Guaçu share the numbering; files 02
to 05, 12 to 20, 35, 38 and 40 are only in the Jacaré-Guaçu folder, and file 44 only in the Preto folder):

| Copy in `origem/` | Origin | Role | Identical copy |
|---|---|---|---|
| `01_twi.py` | version 1, `scripts/data_prep/twi/twi.py` | TWI functions, loaded by `estaticos_lib.py` | tag `v1.1.0`, up to line endings |
| `02_01_compute_twi.py` | version 1, `scripts/data_prep/twi/01_compute_twi.py` | TWI script with the slope-unit defect of version 1; reference | tag `v1.1.0`, up to line endings |
| `03_twi_verif.py` | release check of version 1.1.0 | corrected TWI of the Preto, which produced its TWI attribute file (`twi_attrs_corrigido_percentual.npz`) | none |
| `04_flow_paths.py` | `D:\Neural-HBV-TTD` (`src/neural_hbv_ttd/physics/flow_paths.py`) | terrain rasters of the TWI of version 1 | tag `v1.1.0`, `scripts/data_prep/twi/flow_paths.py` |
| `05_06_calculate_tc.py` | `D:\Tensor_Hydro\th2` | modified Maidment Tc; reference | none |
| `06_calculate_tc_manning.py` | `D:\Tensor_Hydro\ttd_scs_lstm` | Manning Tc of version 1 | tag `v1.1.0`, `scripts/data_prep/tc/`, up to line endings |
| `07_process_lulc.py` | `D:\Tensor_Hydro\ttd_scs_lstm` | land use in the seven classes of version 1 | tag `v1.1.0`, `scripts/data_prep/tc/`, up to line endings |
| `08_download_lulc_mapbiomas.py` | `D:\Tensor_Hydro\ttd_scs_lstm` | MapBiomas download of version 1 | tag `v1.1.0`, `scripts/data_prep/tc/`, up to line endings |
| `09_19_ottobacias_clip.py`, `10_20_ottobacias_merge.py` | CABra-H | rule of the units (clip and merge) | none |
| `11_crs_utils.py` | CABra-H, module `cabra_h.geo.crs_utils` | area in the UTM zone of each feature, loaded by `estaticos_lib.py` | none |
| `12_23_tc_base_maidment.py`, `13_maidment.py`, `14_manning.py`, `15_26_tc_agregar_ottobacia.py`, `16_51_twi_ottobacia.py` | CABra-H | CABra-H rasters and Tc and TWI tables; reference | none |
| `17_cn_aplus.py` to `20_build_dataset_aplus.py` | `D:\TTD_SCS_LSTM\scripts` | the A+ pipeline (CN, Tc and TWI per consolidated ottobasin, and h5 assembly); reference | none |
| `21_train.py` | `D:\Tese\experimentos\mclstm_p3` | trainer whose data class loads the folds in `d04_carga_folds.py` | `cv/grade_cv_p1/_21_train_referencia.py` |
| `22_calcular_pet_otto.py` | version 1 (`D:\TTD_SCS_LSTM\big_ablacao`) | Hargreaves-Samani PET per ottobasin, loaded by `forcantes_lib.py` | tag `v1.1.0`, `scripts/data_prep/pet/` |
| `23_exportar_precip_gee.py` | version 1 (`D:\TTD_SCS_LSTM\encruzilhada`) | Earth Engine extraction per ottobasin, loaded by `forcantes_lib.py` | tag `v1.1.0`, `scripts/data_prep/products/` |
| `24_consolidar_precip_area_md.py`, `25_montar_dataset_precip.py` | version 1 (`D:\TTD_SCS_LSTM\big_ablacao`) | IMERG over the polygon with the centroid as fallback; half hours to hours | tag `v1.1.0`, `scripts/data_prep/products/` |
| `26_constroi_forcante.py`, `27_idw_telem.py`, `28_qc_postos.py`, `29_aceitacao.py` | thesis, `chuva_qc` | V2 with the IMERG fallback pattern, hourly V1, QC R0 to R4, and acceptance; `chuva_lib.py` replicates 26 to 28 and `v06_aceitacao.py` replicates 29 | none |
| `30_coletar_telem.py`, `31_screening_telem.py`, `32_coletar_postos.py` | version 1 (`D:\TTD_SCS_LSTM\big_ablacao`) | collection and screening of the telemetric gauges; conventional gauges within 20 km | tag `v1.1.0`, `scripts/data_prep/gauges/` |
| `33_montar_dataset_mswep_area.py` | version 1 (`D:\TTD_SCS_LSTM\big_ablacao`) | MSWEP per unit | tag `v1.1.0`, `scripts/data_prep/products/` |
| `34_gee_series.py` | thesis, `chuva_qc` | CHIRPS and ERA5-Land series of the Preto in the thesis diagnostic | none |
| `35_s06_chuva_contagem.py`, `40_s05a_horario.py`, `44_s04b_chuva_convencional.py` | data gate | daily conventional series, hourly discharge series, and download of the conventional series | `cv/portao_JG/codigo/` |
| `36_client_legacy.py` | CABra-H | legacy ANA client: order of raw and consolidated daily values in version 1 | none |
| `37_pulsos_comum.py`, `38_series.py`, `39_u13_pulsos.py` | pulses study | detector, series and main run; `dataset_lib.py` loads the detector | `cv/portao_JG/usinas_pulsos/codigo/` |
| `41_monta_folds.py` | thesis, `cv_anual` | rule of the folds by calendar year | none |
| `42_01_vazao_eda.py`, `43_05_dataset_creation.py` | version 1 | hourly discharge of version 1 and assembly of its h5 | tag `v1.1.0`, `scripts/data_prep/notebooks/`, up to line endings |
| `jg_*.py` (Preto only, 41 files) | Jacaré-Guaçu chain | the Jacaré-Guaçu scripts and libraries that the Preto chain reused, byte copies | 39 in `cv/jg_dados/codigo/` (11 of them with redactions); not `jg_v05b_mswep.py` nor `jg_ec11_convencao_mesmo_codigo_preto.py`, an exploration |

Where the identical copy is "none", the code exists only in its origin project. The `codigo/vendor/` folders hold
two packages, also not included: `ttd_scs_lstm`, identical to `cv/grade_cv_p1/vendor/ttd_scs_lstm/`, and
`cabra_h` (Section 10).

## 10. Dependencies

The chains of `cv/preto_dados/codigo/` and `cv/jg_dados/codigo/` and the final audit ran in the uv environment of
the working root (Python 3.14), whose project and lock files are kept in `environment/data_prep/` as a record. The
gate and the pulses study ran in a separate uv project of the gate (Python 3.14.1), which is not included; apart
from `cabra_h`, the packages that their code imports are also in `environment/data_prep/`. The analysis
environment (`environment/analysis/`) does not cover the chains (it has no Earth Engine, torch or WhiteboxTools).
Imports that `environment/data_prep/` does not provide:

| Module | Imported by | Status |
|---|---|---|
| `cabra_h` | `chuva_comum.py` (both chains and `cv/preto_dados/codigo/v2c/`), `v01_*` and `v02_*` of both chains, `cv/portao_JG/codigo/comum.py` | external dependency, not included: the ANA HidroWebService client of the CABra-H project of the first author, vendored by the chains in `codigo/vendor/cabra_h/` (8 files); its own imports (httpx, polars, pydantic, pydantic-settings, rich, tenacity) are in the environment |
| `ttd_scs_lstm` | `d04_carga_folds.py` and its copies in `v2c/etapa4/` and `v2c3/etapa4/` | the model package of the study, vendored in `codigo/vendor/` (not included); identical to `cv/grade_cv_p1/vendor/ttd_scs_lstm/` |
| `dd01_diag_dia` | `cv/jg_dados/codigo/v2c/v2c_lib.py` and `cv/jg_dados/codigo/v2c3/v2c_lib.py` | the day-alignment diagnostic from which the source rule and C2 came, in `codigo/degrau1/diag_dia/`, not included; `cv/preto_dados/codigo/v2c/diag_lib.py` holds its functions `ottobacia_do_posto`, `referencias`, `testa`, `pesos`, `peso_por_classe` and `resumo`, with the syntax tree checked equal, but not `grupo_operadora`, which the two `v2c_lib.py` also use |
| `requests` | `degrau1/s01_baixa_sibh.py`, `degrau1/s01b_baixa_historico.py`, `degrau1/s06_inmet.py` | not declared; in the lock file only as an indirect dependency |

Modules loaded by path from `codigo/origem/`, which is not included: `01_twi.py` and `11_crs_utils.py` (by
`estaticos_lib.py`), `22_calcular_pet_otto.py` and `23_exportar_precip_gee.py` (by `forcantes_lib.py`),
`37_pulsos_comum.py` (by `dataset_lib.py`), `21_train.py` (by `d04_carga_folds.py`) and `jg_dataset_lib.py` (by
`cv/preto_dados/codigo/v06_aceitacao.py`). Section 9 shows where an identical copy can be found; only
`11_crs_utils.py` has none. The files in `origem/` import further packages that neither environment has
(`topmodel_hud_lstm`, `numba`, `rasterstats` and `piloto_ssm`). The Earth Engine scripts need an authenticated
account and a cloud project, and the ANA client needs a HidroWebService account.

## 11. Not included

- `codigo/origem/` and `codigo/vendor/` of both chains (Sections 9 and 10).
- Explorations (`explora*/`), the day-alignment diagnostic (`degrau1/diag_dia/`), format tests (`teste_*`) and
  inspections (`inspeciona_*`), and the Python environment of the gate (`.venv/`).
- `v05b_mswep.py` of both chains (catchment mean of the MSWEP files, used only in the acceptance tests from 2021),
  left out with the MSWEP material, which is not redistributed.
- Scripts of the pulses study outside the chains of the package: `u01` (inventory of the gauges), `u05` and `u07`
  (downloads of SIGEL and SNISB, and of the public ANA telemetry), `u16` (events at the upstream gauges), `u17`
  (sensitivity of the detector to its factor and window), `u19` (manifest), `u20` (checks of the notes of the
  study), and the inspections and explorations `u02`, `u03`, `u11` and `u12`; `u00`, `u04` and `u06` are excluded by
  the rules of the package.
- Run logs, JSON reports, the `LEIA-ME.md`, `CRITERIOS_*.md` and rule files, the `MANIFESTO.tsv` files of the code
  folders, raw downloads, intermediate rasters and the parquet files of the gauge networks.
- The rainfall and folds of the earlier passes (the stage-3 V2 of both chains, V2_deg1 and V2c), the Jacaré-Guaçu
  sensitivity variants without four southern conventional gauges (`dataset_s2` and `dataset_s2c3`) and the folds
  of stage 4 of both chains.
