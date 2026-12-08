# Figures 1 and 2, map layers and expected checksums

This folder holds the scripts of Figures 1 and 2 of the article, the Natural Earth layer read by Figure 1, and the
expected SHA-256 of the figure files of the manuscript. The generator, environment and command of every table and
figure, Figures 1 and 2 included, are in [cv/MANUSCRIPT_MAP.md](../MANUSCRIPT_MAP.md).

| Path | Content |
|---|---|
| `scripts/fig1_area_estudo.py` | Figure 1, study areas: the two catchments and their location in South America |
| `scripts/fig2_serie_vazao.py` | Figure 2, daily rainfall and hourly discharge of the two catchments |
| `camadas/naturalearth_lowres/` | Natural Earth countries, read by Figure 1 (included, see below) |
| `camadas/externas/` | layers of Figure 1 that are not redistributed; not in the package (see below) |
| `saida/` | output of Figures 1, 2 and 3; created by the scripts of Figures 1 and 2 and listed in `.gitignore` |
| `expected_sha256.tsv` | expected SHA-256 of the 24 figure files of the manuscript (Figures 1 to 7 and S1 to S5, PNG and PDF) |

## Running

Both scripts run in the analysis environment (`environment/analysis`), from any folder, and write the PNG (600 dpi)
and the PDF of the figure into `saida/`. Figure 2 reads `cv/preto_dados/dataset_v2c/folds/fold_2021.h5` and
`cv/jg_dados/dataset_v2c3/folds/fold_2017.h5`. Figure 1 needs the extra `gis` of the environment and the 15 files of
`camadas/externas/` listed below. From the root of the repository:

    uv sync --locked --project environment/analysis --extra gis
    # with the environment activated (see cv/MANUSCRIPT_MAP.md):
    python -B cv/figuras/scripts/fig2_serie_vazao.py
    GDAL_PAM_ENABLED=NO python -B cv/figuras/scripts/fig1_area_estudo.py              # Linux
    $env:GDAL_PAM_ENABLED = "NO"; python -B cv/figuras/scripts/fig1_area_estudo.py    # PowerShell

`GDAL_PAM_ENABLED=NO`, as in the header of the script, turns off the `.aux.xml` side files of GDAL, so that nothing is
written next to the layers. If another PROJ installation on the machine sets `PROJ_LIB` (one installed with PostGIS,
for example) and the reprojection fails with a PROJ error, set `PROJ_LIB` and `PROJ_DATA` to the folder
`rasterio/proj_data` of the environment before running, as `cv/preto_dados/codigo/estaticos_lib.py` does (l. 22 to 29).

## Layers that are not redistributed

Figure 1 reads 15 files that are not in the package: the terrain rasters of the two catchments, the state boundaries
of the IBGE and the rain-gauge network of the rainfall forcing. Create the folder `cv/figuras/camadas/externas/`
(listed in `.gitignore`) and put the 15 files in it, with these names and without subfolders; the names are fixed in
`scripts/fig1_area_estudo.py` (l. 48 and l. 56 to 77). The checksums are those of the files that drew the figure of
the manuscript.

| File | Content | Bytes | SHA-256 |
|---|---|---:|---|
| `58585000_dem_cabrah.tif` | elevation, Preto | 12500235 | `1a51c5b6a959b58d6ac69375926d598ee28d4a370230b9fe296a4fbc12c7a145` |
| `58585000_facc_cabrah.tif` | flow accumulation, Preto | 26132616 | `bef61784c2b847631db5935bf4429f000932c62cfcfb26d7c6ea769a0dc67d08` |
| `58585000_pntr_cabrah.tif` | flow direction, Preto | 13073056 | `5a690c1801bd72e323d019aadbabce5065b7b1b6b52d2db9b9ca7d547880ea7c` |
| `62776800_dem_cabrah.tif` | elevation, Jacaré-Guaçu | 9408053 | `cee2f089ac01dde0f0c4fc0a32a0e802aa8c1c3e11781027e59fb7564b50c94f` |
| `62776800_facc_cabrah.tif` | flow accumulation, Jacaré-Guaçu | 27042328 | `c3e14b3f034b4733d692ad798ab98972f7a55ae54e5992cb21f58bc0b725b467` |
| `62776800_pntr_cabrah.tif` | flow direction, Jacaré-Guaçu | 13531204 | `f6b6e70400a24563bbeb2a89da8abd80fdcc2ac2c41de96c9b1f965026b0892f` |
| `BR_UF_2025.shp` | state boundaries, IBGE | 19753124 | `23a9b54fc2dbfbe46298d3152ed4ccfdb60f9e7f178b00c50526741ecbe142d7` |
| `BR_UF_2025.shx` | state boundaries, IBGE | 316 | `43d7bd8010a0f5b2a8801bffe152c26895a9f0a751c28bb1a08f66ff0db982ac` |
| `BR_UF_2025.dbf` | state boundaries, IBGE | 2688 | `4aab0c0312c79f20d42abf1fc4f3fbf6565cda03e288fd82b033ece18a018af6` |
| `BR_UF_2025.prj` | state boundaries, IBGE | 151 | `b7fe68a2eb827ea974a1a995a73676e095a366b383a10a66c7498300d1c58153` |
| `BR_UF_2025.cpg` | state boundaries, IBGE | 5 | `3ad3031f5503a4404af825262ee8232cc04d4ea6683d42c5dd0a2f2a27ac9824` |
| `rede_final_v2c_58585000.parquet` | rain-gauge network, Preto | 115502 | `cf7e97f8c1bf41e59aff41df8d1a78b86bb7d5607ba717a5182b8a23cedb7135` |
| `fonte_universo_58585000.csv` | gauge register, Preto | 10902 | `b6ae6928355c6ca41f57146f0e40a23bc2ed7a758857cc0f50dcf486eced97ad` |
| `rede_final_v2c3_62776800.parquet` | rain-gauge network, Jacaré-Guaçu | 169395 | `65146aa81284f87ffe8c26b22b4d1fae1371ae4de091629faffb91fbac00263c` |
| `meta_rede_v2c_62776800.parquet` | gauge register, Jacaré-Guaçu | 19880 | `7cd625e1f59aca41d842d7c43524d0a2467389becfb9180382cc9297502c2978` |

### Terrain rasters: ANADEM v1

- Content: elevation in m (float32, nodata -9999), flow accumulation in number of upstream cells (float32, nodata
  -32768) and D8 flow direction (int16, nodata -32768) in the WhiteboxTools coding (1 northeast, 2 east, 4 southeast,
  8 south, 16 southwest, 32 west, 64 northwest, 128 north). Grids of 30 m in SIRGAS 2000 / UTM zone 23S (EPSG:31983):
  1630 rows by 4006 columns in the Preto and 2453 rows by 2754 columns in the Jacaré-Guaçu.
- Source: ANADEM v1 digital terrain model, IPH/UFRGS and ANA, CC BY 4.0. Laipelt, L., et al. (2024). Remote Sensing
  16(13), 2321, doi:10.3390/rs16132321. Metadata record:
  https://metadados.snirh.gov.br/geonetwork/srv/api/records/93664c15-1ff8-4e87-bbed-2bb69d321309. Tiles, at
  https://metadados.snirh.gov.br/files/anadem_v1_tiles/: `anadem_v1_23K.tif` (the Preto and the part of the
  Jacaré-Guaçu east of 48°W) and `anadem_v1_22K.tif` (the part of the Jacaré-Guaçu west of 48°W). ANADEM is produced
  from Copernicus WorldDEM-30; keep the notice given in [LICENSE-DATA.md](../../LICENSE-DATA.md).
- Processing, outside this package: in the CABra-H processing of the authors, ANADEM v1 was reprojected to EPSG:31983
  at 30 m over each catchment with a 500 m buffer, and WhiteboxTools gave the filled terrain
  (`fill_depressions_wang_and_liu`), the flow direction (`d8_pointer`), the flow accumulation in cells
  (`d8_flow_accumulation`) and the slope. The six files above are unchanged copies of that output, kept in an input
  folder that is not in the package: `cv/jg_dados/codigo/c01_copiar_rasters_cabrah.py` records the SHA-256 of each at
  the origin and in the copy, and `cv/preto_dados/codigo/c01_copiar_insumos.py` copies the three rasters of the Preto,
  with the same names, into the input folder of the Preto. The static attributes (concentration time and topographic
  wetness index) also start from the CABra-H rasters (see `cv/PROVENANCE.md`).
- Use in Figure 1: hypsometric tint with hill shading of the elevation (mean of 2 by 2 cells), and the drainage network
  drawn along the flow directions through the cells inside the catchment with a drained area of at least 60 km²
  ((accumulation + 1) × 900 m², `AREA_DREN_MIN_KM2`).
- Rasters rebuilt from ANADEM with other tools or settings may differ from these; the drawing and the bytes of the
  figure then change.

### State boundaries: IBGE

- Content: the federative units of Brazil in the IBGE Malha Municipal Digital 2025, SIRGAS 2000 (EPSG:4674).
- Download:
  https://geoftp.ibge.gov.br/organizacao_do_territorio/malhas_territoriais/malhas_municipais/municipio_2025/Brasil/BR_UF_2025.zip
  (14814182 bytes, SHA-256 `cdbbf05f79153802cbfa74d0c29814cd76a9c0b925aea910c9f04dffc28e6167` on 8 December 2026).
  Its five shapefile files are identical, byte for byte, to those in the table above; extract them into
  `camadas/externas/`. The archive also holds `BR_UF_2025.qmd` and `LEIA-ME.txt`, which the script does not read.
- Terms: the `LEIA-ME.txt` of the archive asks users to read, before using the files, the methodological note
  "Informações técnicas e legais para a utilização dos dados publicados", under "Publicações", item "Malha Municipal",
  at https://www.ibge.gov.br/geociencias/organizacao-do-territorio/malhas-territoriais.html; access to and download of
  the files imply acceptance of its conditions. Credit the IBGE as the source of the boundaries.
- Use in Figure 1: the column `SIGLA_UF` selects Rio de Janeiro and Minas Gerais; their common boundary is drawn as a
  dashed line in the panel of the Preto, and the two state codes label the parts of the catchment in each state
  (l. 195 to 199 and l. 245 to 250).

### Rain-gauge network

| File | Content | Written by |
|---|---|---|
| `rede_final_v2c_58585000.parquet` | daily rainfall of the 30 gauges of the final network of the Preto forcing, one column per gauge, 1 December 2019 to 31 December 2025 | `cv/preto_dados/codigo/v2c/w01_construcao.py` (l. 207) |
| `fonte_universo_58585000.csv` | register of 62 gauges of the Preto, with code (`codigo`), name and coordinates (`lat`, `lon`) | `cv/preto_dados/codigo/v2c/w00_fonte.py` (l. 97) |
| `rede_final_v2c3_62776800.parquet` | daily rainfall of the 41 gauges of the final network of the Jacaré-Guaçu forcing, one column per gauge, 1 December 2015 to 31 December 2025 | `cv/jg_dados/codigo/v2c3/w02_construcao.py` (l. 182) |
| `meta_rede_v2c_62776800.parquet` | register of 144 gauges of the Jacaré-Guaçu, with code and coordinates | `cv/jg_dados/codigo/v2c3/w01_rede_fonte.py` (l. 167) |

- Source: daily rain-gauge records of ANA (HidroWeb) in both catchments and, in the Jacaré-Guaçu, of SP Águas (SIBH),
  combined by the provenance code of the rainfall forcing; sources and terms are in
  [LICENSE-DATA.md](../../LICENSE-DATA.md).
- Rebuilding: the scripts in the table belong to the provenance code described in `cv/PROVENANCE.md`.
  `w01_construcao.py` writes into the folder given by its required argument `--saida` (the run of the package wrote
  into `cv/preto_dados/chuva_v2c/`), `w00_fonte.py` into `cv/preto_dados/chuva_v2c/`, and the two Jacaré-Guaçu
  scripts into `cv/jg_dados/chuva/v2c3/` (the default of their argument `--saida`). Copy the four files from there into
  `camadas/externas/`.
- Not redistributed: the files hold daily station series and records of the SIBH, whose raw data stay out of the
  package; the package carries the rainfall derived for the sub-catchments.
- Use in Figure 1: the column names of the network file give the gauges drawn, and the register gives their positions
  (`codigo`, `lat`, `lon`; numeric codes padded to eight digits). The script stops if a gauge of the network is
  missing from the register (l. 100 to 115).

## Layers in the package

### Natural Earth

`camadas/naturalearth_lowres/` holds the shapefile `naturalearth_lowres`: the countries of Natural Earth at the 1:110m
scale, 177 polygons in WGS 84 (EPSG:4326), public domain (https://www.naturalearthdata.com). The same files are in
`data/gis/naturalearth_lowres/` of version 1.1.0 (git tag `v1.1.0`). Figure 1 draws South America (column
`continent`) and highlights Brazil (column `name`) in its location panel (l. 335 to 340).

| File | Bytes | SHA-256 |
|---|---:|---|
| `naturalearth_lowres.shp` | 180924 | `08e341606e8391e458c3f08deb312de664b56bfae376064c5aa0aee6681a5f55` |
| `naturalearth_lowres.shx` | 1516 | `8b0be2ad97dd484aee5c2ebc98697d5372e832b8ae58a35a661aeef6b985668d` |
| `naturalearth_lowres.dbf` | 48869 | `d2ae1c99adcf8e4586a5b12c639672035fa2f3f469e7255947de00401c3ed7e1` |
| `naturalearth_lowres.prj` | 143 | `98aaf3d1c0ecadf1a424a4536de261c3daf4e373697cb86c40c43b989daf52eb` |
| `naturalearth_lowres.cpg` | 10 | `09fc313075748ce8ead962229ed89c919d5a9ff71974ee725a0b48bb87d975a2` |

### Sub-catchments

`cv/preto_dados/estaticos/ottobacias_58585000.gpkg` (182 polygons) and `cv/jg_dados/estaticos/ottobacias_62776800.gpkg`
(137 polygons), described in `cv/DATA_DICTIONARY.md`. Figure 1 draws their boundaries and dissolves them into the
outline of each catchment.

## Checking the figures

[expected_sha256.tsv](expected_sha256.tsv) gives the SHA-256 of the PNG and PDF files of the 12 figures of the
manuscript, with notes on the creation date of the PDF, the fonts and the versions. Figures 1 and 2 of the manuscript
were drawn with matplotlib 3.11.2, the version of the analysis environment; the files do not record the versions of
the other packages that drew them (GeoPandas, rasterio, pandas, h5py and their libraries).
