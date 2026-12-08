# Licence of the data and model weights

The code in this repository (`src/` and the `.py` and `.R` files under `cv/`) is released under the
MIT License ([LICENSE](LICENSE)).

The other files under `cv/` are released under the Creative Commons Attribution 4.0 International
licence (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/): the processed datasets (the data
files under `cv/preto_dados/` and `cv/jg_dados/`), the trained model weights, the per-run
predictions, results and records (`cv/grade_cv_p1/runs/`, `cv/grade_cv_p1/runs_teste/`,
`cv/grade_cv_p1/i0/saida/`, `cv/grade_cv_p1/gr4h/`, `cv/grade_cv_p1/resultados/`,
`cv/grade_cv_p1/listas/`, `cv/si_s7/`, `cv/texto_2026-12/`, `cv/provenance_outputs/`), the analysis
plan and the documentation. Two exceptions: the Natural Earth layer in
`cv/figuras/camadas/naturalearth_lowres/` is in the public domain, and the MSWEP columns described
below remain under the terms of their provider. The data derive from the third-party sources below,
aggregated or interpolated by the authors to the sub-catchments of the two study catchments: the
Preto River at gauge 58585000 (182 sub-catchments) and the Jacaré-Guaçu River at gauge 62776800
(137 sub-catchments). The CC BY 4.0 grant covers the work of the authors and does not replace the
terms of the original providers. Keep these attributions when redistributing.

## Sources of the redistributed data

- Streamflow, water level, rating curves, discharge measurements, gauge inventory and rain-gauge
  series of the national database and of the public telemetry service, gauges 58585000 and
  62776800 included: Agência Nacional de Águas e Saneamento Básico (ANA), Rede Hidrometeorológica
  Nacional, HidroWeb/HidroWebService, accessed 2026. The data are the responsibility of ANA and of
  the partner entities that operate the stations. Reproduction is permitted provided the source is
  cited.
- Conventional rain-gauge series of the São Paulo state network in the Jacaré-Guaçu catchment (26
  of the 41 conventional series, 4 of them from gauges absent from the ANA database): SP Águas
  (Agência de Águas do Estado de São Paulo), Sistema Integrado de Bacias Hidrográficas (SIBH),
  accessed 2026. Only the rainfall derived by the authors for the sub-catchments, its summaries and
  the per-gauge results of the quality-control tests are redistributed here.
- Sub-catchment geometry, area and curve number: ANA, Base Hidrográfica Atlas-Estudos (BHAE) and
  Curva Número na Base Ottocodificada (BHAE_CN2022; Nota Técnica nº 9/2025/COMUC/SHE).
- ERA5-Land (2 m temperature for potential evapotranspiration; daily precipitation over each
  catchment in the rainfall acceptance tests, redistributed as daily catchment series), distributed
  by the CDS under the CC BY licence: Contains modified Copernicus Climate Change Service
  information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be
  made of the Copernicus information or data it contains. Muñoz Sabater, J. (2019): ERA5-Land hourly
  data from 1950 to present. Copernicus Climate Change Service (C3S) Climate Data Store (CDS),
  doi:10.24381/cds.e2161bac.
- IMERG V07 half-hourly precipitation (hourly pattern of the rainfall forcing and acceptance tests),
  NASA GPM and GES DISC, from the Google Earth Engine collection NASA/GPM_L3/IMERG_V07, which serves
  Final Run products and provisional Late Run products where the Final Run is not yet available.
  Huffman, G. J., Stocker, E. F., Bolvin, D. T., Nelkin, E. J., & Tan, J. (2023),
  doi:10.5067/GPM/IMERG/3B-HH/07 (Final Run) and doi:10.5067/GPM/IMERG/3B-HH-L/07 (Late Run).
- CHIRPS v2.0 daily precipitation (rainfall acceptance tests, redistributed as daily catchment
  series), Climate Hazards Center, University of California, Santa Barbara, public domain. Funk,
  C., et al. (2015). Scientific Data 2, 150066, doi:10.1038/sdata.2015.66.
- Annual catchment values of actual evapotranspiration used in the scale of the water-balance
  acceptance test, with the TerraClimate potential evapotranspiration and precipitation of the
  same years (`cv/provenance_outputs/jg_dados/ec05_saida.json`); no gridded series is included.
  TerraClimate, public domain (CC0): Abatzoglou, J. T., Dobrowski, S. Z., Parks, S. A., &
  Hegewisch, K. C. (2018). Scientific Data 5, 170191, doi:10.1038/sdata.2017.191. MOD16A2GF
  version 6.1, NASA LP DAAC, doi:10.5067/MODIS/MOD16A2GF.061, with no restrictions on use or
  redistribution.
- ANADEM v1 digital terrain model (catchment polygons, concentration time, topographic wetness
  index), IPH/UFRGS and ANA, CC BY 4.0. Laipelt, L., et al. (2024). Remote Sensing 16(13), 2321,
  doi:10.3390/rs16132321. Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus
  Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all
  rights reserved. The terrain derivatives (filled terrain, flow direction, flow accumulation and
  slope) were computed by the authors with WhiteboxTools.
- Land use and land cover: MapBiomas Project, Collection 9, year 2022 (roughness classes of the
  Manning-adjusted concentration time `tc_manning_h`), and the MapBiomas version used by ANA in
  BHAE_CN2022. MapBiomas Project, Collection 9 of the Annual Series of Land Use and Land Cover Maps
  of Brazil, accessed 2026 at https://brasil.mapbiomas.org. MapBiomas data are public, open and
  free of charge, subject to reference: the data-use page of the portal
  (https://brasil.mapbiomas.org/uso-de-dados/, accessed on 8 December 2026) gives CC BY 4.0, and the
  factsheet of Collection 9 (2024) gives CC BY-SA. This package holds only attributes of the
  sub-catchments derived from these maps, not the maps. Souza, C. M., et al. (2020). Remote Sensing
  12(17), 2735, doi:10.3390/rs12172735.
- Attributes of the hydropower plants and dams upstream of gauge 62776800, in the summary table of
  the study of the operational pulses (`cv/provenance_outputs/usinas_pulsos/usinas_resumo.csv`):
  installed capacity, phase, normal water levels and reservoir area from the registers of the
  Agência Nacional de Energia Elétrica (ANEEL), SIGEL and SIGA, accessed on 21 November 2026; total
  storage capacity from the Sistema Nacional de Informações sobre Segurança de Barragens (SNISB) of
  ANA, copy of 28 April 2026.
- Figure 1 inset: Natural Earth (public domain), in `cv/figuras/camadas/naturalearth_lowres/`.

## Data used but not redistributed

- MSWEP V3.16 (GloH2O, https://www.gloh2o.org/mswep/) served only as one of the reference products
  of the rainfall acceptance tests, from 2021 onwards. MSWEP is licensed CC BY-NC 4.0, and the
  GloH2O terms require prior written consent for redistribution, so no MSWEP series is included in
  this repository. The only MSWEP values given are the annual and June-to-September totals over
  each catchment in the acceptance summaries (`aceitacao_anual_*.csv`, `aceitacao_jun_set_*.csv`),
  results derived by the authors under the GloH2O terms; they remain subject to those terms and are
  not covered by the CC BY 4.0 grant above. Wang, X., et al. (2026). MSWEP V3. arXiv,
  doi:10.48550/arXiv.2602.01436.
- Gridded TerraClimate and MOD16 series: only the annual catchment values listed above are
  included.
- Raw station records downloaded from SP Águas (SIBH) are not included; the scripts that download
  them from the public SIBH service are in `cv/jg_dados/codigo/degrau1/`.
- Figure 1 also reads layers that are not redistributed here (terrain rasters derived from ANADEM,
  IBGE state boundaries, rain-gauge network); their sources and terms of use are listed in
  [cv/figuras/README.md](cv/figuras/README.md).
