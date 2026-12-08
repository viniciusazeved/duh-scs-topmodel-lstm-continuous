"""Passo 3a: pluviômetros do inventário da ANA a até 20 km de cada bacia (JG e Buri).

Polígonos do CABra-H (cópia do levantamento em scratchpad/bacia2/cabrah_copia/subbacias_anadem_streamlit.gpkg),
distância do ponto ao polígono em EPSG 31982 (CRITERIOS 2.3.4). Entram todos os registros do inventário de SP e PR
com pluviômetro (Tipo_Estacao_Pluviometro = 1) ou do tipo pluviométrico, de qualquer operadora; quem é convencional
de fato se decide pela existência de série diária (HidroSerieChuva), no passo seguinte.
Saídas: dados/chuva_convencional/postos_20km.parquet e saida/postos_chuva_20km.csv.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd

from comum import DADOS, GPKG_BACIAS, SAIDA, log, configura_log

BACIAS = {"JG": "62776800", "BURI": "64119000"}
RAIO_KM = 20.0
EPSG_M = 31982


def poligonos() -> dict[str, object]:
    sub = gpd.read_file(GPKG_BACIAS)
    sub["codigo"] = sub["codigo"].astype(str).str.zfill(8)
    out = {}
    for nome, cod in BACIAS.items():
        s = sub[sub.codigo == cod]
        if s.empty:
            raise SystemExit(f"polígono {cod} não encontrado")
        out[nome] = s.to_crs(EPSG_M).geometry.union_all()
        log.info("%s (%s): CRS original %s, área do polígono %.1f km²", nome, cod, sub.crs, out[nome].area / 1e6)
    return out


def main() -> None:
    configura_log("s04a_postos_chuva")
    inv = pd.read_parquet(DADOS / "inventario" / "inventario_SP_PR.parquet")
    pluv = inv[((inv.Tipo_Estacao_Pluviometro == "1") | (inv.Tipo_Estacao == "Pluviometrica"))
               & inv.lat.notna() & inv.lon.notna()].copy()
    log.info("registros com pluviômetro ou do tipo pluviométrico (SP e PR): %d", len(pluv))
    pts = gpd.GeoDataFrame(pluv, geometry=gpd.points_from_xy(pluv.lon, pluv.lat), crs=4326).to_crs(EPSG_M)
    linhas = []
    for nome, poli in poligonos().items():
        d = pts.geometry.distance(poli) / 1000.0
        sel = pts[d <= RAIO_KM].copy()
        sel["bacia"] = nome
        sel["dist_km"] = d[d <= RAIO_KM].round(3)
        sel["dentro"] = sel["dist_km"] <= 0.0
        linhas.append(sel)
        log.info("%s: %d registros a até %.0f km (%d dentro)", nome, len(sel), RAIO_KM, int(sel.dentro.sum()))
    out = pd.concat(linhas)
    cols = ["bacia", "codigo", "Estacao_Nome", "Tipo_Estacao", "Tipo_Estacao_Pluviometro", "Tipo_Estacao_Telemetrica",
            "Tipo_Estacao_Registrador_Chuva", "Operadora_Sigla", "Responsavel_Sigla", "Operando", "lat", "lon",
            "dist_km", "dentro", "Data_Periodo_Pluviometro_Inicio", "Data_Periodo_Pluviometro_Fim",
            "Data_Periodo_Telemetrica_Inicio", "Data_Periodo_Telemetrica_Fim", "Data_Ultima_Atualizacao",
            "Municipio_Nome", "UF_Estacao"]
    out = pd.DataFrame(out[cols]).sort_values(["bacia", "dist_km"])
    (DADOS / "chuva_convencional").mkdir(parents=True, exist_ok=True)
    out.to_parquet(DADOS / "chuva_convencional" / "postos_20km.parquet", index=False)
    out.to_csv(SAIDA / "postos_chuva_20km.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 300)
    print(out.drop(columns=["Data_Periodo_Telemetrica_Inicio", "Data_Periodo_Telemetrica_Fim", "Municipio_Nome"])
          .to_string(index=False))


if __name__ == "__main__":
    main()
