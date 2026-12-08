"""Passo 1b: postos fluviométricos telemétricos candidatos a referência (regra 2.1.8 dos CRITERIOS para Buri).

Lê só o inventário (metadados), antes de baixar qualquer série. Lista os telemétricos fluviométricos dos rios
Apiaí-Guaçu e Paranapanema e os do Jacaré-Guaçu, com área de drenagem e distância ao posto-alvo, e aplica a
regra: mesmo rio, ou calha que recebe o Apiaí-Guaçu, área entre 0,5 e 2 vezes a de Buri, a mais próxima dela.
Saída: saida/vizinhos_fluvio.csv.
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd

from comum import DADOS, SAIDA

ALVOS = {"64119000": "BURI", "62776800": "JG"}


def main() -> None:
    inv = pd.read_parquet(DADOS / "inventario" / "inventario_SP_PR.parquet")
    tel = inv[(inv.Tipo_Estacao_Telemetrica == "1") & (inv.Tipo_Estacao == "Fluviometrica")].copy()
    rio = tel.Rio_Nome.fillna("").str.upper()
    sel = tel[rio.str.contains("APIA") | rio.str.contains("PARANAPANEMA") | rio.str.contains("JACAR")].copy()
    g = gpd.GeoDataFrame(sel, geometry=gpd.points_from_xy(sel.lon, sel.lat), crs=4326).to_crs(31982)
    linhas = []
    for cod, nome in ALVOS.items():
        a = g[g.codigo == cod].iloc[0]
        for _, r in g.iterrows():
            if r.codigo == cod:
                continue
            linhas.append({"alvo": nome, "codigo_alvo": cod, "area_alvo": a.area_km2, "codigo": r.codigo,
                           "nome": r.Estacao_Nome, "rio": r.Rio_Nome, "area_km2": r.area_km2,
                           "razao_area": r.area_km2 / a.area_km2 if pd.notna(r.area_km2) else None,
                           "dist_km": a.geometry.distance(r.geometry) / 1000, "operadora": r.Operadora_Sigla,
                           "telem_ini": r.Data_Periodo_Telemetrica_Inicio, "telem_fim": r.Data_Periodo_Telemetrica_Fim,
                           "operando": r.Operando})
    out = pd.DataFrame(linhas)
    out = out[out.dist_km <= 150].sort_values(["alvo", "dist_km"])
    SAIDA.mkdir(exist_ok=True)
    out.to_csv(SAIDA / "vizinhos_fluvio.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(out.drop(columns=["codigo_alvo"]).round(3).to_string(index=False))
    b = out[(out.alvo == "BURI") & out.razao_area.between(0.5, 2.0)
            & out.rio.str.upper().str.contains("APIA|PARANAPANEMA")]
    print("\nBuri, candidatos pela regra 2.1.8 (área de 0,5 a 2 vezes, Apiaí-Guaçu ou Paranapanema):")
    print(b.round(3).to_string(index=False) if len(b) else "  nenhum")


if __name__ == "__main__":
    main()
