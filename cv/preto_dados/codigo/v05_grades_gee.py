"""Etapa 3 do Preto, passo v05: grades de comparação no GEE para a aceitação (critério 5): CHIRPS diário e ERA5-Land diário.

Cópia do v05 da JG (`origem/jg_v05_grades_gee.py`), mesmo cálculo do diagnóstico da tese para o Preto (`origem/34_gee_series.py`): média no polígono a 1.000 m
(subdivide os pixels grossos, média ponderada pela área), uma série diária por produto. Polígono: união das 182
unidades da etapa 1 do Preto (EPSG 4326), simplificada a 0,0005 grau (cerca de 50 m) para caber na chamada.
- CHIRPS: UCSB-CHG/CHIRPS/DAILY, banda precipitation (mm/dia), dias do produto.
- ERA5-Land: ECMWF/ERA5_LAND/DAILY_AGGR, banda total_precipitation_sum (m) x 1000, dia UTC.
O IMERG vem da etapa 2 e o MSWEP dos arquivos locais (v05b).

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I v05_grades_gee.py
Saídas em ../chuva/grades/: chirps_diario_58585000.csv, era5land_diario_utc_58585000.csv e relatório
../chuva/relatorio_v05_grades_gee.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ee  # noqa: E402
import geopandas as gpd  # noqa: E402
import pandas as pd  # noqa: E402

from chuva_comum import CHUVA, ESTATICOS, agora_local, grava_json, inicia_log  # noqa: E402

GRADES = CHUVA / "grades"
ESCALA = 1000


def main() -> None:
    inicia_log("v05")
    GRADES.mkdir(parents=True, exist_ok=True)
    ee.Initialize(project="<GEE_PROJECT>")
    rel = {"inicio": agora_local()}
    g = gpd.read_file(ESTATICOS / "ottobacias_58585000.gpkg").to_crs(4326).geometry.union_all().simplify(0.0005)
    geom = ee.Geometry(json.loads(gpd.GeoSeries([g], crs=4326).to_json())["features"][0]["geometry"])
    rel["area_ee_km2"] = round(geom.area(10).getInfo() / 1e6, 2)
    print("área no EE (km²):", rel["area_ee_km2"])

    def media(img, banda):
        return img.reduceRegion(ee.Reducer.mean(), geom, ESCALA, maxPixels=1e10).get(banda)

    def serie_diaria(cid, banda, ini, fim, fator):
        col = ee.ImageCollection(cid).filterDate(ini, fim).select(banda)

        def f(img):
            return ee.Feature(None, {"d": img.date().format("YYYY-MM-dd"), "v": media(img, banda)})

        lst = col.map(f).reduceColumns(ee.Reducer.toList(2), ["d", "v"]).get("list").getInfo()
        return pd.Series({pd.Timestamp(d): (v * fator if v is not None else None) for d, v in lst},
                         dtype="float64").sort_index()

    for nome, cid, banda, fator, arq in (
            ("CHIRPS", "UCSB-CHG/CHIRPS/DAILY", "precipitation", 1.0, "chirps_diario_58585000.csv"),
            ("ERA5-Land", "ECMWF/ERA5_LAND/DAILY_AGGR", "total_precipitation_sum", 1000.0,
             "era5land_diario_utc_58585000.csv")):
        partes = []
        for a in range(2020, 2026):
            s = serie_diaria(cid, banda, f"{a}-01-01", f"{a + 1}-01-01", fator)
            partes.append(s)
            print(nome, a, len(s), round(float(s.sum()), 1))
        s = pd.concat(partes)
        s.to_frame("p_mm").to_csv(GRADES / arq)
        rel[nome] = {"dias": int(len(s)), "nulos": int(s.isna().sum()), "primeiro": str(s.index.min().date()),
                     "ultimo": str(s.index.max().date()),
                     "anual_mm": {int(k): round(float(v), 1) for k, v in s.groupby(s.index.year).sum().items()}}
    rel["fim"] = agora_local()
    grava_json(CHUVA / "relatorio_v05_grades_gee.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
