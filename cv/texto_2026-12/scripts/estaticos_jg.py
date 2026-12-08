"""Relevo e uso do solo da JG (dentro do poligono da bacia) e conferencia dos numeros do Preto.

JG: DEM ANADEM v1 do CABra-H (62776800_dem_cabrah.tif) e MapBiomas Colecao 9, 2022
(lulc_mapbiomas_c9_2022_62776800.tif), recortados pelo poligono poligono_62776800_anadem.gpkg.
Preto: le o g510_area.json da conferencia da errata (A2 e A3), sem recalcular.
Grava ../numeros_estaticos.json. Uso: python -B estaticos_jg.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import geopandas as gpd  # rodar com PROJ_DATA e PROJ_LIB do pyproj do venv (o PROJ_LIB da maquina aponta para o PostGIS)
import numpy as np
import rasterio
from rasterio.mask import mask

sys.stdout.reconfigure(encoding="utf-8")
JG = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\insumos")
G510 = Path(r"D:\Artigo_JOH\artigo_forecasting\revisao_padrao_P1_2026-10-17\06_trio_decisoes\scripts\saidas_G1_G5\g510_area.json")
SAIDA = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao\texto_2026-12\numeros_estaticos.json")

NOMES = {3: "formacao florestal", 4: "formacao savanica", 5: "mangue", 9: "silvicultura", 11: "campo alagado",
         12: "formacao campestre", 15: "pastagem", 20: "cana", 21: "mosaico de usos", 23: "praia/duna",
         24: "area urbanizada", 25: "outras nao vegetadas", 29: "afloramento rochoso", 30: "mineracao",
         31: "aquicultura", 33: "rio, lago", 39: "soja", 40: "arroz", 41: "outras lavouras temporarias",
         46: "cafe", 47: "citrus", 48: "outras lavouras perenes", 49: "restinga arborizada", 50: "restinga herbacea",
         62: "algodao"}


def recorta(raster, geoms):
    # os dois rasters estao em EPSG:31983 (relatorio_j04_terreno_jg.json e ORIGEM_INSUMOS.md); o poligono
    # (EPSG:4326) vai para 31983 pelo pyproj; o rasterio so recorta pelas coordenadas.
    g = geoms.to_crs(epsg=31983)
    with rasterio.open(raster) as r:
        arr, _ = mask(r, g.geometry, crop=True, filled=False)
        return arr[0], "EPSG:31983"


pol = gpd.read_file(JG / "poligono_62776800_anadem.gpkg")
dem, crs_dem = recorta(JG / "62776800_dem_cabrah.tif", pol)
v = dem.compressed().astype(float)
lulc, crs_lulc = recorta(JG / "lulc_mapbiomas_c9_2022_62776800.tif", pol)
c = lulc.compressed()
c = c[c > 0]
u, n = np.unique(c, return_counts=True)
frac = {f"{int(k)} {NOMES.get(int(k), '?')}": round(100 * float(x) / c.size, 2) for k, x in sorted(zip(u, n), key=lambda t: -t[1])}
grupos = {
    "floresta e savana (3, 4, 12, 11)": [3, 4, 11, 12],
    "pastagem (15)": [15],
    "cana (20)": [20],
    "silvicultura (9)": [9],
    "citrus e outras perenes (47, 48, 46)": [46, 47, 48],
    "lavouras temporarias (39, 41, 40, 62)": [39, 40, 41, 62],
    "mosaico (21)": [21],
    "urbano (24)": [24],
    "agua (33, 31)": [31, 33],
}
grp = {k: round(100 * float(n[np.isin(u, ids)].sum()) / c.size, 2) for k, ids in grupos.items()}
out = {
    "gerado_em": datetime.now().astimezone().isoformat(timespec="seconds"),
    "script": str(Path(__file__).resolve()),
    "jg": {
        "elevacao_m": {"min": round(float(v.min()), 1), "p01": round(float(np.percentile(v, 1)), 1),
                        "mediana": round(float(np.median(v)), 1), "p99": round(float(np.percentile(v, 99)), 1),
                        "max": round(float(v.max()), 1), "celulas": int(v.size),
                        "origem": "62776800_dem_cabrah.tif (ANADEM v1, CABra-H) recortado por poligono_62776800_anadem.gpkg"},
        "mapbiomas_c9_2022_pct": frac,
        "mapbiomas_c9_2022_grupos_pct": grp,
        "origem_lulc": f"lulc_mapbiomas_c9_2022_62776800.tif recortado pelo poligono ({crs_lulc}); celulas validas {int(c.size)}",
    },
}
if G510.exists():
    g = json.loads(G510.read_text(encoding="utf-8"))
    out["preto_g510"] = {k: g.get(k) for k in ("elevacao_na_bacia", "dem_janela_7x7_estacao", "lulc_classes_na_bacia_pct", "lulc_agregados_pct")}
SAIDA.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1)[:4000])
