"""Copia para jg_dados/insumos, sem alterar, os demais rasters do CABra-H lidos no G: pela etapa 1 (declividade e
acumulacao das duas bacias e ponteiro e preenchido do Preto), com o SHA-256 da origem e da copia, e grava
insumos/ORIGEM_INSUMOS.md com todos os insumos copiados."""
import shutil, sys
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L
sys.stdout.reconfigure(encoding="utf-8")
CAB = Path(r"<CABRA_H_ROOT>\data\interim\tc_base")
INS = L.JG / "insumos"
pares = [(CAB / "62776800" / "slope.tif", "62776800_slope_graus_cabrah.tif"), (CAB / "62776800" / "filled.tif", "62776800_filled_cabrah.tif"),
         (CAB / "58585000" / "slope.tif", "58585000_slope_graus_cabrah.tif"), (CAB / "58585000" / "facc.tif", "58585000_facc_cabrah.tif"),
         (CAB / "58585000" / "pntr.tif", "58585000_pntr_cabrah.tif"), (CAB / "58585000" / "filled.tif", "58585000_filled_cabrah.tif")]
ja = [(CAB / "62776800" / "62776800_dem.tif", "62776800_dem_cabrah.tif"), (CAB / "62776800" / "pntr.tif", "62776800_pntr_cabrah.tif"),
      (CAB / "62776800" / "facc.tif", "62776800_facc_cabrah.tif"), (CAB / "58585000" / "58585000_dem.tif", "58585000_dem_cabrah.tif")]
linhas = [f"# Insumos copiados sem alteração\n\nAtualizado em {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')} por `codigo/c01_copiar_rasters_cabrah.py`. "
          "Rasters do CABra-H (`data/interim/tc_base/<código>/`, gerados por `scripts/23_tc_base_maidment.py`: ANADEM v1 reprojetado para EPSG:31983 a 30 m "
          "com faixa de 500 m; WhiteboxTools `fill_depressions_wang_and_liu`, `d8_pointer`, `d8_flow_accumulation` em células e `slope` em graus) e demais insumos.\n",
          "| Cópia | Origem | SHA-256 da origem | Cópia igual |", "|---|---|---|---|"]
for src, nome in pares + ja:
    dst = INS / nome
    if not dst.exists():
        shutil.copy2(src, dst)
    hs, hd = L.sha256(src), L.sha256(dst)
    linhas.append(f"| `{nome}` | `{src}` | `{hs}` | {'sim' if hs == hd else 'NÃO'} |")
    print(nome, hs[:12], hs == hd)
outros = [("poligono_62776800_anadem.gpkg", r"<CABRA_H_ROOT>\data\processed\bacias_anadem_424.gpkg (feição 62776800; arquivo de origem com SHA-256 8b5fd1a9107b9e8b..., igual à cópia do scratchpad)"),
          ("bhae_pecas_62776800.gpkg", r"recorte do D:\Tensor_Hydro\Mapa_TTD_SCS_LSTM\BHAE_CN2022.gpkg pelo polígono (j01)"),
          ("lulc_mapbiomas_c9_2022_62776800.tif", "GEE, projects/mapbiomas-public/assets/brazil/lulc/collection9/mapbiomas_collection90_integration_v1, banda classification_2022, 30 m, EPSG:31983 (j05)")]
linhas += ["", "Outros insumos gerados aqui:", ""] + [f"- `{a}`: {b}" for a, b in outros]
(INS / "ORIGEM_INSUMOS.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")
print("ok")
