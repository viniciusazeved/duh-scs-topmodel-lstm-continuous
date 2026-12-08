"""Etapa 1 do Preto, passo 0 (criterio 0a): copia para estaticos/insumos, sem alterar, os rasters do CABra-H do
58585000 e guarda a feicao 58585000 do poligono ANADEM e as 182 linhas do 58585000 da tabela ottobacias_tc.parquet,
com o SHA-256 da origem e da copia, conferido contra o registrado na etapa 1 da JG. Registra tambem o SHA-256 das
entradas lidas no lugar (so leitura). Grava estaticos/insumos/ORIGEM_INSUMOS.md."""
from __future__ import annotations

import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402  (antes de geopandas: corrige o PROJ_LIB)

import geopandas as gpd  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
CAB = Path(r"<CABRA_H_ROOT>\data\interim\tc_base\58585000")
POL = Path(r"<CABRA_H_ROOT>\data\processed\bacias_anadem_424.gpkg")
TAB = Path(r"<CABRA_H_ROOT>\data\processed\ottobacias_tc.parquet")
INS = L.PRETO / "estaticos" / "insumos"
INS.mkdir(parents=True, exist_ok=True)
JG_INS_MD = L.RAIZ / "jg_dados" / "insumos" / "ORIGEM_INSUMOS.md"
SHA_POL_JG = "8b5fd1a9107b9e8bd61ddcd925a5fc149f4fb8d9e675ef0d079ca56eb6553bd7"  # relatorio_j01_ottobacias.json
SHA_TAB_JG = "d9455c6c7e24cf890fc2861902f14123bdc16d55f558b77ae84cb874d5d516af"  # relatorio_j01_ottobacias.json

reg_jg = {}
for ln in JG_INS_MD.read_text(encoding="utf-8").splitlines():
    m = re.match(r"\| `([^`]+)` \| `([^`]+)` \| `([0-9a-f]{64})` \|", ln)
    if m:
        reg_jg[m.group(2)] = m.group(3)

agora = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
lin = [f"# Insumos da etapa 1 do Preto\n\nAtualizado em {agora} por `codigo/c01_copiar_insumos.py`. Rasters do CABra-H "
       "(`data/interim/tc_base/58585000/`, gerados pelo `scripts/23_tc_base_maidment.py` do CABra-H: ANADEM v1 reprojetado "
       "para EPSG:31983 a 30 m com faixa de 500 m; WhiteboxTools `fill_depressions_wang_and_liu`, `d8_pointer`, "
       "`d8_flow_accumulation` em células e `slope` em graus) copiados sem alteração. A última coluna compara o SHA-256 da "
       "origem com o registrado em `jg_dados/insumos/ORIGEM_INSUMOS.md`.\n",
       "| Cópia | Origem | SHA-256 da origem | Cópia igual | Igual ao registrado na JG |", "|---|---|---|---|---|"]
falhas = []
for src_nome, dst_nome in (("58585000_dem.tif", "58585000_dem_cabrah.tif"), ("pntr.tif", "58585000_pntr_cabrah.tif"),
                           ("facc.tif", "58585000_facc_cabrah.tif"), ("slope.tif", "58585000_slope_graus_cabrah.tif"),
                           ("filled.tif", "58585000_filled_cabrah.tif")):
    src, dst = CAB / src_nome, INS / dst_nome
    if not dst.exists():
        shutil.copy2(src, dst)
    hs, hd = L.sha256(src), L.sha256(dst)
    rj = reg_jg.get(str(src))
    cj = "sem registro" if rj is None else ("sim" if rj == hs else "NÃO")
    if hs != hd or cj == "NÃO":
        falhas.append(dst_nome)
    lin.append(f"| `{dst_nome}` | `{src}` | `{hs}` | {'sim' if hs == hd else 'NÃO'} | {cj} |")
    print(dst_nome, hs[:12], hs == hd, cj)

# poligono: so a feicao 58585000
hp = L.sha256(POL)
b = gpd.read_file(POL)
b["codigo"] = b["codigo"].astype(str).str.zfill(8)
b = b[b.codigo == L.COD].copy()
assert len(b) == 1
pol_dst = INS / "poligono_58585000_anadem.gpkg"
b.to_file(pol_dst, driver="GPKG")
rt = gpd.read_file(pol_dst)
wkb_igual = rt.geometry.iloc[0].wkb == b.geometry.iloc[0].wkb
print("poligono", hp[:12], "igual ao da JG:", hp == SHA_POL_JG, "WKB igual apos gravar:", wkb_igual)
if hp != SHA_POL_JG or not wkb_igual:
    falhas.append("poligono")

# tabela: as 182 linhas do 58585000
ht = L.sha256(TAB)
t = pd.read_parquet(TAB)
tp = t[t.bacia_mae_codigo.astype(str) == L.COD].copy()
tab_dst = INS / "cabrah_ottobacias_tc_58585000.csv"
tp.to_csv(tab_dst, index=False)
rt2 = pd.read_csv(tab_dst, dtype={"bacia_mae_codigo": str, "cobacia_merged": str})
num = [c for c in tp.columns if c not in ("bacia_mae_codigo", "cobacia_merged")]
csv_igual = bool(len(rt2) == len(tp) and (rt2[num].fillna(-1e300).to_numpy() == tp[num].fillna(-1e300).to_numpy()).all()
                 and list(rt2.cobacia_merged) == list(tp.cobacia_merged.astype(str)))
print("tabela", ht[:12], "igual a da JG:", ht == SHA_TAB_JG, "linhas", len(tp), "csv identico ao parquet:", csv_igual)
if ht != SHA_TAB_JG or not csv_igual:
    falhas.append("tabela")

lin += ["", "Feições e linhas guardadas de arquivos maiores:", "",
        "| Arquivo aqui | Origem | SHA-256 do arquivo de origem | Igual ao lido na JG | Conferência |", "|---|---|---|---|---|",
        f"| `poligono_58585000_anadem.gpkg` | `{POL}` (feição 58585000) | `{hp}` | {'sim' if hp == SHA_POL_JG else 'NÃO'} | WKB igual depois de gravar: {'sim' if wkb_igual else 'NÃO'} |",
        f"| `cabrah_ottobacias_tc_58585000.csv` | `{TAB}` (linhas do 58585000) | `{ht}` | {'sim' if ht == SHA_TAB_JG else 'NÃO'} | {len(tp)} linhas; CSV relido igual ao parquet: {'sim' if csv_igual else 'NÃO'} |"]

# entradas lidas no lugar (so leitura)
lidas = [
    Path(r"D:\TTD_SCS_LSTM\data\processed\ottobacias_tc.gpkg"),
    Path(r"D:\TTD_SCS_LSTM\data\processed\ottobacias_tc.csv"),
    Path(r"D:\TopModel_HUD_LSTM\data\processed\ottobacias.gpkg"),
    L.PRETO / "dataset_58585000_telemqc.h5",
    Path(r"D:\Tese\experimentos\chuva_qc\saida\dataset_58585000_telemqc.h5"),
    Path(r"D:\TTD_SCS_LSTM\data\raw\rasters\tc_seconds.tif"),
    Path(r"D:\Tensor_Hydro\ttd_scs_lstm\data\processed\lulc\lulc_2022.tif"),
    L.PRETO / "alternativas" / "twi_attrs_58585000_rasters_cabrah_wangliu.npz",
    L.RAIZ / "jg_dados" / "estaticos" / "relatorio_j03b_tc_p1_receita.json",
    L.RAIZ / "jg_dados" / "estaticos" / "estaticos_62776800.h5",
    L.RAIZ / "jg_dados" / "estaticos" / "estaticos_62776800.csv",
    L.RAIZ / "jg_dados" / "trabalho" / "jg_tc" / "tc_base_62776800.tif",
    L.RAIZ / "jg_dados" / "trabalho" / "jg_tc" / "tc_manning_2022_62776800.tif",
]
lin += ["", "Entradas lidas no lugar, sem cópia (só leitura):", "", "| Arquivo | SHA-256 |", "|---|---|"]
for p in lidas:
    lin.append(f"| `{p}` | `{L.sha256(p)}` |")
bh = Path(r"D:\Tensor_Hydro\Mapa_TTD_SCS_LSTM\BHAE_CN2022.gpkg")
st = bh.stat()
lin.append(f"| `{bh}` | não calculado (5,9 GB, lido por bbox); tamanho {st.st_size} bytes, modificado em "
           f"{datetime.fromtimestamp(st.st_mtime).astimezone().strftime('%Y-%m-%d %H:%M:%S %z')}, como registrado na JG |")
lin += ["", "Gerados nesta etapa (descritos no `../LEIA-ME.md`): `bhae_pecas_58585000.gpkg` (e01), `conferencia_unidades_vs_cabrah.csv` (e01), "
        "`cn_58585000.csv` (e02), `lulc_mapbiomas_c9_2022_58585000.tif` (e03, GEE), `tc_58585000.csv` e `tc_245_pecas_58585000.csv` (e03), "
        "`twi_58585000_unidades.csv` (e04)."]
(INS / "ORIGEM_INSUMOS.md").write_text("\n".join(lin) + "\n", encoding="utf-8")
print("falhas:", falhas if falhas else "nenhuma")
print("ok")
