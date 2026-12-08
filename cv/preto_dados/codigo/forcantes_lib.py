"""Funcoes comuns da etapa 2 do Preto (ETP e IMERG do 58585000), no metodo do P1.

Copia da jg_dados/codigo/forcantes_lib.py (etapa 2 da JG) em que so mudam esta docstring e o bloco de constantes
(caminhos da bacia); o resto do modulo e igual ao da JG, conferido por AST no c02_copiar_origem_etapa2.py. Nesta
copia, ordem_jg() e areas_jg() leem H5_EST, que aqui e o estaticos_58585000.h5 (182 unidades da etapa 1), e
GPKG_PRETO continua sendo o gpkg das 245 pecas do P1 (portoes G1 e G2).

Codigo do P1 carregado das copias em codigo/origem (ver ORIGEM_ETAPA2.md):
- 22_calcular_pet_otto.py: ra_mm (FAO-56, eq. 21) e norm_cod; as linhas da PET diaria e horaria do main() sao
  replicadas em pet_diaria_p1 e pet_horaria_p1, sem mudar operacao nem ordem;
- 23_exportar_precip_gee.py: build_fc (poligono simplificado a 0,003 grau ou ponto no centroide em EPSG:31983);
- 24_consolidar_precip_area_md.py e 25_montar_dataset_precip.py: agregacao do IMERG de 30 min para 1 h (piso da hora,
  media) e reserva pelo centroide, replicadas em imerg_horario_area_p1, imerg_horario_centroide_p1 e imerg_final_p1.

Extracao: o P1 exportou para o Google Drive (Export.table.toDrive, que cai no G:); aqui a extracao e sincrona
(ee.data.computeFeatures), com as imagens de cada mes empilhadas em bandas (toBands, uma banda por imagem) e um
reduceRegions por mes. A equivalencia com a reducao imagem a imagem do P1 e conferida nas 245 pecas do P1 (portoes G1 e G2 desta etapa).
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import estaticos_lib as el  # corrige PROJ_LIB antes do geopandas; sha256 e carregar_modulo

import geopandas as gpd
import numpy as np
import pandas as pd

RAIZ = el.RAIZ
PRETO = el.PRETO
COD = el.COD
ORIGEM = el.ORIGEM
FORC = PRETO / "forcantes"
BRUTOS = FORC / "brutos"
GPKG_UNIDADES = PRETO / "estaticos" / "ottobacias_58585000.gpkg"  # 182 unidades da etapa 1 do Preto
H5_EST = PRETO / "estaticos" / "estaticos_58585000.h5"  # lido por ordem_jg() e areas_jg() nesta copia

# Preto (P1), so leitura
GPKG_PRETO = Path(r"D:\TTD_SCS_LSTM\data\processed\ottobacias_tc.gpkg")
H5_V2 = Path(r"D:\Tese\experimentos\chuva_qc\saida\dataset_58585000_telemqc.h5")
H5_IMERG_V2 = Path(r"D:\Tese\experimentos\chuva_qc\dados_origem\produtos\dataset_58585000_imerg.h5")
CSV_P1 = Path(r"D:\TTD_SCS_LSTM\encruzilhada\data\precip_csv")

ERA5 = ("ECMWF/ERA5_LAND/HOURLY", "temperature_2m")
IMERG = ("NASA/GPM_L3/IMERG_V07", "precipitation")
ESCALA_NATIVA = 11132   # escala do produto t2m e do centroide no exportar_precip_gee.py
ESCALA_AREA = 1000      # escala da versao por area do IMERG (consolidar_precip_area_md.py)
SPLITS = ("train", "val", "test")

_PET = None
_GEE = None


def agora() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def pet_mod():
    global _PET
    if _PET is None:
        _PET = el.carregar_modulo("calcular_pet_otto_p1", ORIGEM / "22_calcular_pet_otto.py")
    return _PET


def gee_mod():
    global _GEE
    if _GEE is None:
        _GEE = el.carregar_modulo("exportar_precip_gee_p1", ORIGEM / "23_exportar_precip_gee.py")
    return _GEE


def norm_cod(x) -> str:
    return pet_mod().norm_cod(x)


def grava_json(caminho: Path, obj) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


# ----------------------------------------------------------------------------------------------- ottobacias
def ordem_jg() -> list[str]:
    """Ordem das ottobacias da JG no h5 dos estaticos (eixo N das matrizes)."""
    import h5py
    with h5py.File(H5_EST, "r") as f:
        return [norm_cod(x) for x in f["ottobacia/cobacia"][:]]


def areas_jg() -> np.ndarray:
    import h5py
    with h5py.File(H5_EST, "r") as f:
        return f["ottobacia/area_km2"][:].astype(np.float64)


def lat_centroide(gpkg: Path) -> tuple[dict, list[str]]:
    """Latitude do centroide de cada ottobacia, como no calcular_pet_otto.py: gpkg em EPSG:4326 e centroide
    calculado nas coordenadas geograficas; coluna = primeira que comeca com 'cobacia'."""
    ot = gpd.read_file(gpkg).to_crs(4326)
    colcob = next(c for c in ot.columns if c.lower().startswith("cobacia"))
    ot["cob"] = ot[colcob].map(norm_cod)
    return dict(zip(ot["cob"], ot.geometry.centroid.y)), list(ot["cob"])


# ----------------------------------------------------------------------------------------------- PET do P1
def pet_diaria_p1(df: pd.DataFrame, lat_by_cob: dict) -> pd.DataFrame:
    """Replica as linhas do calcular_pet_otto.main() da leitura do t2m ate a pivot da PET diaria (mm/dia).
    df: colunas cob, t (ms desde a epoca, UTC) e mean (K), uma linha por hora e ottobacia."""
    m = pet_mod()
    df = df.copy()
    df["ts"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    df["cob"] = df["cob"].map(m.norm_cod)
    df["tc"] = pd.to_numeric(df["mean"], errors="coerce") - 273.15  # K -> C
    df["dia"] = df["ts"].dt.floor("D")
    g = df.groupby(["cob", "dia"])["tc"].agg(["min", "max", "mean"]).reset_index()
    g["lat"] = g["cob"].map(lat_by_cob)
    g["j"] = g["dia"].dt.dayofyear
    g["ra"] = m.ra_mm(g["lat"].values, g["j"].values)
    dt_amp = np.clip((g["max"] - g["min"]).values, 0, None)
    g["pet_dia"] = 0.0023 * g["ra"] * (g["mean"] + 17.8) * np.sqrt(dt_amp)  # mm/dia
    g["pet_dia"] = g["pet_dia"].clip(lower=0)
    return g.pivot_table(index="dia", columns="cob", values="pet_dia")


def pet_horaria_p1(petd: pd.DataFrame, cob_order: list[str], ts_s: np.ndarray) -> np.ndarray:
    """Replica a injecao do calcular_pet_otto.main(): PET horaria = PET do dia UTC / 24, em float32."""
    petd_ord = petd.reindex(columns=cob_order)
    dias = pd.to_datetime(np.asarray(ts_s, dtype="int64"), unit="s", utc=True).floor("D")
    peth = petd_ord.reindex(index=dias).to_numpy(np.float32) / 24.0  # mm/dia -> mm/h
    peth = np.nan_to_num(peth, nan=float(np.nanmean(petd.values)) / 24.0)
    return peth


# ----------------------------------------------------------------------------------------------- IMERG do P1
def imerg_horario_area_p1(df: pd.DataFrame) -> pd.DataFrame:
    """consolidar_precip_area_md.py: NaN preservado, piso da hora, media das meias horas, pivot (mm/h)."""
    df = df.copy()
    df["ts"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    df["cob"] = df["cob"].map(norm_cod)
    df["val"] = pd.to_numeric(df["mean"], errors="coerce") * 1.0
    df["ts"] = df["ts"].dt.floor("h")
    df = df.groupby(["ts", "cob"], as_index=False)["val"].mean()
    return df.pivot_table(index="ts", columns="cob", values="val", aggfunc="mean")


def imerg_horario_centroide_p1(df: pd.DataFrame) -> pd.DataFrame:
    """montar_dataset_precip.py (versao do centroide): NaN vira 0 antes da media, piso da hora, pivot (mm/h)."""
    df = df.copy()
    df["ts"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    df["cob"] = df["cob"].map(norm_cod)
    df["val"] = pd.to_numeric(df["mean"], errors="coerce").fillna(0.0) * 1.0
    df["ts"] = df["ts"].dt.floor("h")
    df = df.groupby(["ts", "cob"], as_index=False)["val"].mean()
    return df.pivot_table(index="ts", columns="cob", values="val", aggfunc="mean")


def imerg_final_p1(piv_area: pd.DataFrame, piv_cen: pd.DataFrame, cob_order: list[str],
                   ts_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reserva do consolidar_precip_area_md.py: onde a area e NaN, usa o centroide (ja com NaN -> 0 do
    montar_dataset_precip.py); depois NaN -> 0. Devolve a matriz (T, N) float32 e a mascara de reserva."""
    idx = pd.to_datetime(np.asarray(ts_s, dtype="int64"), unit="s", utc=True)
    cen = np.nan_to_num(piv_cen.reindex(index=idx, columns=cob_order).to_numpy(np.float32), nan=0.0)
    area = piv_area.reindex(index=idx, columns=cob_order).to_numpy(np.float32).copy()
    nan_mask = np.isnan(area)
    area[nan_mask] = cen[nan_mask]
    return np.nan_to_num(area, nan=0.0), nan_mask


# ----------------------------------------------------------------------------------------------- GEE
def ee_init():
    import ee
    ee.Initialize(project="<GEE_PROJECT>")
    return ee


def fc_p1(gpkg: Path, centroide: bool, cob_prefix: str = "cobacia"):
    """FeatureCollection pelo build_fc do P1 (copia sem edicao)."""
    return gee_mod().build_fc(str(gpkg), cob_prefix, centroide)


def _extrai_mes(asset: str, banda: str, fc, escala: int, ano: int, mes: int) -> pd.DataFrame:
    """Um mes: empilha as imagens do mes em bandas (toBands, uma banda por imagem) e faz um unico
    reduceRegions(mean); devolve o formato longo do CSV do P1 (cob, t em ms, mean). O instante de cada banda vem
    do system:time_start da imagem. (A versao com um reduceRegions por dia, mapeado no mes, deu "Too many
    concurrent aggregations" no GEE; ver explora/ef06.)"""
    import ee
    ini = ee.Date.fromYMD(ano, mes, 1)
    fim = ini.advance(1, "month")
    col = ee.ImageCollection(asset).select(banda).filterDate(ini, fim)
    pilha = col.toBands()
    red = pilha.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=escala)
    out = red.map(lambda f: ee.Feature(None, f.toDictionary()))
    tab = ee.data.computeFeatures({"expression": out, "fileFormat": "PANDAS_DATAFRAME"})
    # mapa banda -> instante (system:index -> system:time_start), lido da propria colecao, com a versao e o
    # status de cada imagem (o GEE troca imagens com o tempo; ver CRITERIOS_ETAPA2, mudanca das 22:27)
    pares = ee.List(col.iterate(
        lambda img, acc: ee.List(acc).add([img.get("system:index"), img.get("system:time_start"),
                                           img.get("system:version"), img.get("status")]), ee.List([])
    )).getInfo()
    t_por_indice = {str(p[0]): int(p[1]) for p in pares}
    bandas = [c for c in tab.columns if c.endswith("_" + banda)]
    longo = tab.melt(id_vars=["cob"], value_vars=bandas, var_name="banda", value_name="mean")
    longo["t"] = longo["banda"].str[: -(len(banda) + 1)].map(t_por_indice)
    if longo["t"].isna().any():
        raise RuntimeError(f"banda sem instante em {ano}-{mes:02d}")
    longo = longo[["cob", "t", "mean"]].copy()
    longo["t"] = longo["t"].astype("int64")
    longo["cob"] = longo["cob"].astype(str)
    longo["mean"] = pd.to_numeric(longo["mean"], errors="coerce").astype("float64")
    imagens = [{"indice": str(p[0]), "t": int(p[1]), "versao": p[2], "status": p[3]} for p in pares]
    return longo.sort_values(["t", "cob"], ignore_index=True), imagens


def extrai_meses(produto: tuple[str, str], fc, escala: int, meses: list[tuple[int, int]], destino: Path,
                 workers: int = 4, log=print) -> dict:
    """Extrai varios meses em paralelo, com repeticao em caso de erro, gravando um parquet por mes em destino.
    Mes ja gravado nao e baixado de novo. Devolve {AAAA-MM: n_imagens}."""
    destino.mkdir(parents=True, exist_ok=True)
    asset, banda = produto
    feitos = {}

    def tarefa(ano, mes):
        arq = destino / f"{ano}-{mes:02d}.parquet"
        meta = destino / f"{ano}-{mes:02d}.json"
        if arq.exists() and meta.exists():
            return ano, mes, json.loads(meta.read_text(encoding="utf-8"))["n_imagens"], "cache"
        espera = 10
        for tentativa in range(6):
            try:
                df, imagens = _extrai_mes(asset, banda, fc, escala, ano, mes)
                n_img = len(imagens)
                df.to_parquet(arq, index=False)
                meta.write_text(json.dumps({"n_imagens": n_img, "linhas": len(df), "gravado": agora(),
                                            "asset": asset, "banda": banda, "escala": escala,
                                            "imagens": imagens}), encoding="utf-8")
                return ano, mes, n_img, f"ok ({tentativa + 1}a tentativa)"
            except Exception as e:  # noqa: BLE001
                log(f"  {ano}-{mes:02d}: erro na tentativa {tentativa + 1}: {type(e).__name__}: {str(e)[:200]}")
                time.sleep(espera)
                espera = min(espera * 2, 120)
        raise RuntimeError(f"{ano}-{mes:02d} falhou em 6 tentativas")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(tarefa, a, m) for a, m in meses]
        for fu in as_completed(futs):
            ano, mes, n_img, st = fu.result()
            feitos[f"{ano}-{mes:02d}"] = n_img
            log(f"  {destino.name} {ano}-{mes:02d}: {n_img} imagens, {st}")
    return feitos


def le_brutos(destino: Path, meses: list[tuple[int, int]] | None = None) -> pd.DataFrame:
    arqs = sorted(destino.glob("*.parquet"))
    if meses is not None:
        quero = {f"{a}-{m:02d}.parquet" for a, m in meses}
        arqs = [a for a in arqs if a.name in quero]
    return pd.concat([pd.read_parquet(a) for a in arqs], ignore_index=True)


def meses_entre(a0: int, a1: int) -> list[tuple[int, int]]:
    return [(a, m) for a in range(a0, a1 + 1) for m in range(1, 13)]


def grade_horaria(inicio: str, fim: str) -> np.ndarray:
    """Grade horaria UTC em segundos (int64), rotulo no inicio da hora, inclusive nas duas pontas."""
    idx = pd.date_range(inicio, fim, freq="h", tz="UTC")
    return idx.as_unit("s").asi8.astype("int64")
