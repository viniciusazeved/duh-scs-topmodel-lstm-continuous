"""Funções próprias da etapa 3 do Preto (critérios em ../chuva/CRITERIOS_ETAPA3.md).

A conta da V1 e da V2 é a da `chuva_lib.py` (cópia byte a byte da JG). Aqui ficam só a carga das entradas e o que é
próprio do Preto com 2020:
- janela P1 (critérios 2.2 e 3.2): telemetria e convencionais das cópias da tese, como no P1;
- janela 2020 (2.3, 2.4 e 3.2): telemetria baixada no v01 (horas antes de 2021-01-01 00:00 UTC) mais as 10 primeiras
  horas de 2021 da série do P1, só dos postos da rede de 2020; convencionais de 2019-12-01 a 2021-01-07;
- regra da R4 com 2020 (3.5), C1 por janela (3.3) e a emenda das máscaras em 2021-01-01 00:00 UTC (3.2 e 3.6);
- centroides das 245 peças do P1 e das 182 unidades (EPSG 31983) e o IMERG de cada caso (4.2 e 4.3).
"""

from __future__ import annotations

import h5py
import geopandas as gpd
import numpy as np
import pandas as pd

import chuva_lib as cl
from chuva_comum import CHUVA, ESTATICOS, FORCANTES, TESE_QC

ORIG = TESE_QC / "dados_origem"
SAIDA_TESE = TESE_QC / "saida"
POSTOS = CHUVA / "postos"
EPSG = 31983
SPLITS = ("train", "val", "test")
CORTE = pd.Timestamp("2021-01-01 00:00", tz="UTC")        # emenda das máscaras e das fontes de telemetria
FIM_TEL_2020 = pd.Timestamp("2021-01-01 10:00", tz="UTC")  # exclusivo: a janela 2020 vê até 2021-01-01 09:00 UTC
CONV_P1 = ("2020-12-01", "2026-01-08")                    # [início, fim), como o carrega_convencionais do P1
CONV_2020 = ("2019-12-01", "2021-01-08")
CONV_TUDO = ("2019-12-01", "2026-01-08")
ULTIMO_DIA_2020 = pd.Timestamp("2020-12-31")               # dias convencionais da janela 2020 que podem ser mexidos
P1_FORA_R4 = ["02143087", "02244157"]                      # resumo_construcao.json da tese
PARAMS_2020 = cl.Params(r4_alto=float("inf"))             # R4 da biblioteca desligada na janela 2020 (critério 3.5)
BORDA_P1 = pd.date_range("2021-01-01 00:00", "2021-01-01 09:00", freq="h", tz="UTC")  # dia convencional 2021-01-01


def norm_cod(x) -> str:
    s = (x.decode() if isinstance(x, bytes) else str(x)).strip()
    return s[:-2] if s.endswith(".0") else s


# ---------------------------------------------------------------------------------------------- postos e séries

def meta_p1() -> pd.DataFrame:
    meta = pd.read_parquet(ORIG / "postos_md" / "postos_meta.parquet")
    meta["codigo"] = meta.codigo.astype(str).str.zfill(8)
    return meta.set_index("codigo")


def _pivo_telem(ser: pd.DataFrame) -> pd.DataFrame:
    ser = ser.copy()
    ser["codigo"] = ser.codigo.astype(str).str.zfill(8)
    ser["data_hora"] = pd.to_datetime(ser.data_hora, utc=True)
    cods = sorted(ser.codigo.unique())
    return ser.pivot_table(index="data_hora", columns="codigo", values="chuva_mm", aggfunc="sum").reindex(columns=cods)


def telem_p1() -> pd.DataFrame:
    """Matriz hora (UTC) x posto do P1, como no idw_telem.postos da tese."""
    return _pivo_telem(pd.read_parquet(ORIG / "postos_md" / "postos_telem_series.parquet"))


def telem_2020() -> pd.DataFrame:
    """Telemetria baixada no v01, só as horas antes de 2021-01-01 00:00 UTC (critério 2.3)."""
    s = pd.read_parquet(POSTOS / "postos_telem_series_2020.parquet")
    s["data_hora"] = pd.to_datetime(s.data_hora, utc=True)
    return _pivo_telem(s[s.data_hora < CORTE])


def _serie_conv() -> pd.DataFrame:
    ps = pd.read_parquet(ORIG / "postos_md" / "postos_series.parquet")
    ps["codigo"] = ps.codigo.astype(str).str.zfill(8)
    ps["data"] = pd.to_datetime(ps.data)
    comp = pd.read_parquet(POSTOS / "convencionais_complemento_2020.parquet")
    if len(comp):
        comp["codigo"] = comp.codigo.astype(str).str.zfill(8)
        comp["data"] = pd.to_datetime(comp.data)
        comp = comp[comp.data <= ULTIMO_DIA_2020][["codigo", "data", "chuva_mm"]]
        ps = pd.concat([ps[["codigo", "data", "chuva_mm"]], comp], ignore_index=True)
    return ps


def conv(intervalo: tuple[str, str], sem_complemento: bool = False) -> pd.DataFrame:
    """Dia convencional x posto no intervalo [início, fim), como o carrega_convencionais da tese."""
    if sem_complemento:
        ps = pd.read_parquet(ORIG / "postos_md" / "postos_series.parquet")
        ps["codigo"] = ps.codigo.astype(str).str.zfill(8)
        ps["data"] = pd.to_datetime(ps.data)
    else:
        ps = _serie_conv()
    ps = ps[(ps.data >= intervalo[0]) & (ps.data < intervalo[1])]
    return ps.pivot_table(index="data", columns="codigo", values="chuva_mm", aggfunc="sum")


# ---------------------------------------------------------------------------------------------- geometria e IMERG

def centroides_245() -> tuple[np.ndarray, list[str], gpd.GeoDataFrame]:
    ot = gpd.read_file(ORIG / "geo" / "ottobacias_tc.gpkg").to_crs(EPSG)
    colc = next(c for c in ot.columns if c.lower().startswith("cobacia"))
    ot["cob"] = ot[colc].map(norm_cod)
    cen = ot.set_index("cob").geometry.centroid
    ordem = list(ot["cob"])
    return np.array([[cen[k].x, cen[k].y] for k in ordem]), ordem, ot


def centroides_182() -> tuple[np.ndarray, list[str], np.ndarray, gpd.GeoDataFrame]:
    with h5py.File(ESTATICOS / "estaticos_58585000.h5", "r") as f:
        ordem = [x.decode() if isinstance(x, bytes) else str(x) for x in f["ottobacia/cobacia"][:]]
        area = f["ottobacia/area_km2"][:].astype(np.float64)
    ot = gpd.read_file(ESTATICOS / "ottobacias_58585000.gpkg").to_crs(EPSG)
    ot["cob"] = ot["cobacia_merged"].astype(str)
    ot = ot.set_index("cob").loc[ordem]
    cen = ot.geometry.centroid
    return np.array([[cen[k].x, cen[k].y] for k in ordem]), ordem, area, ot


def grade_p1() -> dict[str, pd.DatetimeIndex]:
    out = {}
    with h5py.File(SAIDA_TESE / "dataset_58585000_telemqc.h5", "r") as f:
        for s in SPLITS:
            out[s] = pd.to_datetime(f[f"{s}/timestamps"][:].astype("int64"), unit="s", utc=True)
    return out


def imerg_p1_245(ordem: list[str]) -> pd.DataFrame:
    """IMERG por ottobacia do h5 do IMERG da V2 do P1 (cópia da tese), nas horas da grade do P1."""
    partes = []
    with h5py.File(ORIG / "produtos" / "dataset_58585000_imerg.h5", "r") as f:
        for s in SPLITS:
            idx = pd.to_datetime(f[f"{s}/timestamps"][:].astype("int64"), unit="s", utc=True)
            partes.append(pd.DataFrame(f[f"{s}/precipitation"][:].astype(np.float64), index=idx))
    im = pd.concat(partes)
    im.columns = ordem
    return im


def imerg_2020_245(ordem: list[str]) -> pd.DataFrame:
    """IMERG das 245 peças da etapa 2 (cadeia completa), só as horas antes de 2021-01-01 00:00 UTC (critério 4.2)."""
    z = np.load(FORCANTES / "_intermediarios" / "imerg_horario_p1_245.npz", allow_pickle=False)
    t = pd.to_datetime(z["timestamps"].astype("int64"), unit="s", utc=True)
    cob = [norm_cod(x) for x in z["cobacia"]]
    im = pd.DataFrame(z["imerg"].astype(np.float64), index=t, columns=cob)[ordem]
    return im[im.index < CORTE]


def forcantes_182(ordem: list[str]) -> tuple[pd.DatetimeIndex, pd.DataFrame]:
    with h5py.File(FORCANTES / "forcantes_58585000.h5", "r") as f:
        grade = pd.to_datetime(f["timestamps"][:].astype("int64"), unit="s", utc=True)
        cob_f = [x.decode() if isinstance(x, bytes) else str(x) for x in f["cobacia"][:]]
        im = pd.DataFrame(f["imerg"][:].astype(np.float64), index=grade, columns=cob_f)
    assert cob_f == ordem, "ordem das unidades difere entre forçantes e estáticos"
    return grade, im


# ---------------------------------------------------------------------------------------------- janelas de QC

def janela_p1(meta: pd.DataFrame) -> dict:
    """QC do P1: entradas do critério 2.2, C1 (não pode tirar série) e chuva_lib.qc com os Params do P1."""
    piv = telem_p1()
    cv = conv(CONV_P1, sem_complemento=True)
    cv, teste_c1 = cl.c1_convencionais(piv, cv)
    mask, tab, res = cl.qc(piv, meta, cv, EPSG)
    return {"piv": piv, "conv": cv, "c1": teste_c1, "mask": mask, "tab": tab, "res": res}


def janela_2020(meta: pd.DataFrame, piv_p1: pd.DataFrame) -> dict:
    """QC de 2020 (critérios 3.2 a 3.5): telemetria de 2020 mais as 10 primeiras horas de 2021 do P1, só dos postos da
    rede de 2020; convencionais de 2019-12-01 a 2021-01-07; C1 da janela; R4 da biblioteca desligada e regra 3.5."""
    p20 = telem_2020()
    rede = list(p20.columns)
    borda = piv_p1[(piv_p1.index >= CORTE) & (piv_p1.index < FIM_TEL_2020)].reindex(columns=rede)
    piv = pd.concat([p20, borda]).sort_index()
    piv = piv[~piv.index.duplicated(keep="first")]
    cv = conv(CONV_2020)
    cv, teste_c1 = cl.c1_convencionais(piv, cv)
    mask, tab, res = cl.qc(piv, meta, cv, EPSG, PARAMS_2020)
    fora, det = regra_r4_2020(res["_extras"]["razao_a"], list(piv_p1.columns))
    for c in fora:
        mask[c] = True
    if fora:
        linhas = pd.DataFrame([(c, "série inteira", "R4", np.nan, np.nan, meta.nome.get(c)) for c in fora],
                              columns=tab.columns)
        tab = pd.concat([tab, linhas], ignore_index=True)
    return {"piv": piv, "rede": rede, "conv": cv, "c1": teste_c1, "mask": mask, "tab": tab, "res": res,
            "fora_r4": fora, "r4_detalhe": det}


def regra_r4_2020(razao_a: pd.DataFrame, tel_p1: list[str]) -> tuple[list[str], dict]:
    """Critério 3.5: (i) os tirados pelo P1 saem em 2020; (ii) os demais do P1 ficam; (iii) posto só de 2020 sai se a
    razão do ano válido passar de 2,0 em todos os anos válidos (n < 3); sem ano válido, fica."""
    fora, det = [], {}
    for c in razao_a.columns:
        v = razao_a[c].dropna()
        if c in P1_FORA_R4:
            sai, motivo = True, "(i) tirado pela R4 do P1"
        elif c in tel_p1:
            sai, motivo = False, "(ii) telemétrico do P1, decisão do P1 mantida"
        else:
            n_alto = int((v > 2.0).sum())
            sai = bool(len(v) > 0 and n_alto == len(v))
            motivo = "(iii) só de 2020"
        det[c] = {"anos_validos": int(len(v)), "razoes_validas": {int(a): round(float(x), 3) for a, x in v.items()},
                  "acima_de_2": int((v > 2.0).sum()), "sai": bool(sai), "motivo": motivo}
        if sai:
            fora.append(c)
    return fora, det


def emenda(j20: dict, jp1: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Telemetria e máscara de 2020 a 2025 (critérios 3.2 e 3.6): antes de 2021-01-01 00:00 UTC, as da janela 2020;
    a partir dela, as da janela P1. Postos tirados pela R4 do P1 ficam fora também em 2020."""
    a_piv = j20["piv"][j20["piv"].index < CORTE]
    a_msk = j20["mask"].loc[a_piv.index]
    cols = sorted(set(a_piv.columns) | set(jp1["piv"].columns))
    piv = pd.concat([a_piv.reindex(columns=cols), jp1["piv"].reindex(columns=cols)])
    msk = pd.concat([a_msk.reindex(columns=cols, fill_value=False), jp1["mask"].reindex(columns=cols, fill_value=False)])
    for c in P1_FORA_R4:
        if c in msk.columns:
            msk[c] = True
    assert piv.index.is_monotonic_increasing and not piv.index.duplicated().any()
    return piv, msk.astype(bool)


def conv_v2(j20: dict) -> pd.DataFrame:
    """Convencionais da V2 (2.2 e 2.4): de 2019-12-01 a 2026-01-07; série que a C1 tirou na janela 2020 sai só nos dias
    convencionais até 2020-12-31."""
    cv = conv(CONV_TUDO)
    for c in j20["c1"][j20["c1"].sai].codigo if len(j20["c1"]) else []:
        if c in cv.columns:
            cv.loc[cv.index <= ULTIMO_DIA_2020, c] = np.nan
    return cv
