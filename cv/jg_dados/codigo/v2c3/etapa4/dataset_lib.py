"""Utilidades da etapa 4 (dataset da JG e pulsos do Preto): caminhos, grade, log, hash, vazão horária e detector.

Cópia para a V2c (`codigo/v2c/etapa4/`, critério 8.1 do `chuva/v2c/CRITERIOS_V2C.md`): só mudam a pasta do código de
origem (COD), a dos logs (LOGS) e a função configura(), que torna o h5 da chuva e a pasta de saída parâmetros.

Critérios em `../dataset/CRITERIOS_ETAPA4.md`. A vazão horária segue o item 1.1 (média das leituras de 15 min na hora
UTC, carimbo da ANA lido como UTC-3 fixo); o detector de pulsos é a cópia sem edição `origem/37_pulsos_comum.py`,
carregada daqui por caminho (o nome começa com dígito).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

COD = Path(__file__).resolve().parents[2]        # V2c: a pasta codigo/ da etapa 4 (origem/, vendor/; só leitura)
LOGS = Path(__file__).resolve().parents[1]       # V2c: os logs vão para codigo/v2c/
JG = COD.parent                                   # .../nova_versao/jg_dados
NV = JG.parent                                    # .../nova_versao
DATASET = JG / "dataset"
FOLDS = DATASET / "folds"
PULSOS_JG = DATASET / "pulsos"
PRETO = NV / "preto_dados"
PULSOS_PRETO = PRETO / "pulsos"
ESTATICOS_H5 = JG / "estaticos" / "estaticos_62776800.h5"
FORCANTES_H5 = JG / "forcantes" / "forcantes_62776800.h5"
CHUVA_H5 = JG / "chuva" / "chuva_v2_62776800.h5"
PRETO_H5 = PRETO / "dataset_58585000_telemqc.h5"
PRETO_TWI_NPZ = PRETO / "twi_attrs_58585000_corrigido_percentual.npz"
PRETO_FOLD_CONTROLE = Path(r"D:\Tese\experimentos\cv_anual\data_qc\fold_2022.h5")
PORTAO = Path(r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG")
TELEM_LONGO = PORTAO / "dados" / "telemetria" / "telem_JG_longo.parquet"
HORARIO_PORTAO = PORTAO / "dados" / "derivados" / "horario.parquet"
MASCARA_ESTUDO = PORTAO / "usinas_pulsos" / "saida" / "pulsos_mascara_horaria.csv"
CRITERIOS = DATASET / "CRITERIOS_ETAPA4.md"
SAIDA = DATASET                                   # V2c: pasta de saída (h5 base, folds, relatórios); ver configura()


def configura(chuva_h5: Path, saida: Path) -> None:
    """V2c (critério 8.1 do CRITERIOS_V2C.md): o h5 da chuva e a pasta de saída viram parâmetros; a vazão-alvo e a
    máscara de pulsos continuam lidas de DATASET (a pasta da etapa 4)."""
    global CHUVA_H5, SAIDA
    CHUVA_H5 = Path(chuva_h5)
    SAIDA = Path(saida)

CODIGO = "62776800"
T0_GRADE = pd.Timestamp("2016-01-01 00:00")       # UTC ingênuo
T1_GRADE = pd.Timestamp("2025-12-31 23:00")
T0_VAZAO = pd.Timestamp("2017-01-01 00:00")
T1_VAZAO = pd.Timestamp("2023-12-31 23:00")
DEFEITO_UTC = (pd.Timestamp("2017-03-13 01:00"), pd.Timestamp("2017-04-05 15:00"))   # inclusive (critério 1.3)
ANOS_VAZAO = list(range(2017, 2024))
FATOR, J, MARGEM = 1.5, 3, 1                      # critério 2.1
LOCAL_UTC_H = 3                                   # carimbo da ANA em UTC-3 fixo


class Tee:
    """Repete a saída do terminal num arquivo de log (logs_d0X.txt)."""

    def __init__(self, caminho: Path) -> None:
        self.f = open(caminho, "a", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s: str) -> int:
        self.out.write(s)
        self.f.write(s)
        self.f.flush()
        return len(s)

    def flush(self) -> None:
        self.out.flush()
        self.f.flush()


def agora_local() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def inicia_log(nome: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout = Tee(LOGS / f"logs_{nome}.txt")
    print(f"\n===== {nome} iniciado em {agora_local()} =====")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_criterios() -> str:
    return sha256(CRITERIOS)


def grava_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def grade_utc() -> pd.DatetimeIndex:
    """Grade horária UTC (ingênua) da forçante: 2016-01-01 00:00 a 2025-12-31 23:00, rótulo no início da hora."""
    return pd.date_range(T0_GRADE, T1_GRADE, freq="h")


def para_epoch(idx: pd.DatetimeIndex) -> np.ndarray:
    """Segundos desde 1970 (UTC) de um índice ingênuo em UTC, qualquer que seja a resolução interna do pandas."""
    return pd.DatetimeIndex(idx).as_unit("s").asi8.astype(np.int64)


def grade_epoch() -> np.ndarray:
    return para_epoch(grade_utc())


def leituras_15min(codigo: str = CODIGO) -> pd.DataFrame:
    """Leituras de 15 min do bruto do portão, com o carimbo local (UTC-3 fixo) e o UTC; repetido fica o primeiro."""
    lon = pd.read_parquet(TELEM_LONGO)
    lon = lon[lon.codigoestacao.astype(str).str.zfill(8) == codigo].copy()
    t_loc = pd.to_datetime(lon.Data_Hora_Medicao.str.replace(r"\.\d+$", "", regex=True), format="%Y-%m-%d %H:%M:%S")
    d = pd.DataFrame({"t_loc": t_loc.values,
                      "q": pd.to_numeric(lon.Vazao_Adotada, errors="coerce").values,
                      "h": pd.to_numeric(lon.Cota_Adotada, errors="coerce").values})
    n0 = len(d)
    d = d.drop_duplicates("t_loc", keep="first").sort_values("t_loc").reset_index(drop=True)
    d.attrs["repetidos_removidos"] = n0 - len(d)
    d["t_utc"] = d.t_loc + pd.Timedelta(hours=LOCAL_UTC_H)
    return d


def vazao_horaria_bruta(d: pd.DataFrame, convencao: str = "utc") -> pd.Series:
    """Média das leituras com vazão finita em cada hora (critério 1.1), sem corte de período nem de defeito.

    convencao='utc': rótulo = início da hora UTC (padrão). 'p1_literal': rótulo = início da hora local gravado como se
    fosse UTC (a prática do P1, fato 4 dos critérios)."""
    q = d.q.where(np.isfinite(d.q))
    t = d.t_utc if convencao == "utc" else d.t_loc
    if convencao not in ("utc", "p1_literal"):
        raise ValueError(convencao)
    g = pd.DataFrame({"hora": t.dt.floor("h"), "q": q})
    h = g.groupby("hora").agg(vazao=("q", "mean"), n_leit=("q", "count"))
    h.loc[h.n_leit == 0, "vazao"] = np.nan
    return h


def vazao_alvo(convencao: str = "utc") -> tuple[pd.DataFrame, dict]:
    """Vazão-alvo na grade inteira (critérios 1.1 a 1.3): NaN fora de 2017 a 2023 e no defeito de 2017."""
    d = leituras_15min()
    h = vazao_horaria_bruta(d, convencao)
    grade = grade_utc()
    s = h.reindex(grade)
    out = pd.DataFrame({"vazao_m3s": s.vazao.astype(float), "n_leituras": s.n_leit.fillna(0).astype(int)},
                       index=grade)
    fora = (grade < T0_VAZAO) | (grade > T1_VAZAO)
    a, b = DEFEITO_UTC
    if convencao == "p1_literal":
        a, b = a - pd.Timedelta(hours=LOCAL_UTC_H), b - pd.Timedelta(hours=LOCAL_UTC_H)
    defeito = (grade >= a) & (grade <= b)
    out["defeito_2017"] = defeito.astype(np.uint8)
    info = {"repetidos_removidos": int(d.attrs["repetidos_removidos"]),
            "horas_defeito": int(defeito.sum()),
            "horas_validas_no_defeito_antes_do_corte": int(out.vazao_m3s[defeito].notna().sum())}
    out.loc[fora | defeito, "vazao_m3s"] = np.nan
    return out, info


def carrega_detector():
    """Importa a cópia sem edição do detector (origem/37_pulsos_comum.py)."""
    p = COD / "origem" / "37_pulsos_comum.py"
    spec = importlib.util.spec_from_file_location("pulsos_comum_copia", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.FATOR == FATOR, "fator do detector difere do critério 2.1"
    return mod


def mascara_pulsos(q: pd.Series) -> tuple[np.ndarray, pd.DataFrame]:
    """Detector do estudo de pulsos (critério 2.1) numa série regular; devolve a máscara e a tabela de eventos."""
    det = carrega_detector()
    nc = det.nucleos(q, J)
    ev = det.eventos(nc, J, MARGEM)
    m = np.zeros(len(q), bool)
    for a, b in zip(ev.m0, ev.m1):
        m[int(a):int(b) + 1] = True
    ev = ev.copy()
    if len(ev):
        idx = q.index
        ev["inicio_pico"] = idx[ev.i0.astype(int)]
        ev["fim_pico"] = idx[ev.i1.astype(int)]
        ev["inicio_mascara"] = idx[ev.m0.astype(int)]
        ev["fim_mascara"] = idx[ev.m1.astype(int)]
        ev["horas_mascara"] = (ev.m1 - ev.m0 + 1).astype(int)
        ev["tipo"] = np.where((ev.n_pos > 0) & (ev.n_neg > 0), "pulso e vale",
                              np.where(ev.n_pos > 0, "pulso", "vale"))
    return m, ev


def resumo_mascara(q: pd.Series, m: np.ndarray, ev: pd.DataFrame, anos: list[int]) -> dict:
    validas = q.notna().to_numpy()
    ano = q.index.year
    r = {"eventos": int(len(ev)), "horas_marcadas": int(m.sum()),
         "horas_validas": int(validas.sum()),
         "frac_horas_marcadas_sobre_validas": float(m.sum() / max(validas.sum(), 1)),
         "horas_marcadas_sem_vazao": int((m & ~validas).sum()), "por_ano": {}}
    ini = pd.DatetimeIndex(ev.inicio_pico) if len(ev) else pd.DatetimeIndex([])
    for a in anos:
        sel = ano == a
        r["por_ano"][str(a)] = {"horas_validas": int(validas[sel].sum()), "horas_marcadas": int(m[sel].sum()),
                                "eventos_com_inicio_no_ano": int((ini.year == a).sum())}
    if len(ev):
        r["eventos_por_mes_do_inicio"] = {str(k): int(v) for k, v in
                                           pd.Series(ini.month).value_counts().sort_index().items()}
        r["tipos"] = {k: int(v) for k, v in ev.tipo.value_counts().items()}
    return r
