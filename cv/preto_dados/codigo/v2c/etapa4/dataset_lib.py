"""Utilidades da etapa 4 do Preto (dataset do 58585000): caminhos, grade, log, hash, vazão horária e detector.

Critérios em `../dataset/CRITERIOS_ETAPA4.md`. Cópia da jg_dados/codigo/dataset_lib.py (etapa 4 da JG) em que só mudam
esta docstring, o bloco de constantes (caminhos, código da bacia e períodos) e as duas funções que leem o bruto da JG:
`leituras_15min` lê aqui o CSV de 15 min do P1 como o `01_vazao_eda.py` (células 2 e 3), em vez do parquet do portão
da JG, e `vazao_alvo` não tem o corte do defeito de 2017 da JG (não há defeito registrado no 58585000) nem o caminho
`p1_literal` (ADENDO, item 1). O resto do módulo, inclusive a `vazao_horaria_bruta` (carimbo da ANA lido como UTC-3
fixo, média das leituras válidas da hora UTC, rótulo no início da hora) e o detector de pulsos (a cópia sem edição
`origem/37_pulsos_comum.py`, carregada por caminho), é igual ao da JG, conferido por AST no c04_copiar_origem_etapa4.py.

Cópia para a V2c_P (codigo/v2c/etapa4/, critério 1.3 de ../../../chuva_v2c/CRITERIOS_V2C_P.md): só mudam a pasta do
código de origem (COD, que continua a codigo/ da etapa 4, com origem/ e vendor/), a dos logs (LOGS, codigo/v2c/) e
a função configura(), que torna o h5 da chuva e a pasta de saída (h5 base, folds e relatórios) parâmetros. A
vazão-alvo, a máscara de pulsos, os relatórios d01 e d02 e os critérios seguem lidos de DATASET (etapa 4).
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

COD = Path(__file__).resolve().parents[2]        # V2c_P: a pasta codigo/ da etapa 4 (origem/, vendor/; só leitura)
LOGS = Path(__file__).resolve().parents[1]       # V2c_P: os logs vão para codigo/v2c/
PRETO = COD.parent                                # .../nova_versao/preto_dados
NV = PRETO.parent                                 # .../nova_versao
DATASET = PRETO / "dataset"
FOLDS = DATASET / "folds"
PULSOS_PRETO = DATASET / "pulsos"                 # máscara desta etapa (vazão em UTC)
PULSOS_ANTIGA = PRETO / "pulsos"                  # máscara da série do P1 (d05 da JG), só leitura
ESTATICOS_H5 = PRETO / "estaticos" / "estaticos_58585000.h5"
FORCANTES_H5 = PRETO / "forcantes" / "forcantes_58585000.h5"
CHUVA_H5 = PRETO / "chuva" / "chuva_v2_58585000.h5"
PRETO_H5 = PRETO / "dataset_58585000_telemqc.h5"  # h5 do P1 com a V2, só leitura
PRETO_TWI_NPZ = PRETO / "twi_attrs_58585000_corrigido_percentual.npz"
PRETO_FOLD_CONTROLE = Path(r"D:\Tese\experimentos\cv_anual\data_qc\fold_2022.h5")
CSV_VAZAO = Path(r"D:\TTD_SCS_LSTM\data\raw\vazao\58585000-MANUEL DUARTE.csv")
JG_DATASET = NV / "jg_dados" / "dataset"          # só leitura (chaves e tipos da JG)
CRITERIOS = DATASET / "CRITERIOS_ETAPA4.md"
SAIDA = DATASET                                   # V2c_P: pasta de saída (h5 base, folds, relatórios); ver configura()


def configura(chuva_h5: Path, saida: Path) -> None:
    """V2c_P (critério 1.3 do CRITERIOS_V2C_P.md): o h5 da chuva e a pasta de saída viram parâmetros; a vazão-alvo,
    a máscara de pulsos, os relatórios d01 e d02 e os critérios continuam lidos de DATASET (a pasta da etapa 4)."""
    global CHUVA_H5, SAIDA, FOLDS
    CHUVA_H5 = Path(chuva_h5)
    SAIDA = Path(saida)
    FOLDS = SAIDA / "folds"


CODIGO = "58585000"
T0_GRADE = pd.Timestamp("2020-01-01 00:00")       # UTC ingênuo
T1_GRADE = pd.Timestamp("2025-12-31 23:00")
T0_VAZAO = pd.Timestamp("2021-01-01 00:00")
T1_VAZAO = pd.Timestamp("2025-12-31 23:00")
ANOS_VAZAO = list(range(2021, 2026))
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
    """Leituras de 15 min do CSV do P1, lido como no 01_vazao_eda.py (células 2 e 3), com o carimbo local (UTC-3 fixo)
    e o UTC; vazão e nível por pd.to_numeric(errors='coerce'), sem filtro de sinal; repetido fica o primeiro."""
    if codigo != CODIGO:
        raise ValueError(codigo)
    df = pd.read_csv(CSV_VAZAO, sep=";", encoding="latin-1", decimal=",", low_memory=False)
    df.columns = ["data", "hora", "chuva_mm", "nivel_cm", "vazao_m3s", "extra"]
    t_loc = pd.to_datetime(df["data"] + " " + df["hora"], format="%d/%m/%Y %H:%M:%S")
    d = pd.DataFrame({"t_loc": t_loc.to_numpy(),
                      "q": pd.to_numeric(df["vazao_m3s"].astype(str).str.strip(), errors="coerce").to_numpy(np.float64),
                      "h": pd.to_numeric(df["nivel_cm"].astype(str).str.strip(), errors="coerce").to_numpy(np.float64)})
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
    """Vazão-alvo na grade inteira (critérios 1.1 a 1.3): NaN fora de 2021 a 2025; sem corte de defeito (não há defeito
    de sensor registrado no 58585000). Só a convenção utc (ADENDO, item 1: sem p1_literal)."""
    if convencao != "utc":
        raise ValueError(convencao)
    d = leituras_15min()
    h = vazao_horaria_bruta(d, convencao)
    grade = grade_utc()
    s = h.reindex(grade)
    out = pd.DataFrame({"vazao_m3s": s.vazao.astype(float), "n_leituras": s.n_leit.fillna(0).astype(int)},
                       index=grade)
    fora = (grade < T0_VAZAO) | (grade > T1_VAZAO)
    info = {"repetidos_removidos": int(d.attrs["repetidos_removidos"]), "leituras": int(len(d)),
            "leituras_com_vazao": int(np.isfinite(d.q).sum()),
            "horas_com_vazao_na_grade_fora_do_periodo_antes_do_corte": int(out.vazao_m3s[fora].notna().sum())}
    out.loc[fora, "vazao_m3s"] = np.nan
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
