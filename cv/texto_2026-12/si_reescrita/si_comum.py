"""Leitura comum do numeros_artigo.json e do painel_por_ano.csv para as tabelas, os números e as figuras do SI.

Somente leitura das fontes. Nenhum número é digitado aqui: tudo sai do JSON e da CSV.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd

GRADE = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao\grade_cv_p1")
JSON_PATH = GRADE / "resultados" / "numeros_artigo.json"
PAINEL_PATH = GRADE / "resultados" / "painel_por_ano.csv"
RUNS = GRADE / "runs"
SHA_ESPERADO = "8338db0d4c2d4845f3ae52f01c9b2517680010d860b0d2917e7a273257738bb8"
PASTA_SI = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao\texto_2026-12\si_reescrita")
FIGURAS_FINAIS = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao\figuras_resultados\figuras_finais")

BACIAS = ("preto", "jg")
NOME_BACIA = {"preto": "Preto", "jg": "Jacar\\'e-Gua\\c{c}u"}
NOME_BACIA_TXT = {"preto": "Preto", "jg": "Jacaré-Guaçu"}
ANOS = {"preto": (2021, 2022, 2023, 2024, 2025), "jg": (2017, 2018, 2019, 2020, 2021, 2022, 2023)}

# Ordem da Tab. 1 do artigo e o número do degrau (ou rótulo) de cada configuração.
CONFIGS = (
    ("LSTM_Lumped_CalOnly", "1"), ("LSTM_Lumped_RainOnly", "2"), ("LSTM_Lumped", "3"), ("LSTM", "4"),
    ("LSTM_DUH", "5"), ("LSTM_DUH_Fixed", "6"), ("LSTM_DUH_SCS", "7"), ("LSTM_DUH_SCS_PeOnly", "8"),
    ("LSTM_DUH_Topmodel", "9"), ("LSTM_DUH_Topmodel_PeOnly", "10"), ("LSTM_DUH_Topmodel_Baseflow", "11"),
    ("Phys_DUH_SCS", "12"), ("Phys_DUH_Topmodel", "13"),
    ("LSTM_PET", "C1"), ("LSTM_PETdist", "C2"), ("LSTM_DUH_Topmodel_PeDist", "C3"),
    ("LSTM_L720", "720 h"), ("LSTM_PETdist_L720", "720 h"),
)
ORDEM = tuple(c for c, _ in CONFIGS)
DEGRAU = dict(CONFIGS)
SEM_VAZAO_UMA_SEMENTE = {"preto": {"Phys_DUH_Topmodel"}, "jg": {"LSTM_DUH_Topmodel_PeDist"}}  # uma semente por desenho


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def carregar() -> tuple[dict, pd.DataFrame, str]:
    h = sha256(JSON_PATH)
    if h != SHA_ESPERADO:
        raise SystemExit(f"SHA-256 do JSON diferente do esperado: {h}")
    d = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(PAINEL_PATH)
    return d, df, h


def media_painel(df: pd.DataFrame) -> pd.DataFrame:
    """Linhas semente == 'media' (média das sementes em cada ano)."""
    return df[df["semente"].astype(str) == "media"].copy()


def escapa(nome: str) -> str:
    return nome.replace("_", "\\_")


def num_tex(v: float, nd: int) -> str:
    """Número com ponto decimal e sinal de menos em modo matemático, como no SI."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "--"
    r = round(float(v), nd)
    if r == 0:
        r = 0.0
    s = f"{abs(r):.{nd}f}"
    return f"\\(-{s}\\)" if r < 0 else s


def num_md(v: float, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/d"
    return f"{v:.{nd}f}"
