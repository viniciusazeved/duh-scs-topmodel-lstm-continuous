#!/usr/bin/env python
"""Consolidação da CV anual da nova versão do P1: a fonte única dos números do artigo (texto, tabelas e figuras).

Escrito em 02/12/2026 pelo Claude Code (Opus 5.5), pelo plano de análise ANALISE_PLANO.md (P0; o SHA-256 é conferido
na entrada e gravado na saída), pela leitura dos pontos implícitos do P0 em ANALISE_PLANO_ESCLARECIMENTOS.md (SHA-256
gravado na saída) e pelas seções 2.8, 3.1 e 3.2 de ../plano_rapido_2026-12-02/final.md. Definições, fontes e modo de
usar: LEIA-ME_CONSOLIDA.md.

Uso (de dentro de grade_cv_p1, com o python do ambiente da estatística, sempre com -B):
  ..\\ambiente\\.venv\\Scripts\\python.exe -B consolida_cv.py
  ..\\ambiente\\.venv\\Scripts\\python.exe -B consolida_cv.py --runs runs_teste/t1 --listas listas/teste_t1.json
      --saida resultados/teste_t1 --provisorio

O que faz, em ordem:
  1. lê a grade esperada nas listas do executor (padrão listas/preto.json e listas/jg.json) e varre --runs atrás das
     rodadas (pasta {bacia}/fold_{ano}/{config}[_L720]/seed{s}) e das sementes de reposição 45 e 46;
  2. só conta rodada com .done, results.json e predictions.npz, previsão finita, NSE finito e no máximo 1% de lotes
     pulados por época (P0, seção 10); confere cada predictions.npz contra o h5 do fold (horas, alvo, máscara, índice,
     SHA-256 do arquivo) e o NSE recalculado contra o do results.json (T3, até 1e-6);
  3. calcula as métricas de cada rodada nas horas pontuadas (máscara de pulsos do h5, alinhada pelo target_ts), a
     média das sementes por configuração e ano, e o conjunto de sementes (média das previsões, só descritivo);
  4. pareia os contrastes por (bacia, ano, semente), recusa par com gpu_name ou horas diferentes, aplica a troca de
     semente declarada (45, depois 46) quando um braço falhou de vez, e tira o efeito do ano (média das sementes);
  5. estatística só com as funções do p1nv (permutação exata de sinal, IC90 por inversão, equivalência pela inversão,
     TOST, Holm na síntese da família), com as margens constantes do P0;
  6. grava numeros_artigo.json (tudo), numeros_artigo.sha256, as tabelas (CSV e LaTeX) e rodadas.csv.

Sem --provisorio, a grade tem de estar completa: cada rodada das listas válida (ou trocada pela semente de reposição),
nenhum par recusado e nenhuma conferência falha; senão sai com código 3 e não grava nada. Com --provisorio, grava tudo
marcado como provisório, com a lista do que falta. A física pura (Phys_*) nunca bloqueia: a falha dela só é relatada.
Mesma entrada, mesma saída, byte a byte (sem carimbo de hora; ordem fixa).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import sys
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import scipy

AQUI = Path(__file__).resolve().parent
NV = AQUI.parent
P1NV_SRC = NV / "modelo" / "src"
if str(P1NV_SRC) not in sys.path:
    sys.path.insert(0, str(P1NV_SRC))
import p1nv  # noqa: E402  (o __init__ confere o SHA-256 das cópias internas e falha se não conferir)
from p1nv.estatistica import intervalos, multiplicidade, permutacao  # noqa: E402
from p1nv.estatistica import tost as tost_p1nv  # noqa: E402

# ------------------------------------------------------------------------------------------------ constantes do P0

PLANO = AQUI / "ANALISE_PLANO.md"
PLANO_SHA = AQUI / "ANALISE_PLANO.sha256"
ESCLARECIMENTOS = AQUI / "ANALISE_PLANO_ESCLARECIMENTOS.md"   # leitura dos pontos implícitos do P0 (02/12, 20:35)
FOLDS_DIR = {
    "preto": NV / "preto_dados" / "dataset_v2c" / "folds",
    "jg": NV / "jg_dados" / "dataset_v2c3" / "folds",
}
ANOS = {"preto": (2021, 2022, 2023, 2024, 2025), "jg": (2017, 2018, 2019, 2020, 2021, 2022, 2023)}
BACIAS = ("preto", "jg")
NOME_BACIA = {"preto": "Preto (58585000)", "jg": "Jacaré-Guaçu (62776800)"}
NOME_BACIA_EN = {"preto": "Preto", "jg": "Jacar\\'e-Gua\\c{c}u"}
SEMENTES_BASE = (42, 43, 44)          # P0, seção 1
SEMENTES_REPOSICAO = (45, 46)         # P0, seção 10 (a 45, depois a 46)
LIMITE_PULADOS = 0.01                 # P0, seção 10: falha com mais de 1% de lotes pulados numa época
MARGENS = {"nse": 0.047, "lognse": 0.035, "abs_pbias_jul_out": 8.0}   # P0, seção 7 (constantes, não lidas de registro)
MARGENS_SENSIBILIDADE_NSE = (0.03, 0.035, 0.04, 0.047, 0.05, 0.055, 0.06)   # P0 7: de 0,03 a 0,06 (grade da S5 do p1nv)
ALFA = 0.05
NIVEL_IC = 0.90
TOL_T3 = 1e-6                         # final.md 3.6, T3: NSE recalculado igual ao do results.json até 1e-6
JANELA_H = 240
LIMIAR_STC_JG = 2.8                   # P0, seção 9
MIN_HORAS_DIA = 18                    # média diária: regra do código antigo (i0b_metricas.py, MIN_H_DIA = 18)
MESES_JUL_OUT = (7, 8, 9, 10)
FUSO_LOCAL_S = 3 * 3600               # só na variante do I0b (dia local UTC-3)

CONFIGS = (
    "LSTM_Lumped_CalOnly", "LSTM_Lumped_RainOnly", "LSTM_Lumped", "LSTM", "LSTM_PET", "LSTM_PETdist",
    "LSTM_DUH", "LSTM_DUH_Fixed", "LSTM_DUH_SCS", "LSTM_DUH_SCS_PeOnly", "LSTM_DUH_Topmodel",
    "LSTM_DUH_Topmodel_PeOnly", "LSTM_DUH_Topmodel_PeDist", "LSTM_DUH_Topmodel_Baseflow",
    "Phys_DUH_SCS", "Phys_DUH_Topmodel",
)
PASTAS = CONFIGS + ("LSTM_L720", "LSTM_PETdist_L720")
FISICA_PURA = frozenset({"Phys_DUH_SCS", "Phys_DUH_Topmodel"})
REFERENCIA_TAB3 = "LSTM"

# Contrastes (A menos B). Família principal: Holm só na síntese (P0, seção 4).
FAMILIA = (
    ("C1", "LSTM_DUH_Topmodel_PeOnly", "LSTM"),
    ("C2", "LSTM_DUH_Topmodel", "LSTM"),
    ("C3", "LSTM_DUH_SCS", "LSTM"),
    ("C4", "LSTM_DUH_SCS_PeOnly", "LSTM_DUH_SCS"),
    ("C5", "LSTM_DUH_Topmodel_PeOnly", "LSTM_PETdist"),
)
# Descritivos com p sem ajuste (P0, seção 4, e esclarecimento 4 de ANALISE_PLANO_ESCLARECIMENTOS.md): o PeOnly contra
# o SCS PeOnly e os demais contrastes da seção 4.4 do texto submetido, com as duas verificações auxiliares (D3 e D4).
DESCRITIVOS_COM_P = (
    ("D1", "LSTM_DUH_Topmodel_PeOnly", "LSTM_DUH_SCS_PeOnly"),
    ("D2", "LSTM_DUH_Topmodel_PeOnly", "LSTM_DUH_Topmodel"),
    ("D3", "LSTM_DUH_Topmodel_Baseflow", "LSTM_DUH_Topmodel"),
    ("D4", "LSTM_PET", "LSTM"),
)
# Contraste restrito a uma bacia mesmo se houver rodadas na outra (P0, seção 9: Baseflow só no Preto). Os demais seguem
# as listas: um corte da seção 11 tira a configuração da lista e o contraste fica só com a bacia que sobrou.
BACIAS_DO_CONTRASTE = {"D3": ("preto",)}
# PeDist (P0, seção 5): estimação, sem Holm; "perto" = IC90 dentro de +-0,047 no NSE.
PEDIST = (
    ("PD1", "LSTM_DUH_Topmodel_PeOnly", "LSTM_DUH_Topmodel_PeDist"),
    ("PD2", "LSTM_DUH_Topmodel_PeDist", "LSTM_DUH_Topmodel"),
)
# Descritivos sem teste (P0, seção 9): degraus da cadeia, roteamento, evapotranspiração e janela de 720 h. LSTM_PET
# menos LSTM e Baseflow menos Topmodel saíram daqui (eram E1 e B1): viraram D4 e D3, com p, acima.
DESCRITIVOS = (
    ("G1", "LSTM_Lumped", "LSTM_Lumped_CalOnly"),
    ("G2", "LSTM_Lumped", "LSTM_Lumped_RainOnly"),
    ("G3", "LSTM", "LSTM_Lumped"),
    ("R1", "LSTM_DUH", "LSTM"),
    ("R2", "LSTM_DUH_Fixed", "LSTM_DUH"),
    ("E2", "LSTM_PETdist", "LSTM"),
    ("J1", "LSTM_L720", "LSTM"),
    ("J2", "LSTM_PETdist_L720", "LSTM_PETdist"),
)

# Descritivos extras (P0, seção 9): uma linha por modelo, sem mexer no resto do código. "raiz" é relativa à pasta de
# --base-extras ("{runs}" = a pasta de --runs); "molde" é o predictions.npz a partir da raiz; "pronto" é o arquivo, na
# pasta do npz, que marca a saída completa (None: basta o npz); "sementes" False = modelo sem semente (o mesmo valor
# entra no par com cada semente do outro braço); "tab3" diz se a linha entra na Tab. 3.
EXTRAS = (
    {"nome": "GR4H", "raiz": "gr4h/saida", "molde": "{bacia}/fold_{ano}/predictions.npz", "pronto": None,
     "sementes": False, "tab3": True},
    {"nome": "ABC_lstm", "raiz": "{runs}", "molde": "{bacia}/fold_{ano}/ABC_lstm/seed{semente}/predictions.npz",
     "pronto": ".done", "sementes": True, "tab3": True},
    {"nome": "ABC_gru", "raiz": "{runs}", "molde": "{bacia}/fold_{ano}/ABC_gru/seed{semente}/predictions.npz",
     "pronto": ".done", "sementes": True, "tab3": True},
    {"nome": "ABC_transformer", "raiz": "{runs}",
     "molde": "{bacia}/fold_{ano}/ABC_transformer/seed{semente}/predictions.npz", "pronto": ".done", "sementes": True,
     "tab3": True},
    {"nome": "ABC_dlinear", "raiz": "{runs}", "molde": "{bacia}/fold_{ano}/ABC_dlinear/seed{semente}/predictions.npz",
     "pronto": ".done", "sementes": True, "tab3": True},
    {"nome": "ABC_mlp", "raiz": "{runs}", "molde": "{bacia}/fold_{ano}/ABC_mlp/seed{semente}/predictions.npz",
     "pronto": ".done", "sementes": True, "tab3": True},
    {"nome": "I0_padrao", "raiz": "i0/saida", "molde": "{bacia}/fold_{ano}/seed{semente}/predictions_padrao.npz",
     "pronto": "i0.json", "sementes": True, "tab3": False},
    {"nome": "I0_nivel", "raiz": "i0/saida", "molde": "{bacia}/fold_{ano}/seed{semente}/predictions_nivel.npz",
     "pronto": "i0.json", "sementes": True, "tab3": False},
    {"nome": "I0_transportado", "raiz": "i0/saida",
     "molde": "{bacia}/fold_{ano}/seed{semente}/predictions_transportado.npz", "pronto": "i0.json", "sementes": True,
     "tab3": False},
)
# Contrastes dos extras (só efeito, sem teste). I0 (P0, seção 9): memória = transportado - reposto no nível;
# volume = reposto no nível - padrão (o PBIAS total sai junto, entre as métricas).
CONTRASTES_EXTRAS = (
    ("I0_memoria", "I0_transportado", "I0_nivel"),
    ("I0_volume", "I0_nivel", "I0_padrao"),
)

METRICAS = (
    "nse", "kge", "r", "alpha", "beta", "lognse", "pbias", "abs_pbias", "fhv", "abs_fhv", "flv", "abs_flv",
    "flv_y", "abs_flv_y", "pbias_jul_out", "abs_pbias_jul_out", "pbias_jul_out_i0b", "abs_pbias_jul_out_i0b",
)
MAIOR_MELHOR = frozenset({"nse", "kge", "r", "lognse"})
MENOR_MELHOR = frozenset({"abs_pbias", "abs_fhv", "abs_flv", "abs_flv_y", "abs_pbias_jul_out", "abs_pbias_jul_out_i0b"})
METRICAS_INFERENCIA = ("nse", "lognse", "abs_pbias_jul_out")
TAB3_METRICAS = ("nse", "lognse", "kge", "pbias", "fhv", "flv", "abs_pbias_jul_out")

DEFINICOES = {
    "horas_pontuadas": "horas do ano de teste com vazão observada finita e fora da máscara de pulsos do h5 do fold "
                       "(test/pulse_mask), alinhada pelo target_ts; vale para todos os modelos (P0 1 e 3; final.md 3.2)",
    "nse": "1 - sum((o - s)^2) / (sum((o - mean(o))^2) + 1e-10); compute_metrics do treinar_cv.py (o do submetido); "
           "Métodos 3.6",
    "kge": "1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2); r = corrcoef(s, o); alpha = std(s)/(std(o) + 1e-10) "
           "com ddof 0; beta = mean(s)/(mean(o) + 1e-10); compute_metrics do treinar_cv.py; Métodos 3.6",
    "lognse": "NSE de ln(Q + eps), eps = 0,01 mean(o) nas horas avaliadas; table3.log_nse do repositório do P1; "
              "Métodos 3.6",
    "pbias": "100 (sum(s) - sum(o)) / (sum(o) + 1e-9); table3.percent_bias",
    "fhv": "100 (S_s - S_o) / (S_o + 1e-9), S = soma dos k = max(1, floor(0,02 N)) maiores valores de cada série "
           "ordenada à parte; table3.fhv_flv",
    "flv": "Eq. S1 (SI S11): A_x = sum(ln(x_i + 0,001)) nos k = floor(0,30 N) menores valores de cada série ordenada "
           "à parte; FLV = 100 (A_s - A_o) / (|A_o| + 1e-9); table3.fhv_flv e flv_signatures.flv_modified",
    "flv_y": "Eq. S2 (SI S11; Yilmaz et al., 2008, Eq. A4): B_x = sum(ln x_i - ln min x) na mesma cauda, sem "
             "regularização; FLV_Y = -100 (B_s - B_o) / B_o; flv_signatures.flv_yilmaz; indefinido (null) se a cauda "
             "tiver valor não positivo ou B_o = 0",
    "abs_*": "módulo da métrica com sinal (menor é melhor)",
    "pbias_jul_out": "PBIAS nas médias diárias: dia UTC (o ano de teste é o ano civil UTC); médias das horas "
                     "pontuadas; dia válido com 18 h pontuadas ou mais (regra do código antigo, i0b_metricas.py "
                     "MIN_H_DIA = 18; o pedido citava 20 h só na falta de regra); meses 7 a 10 pela data UTC; "
                     "100 sum(s_d - o_d) / (sum(o_d) + 1e-10) (pbias do i0b_metricas.py); a margem de 8 pontos vale "
                     "para o módulo (P0 3 e 7)",
    "pbias_jul_out_i0b": "sensibilidade descritiva: a regra inteira do I0b e do registro (p1nv.metricas.diarias): dia "
                         "local UTC-3, 18 h ou mais, horas da máscara incluídas, meses locais 7 a 10",
    "conjunto": "média das previsões das sementes da configuração no ano, métricas nas horas pontuadas; só descritivo "
                "(P0 3)",
    "efeito_do_ano": "média, nas sementes pareadas (mesma bacia, ano e semente), da diferença A - B da métrica; o par "
                     "ano x semente nunca é unidade (P0 2)",
    "anos_favoraveis": "anos com efeito > 0 (nse, kge, r, lognse) ou < 0 (métricas abs_*); outras métricas sem "
                       "direção",
    "teste": "permutação exata de sinal, bilateral (p1nv.estatistica.permutacao.p_permutacao e p_permutacao_sintese); "
             "síntese 'principal' = (média JG + média Preto)/2 com o ano civil como unidade (2021 a 2023 trocam "
             "juntos); 'doze' = média dos bacia-anos (secundária)",
    "ic90": "inversão da permutação (p1nv.estatistica.intervalos.ic_por_inversao, nível 0,90), por bacia e na síntese",
    "equivalencia": "por bacia, TOST por t (p1nv tost.tost, alfa 0,05) e a leitura pela inversão; na síntese, "
                    "intervalos.equivalencia_pela_inversao (nível 0,90); margens constantes 0,047 (NSE), 0,035 "
                    "(logNSE) e 8 pontos (|PBIAS| jul a out); sensibilidade da margem do NSE de 0,03 a 0,06 "
                    "(tost.tost_por_margem e a inversão)",
    "holm": "multiplicidade.holm sobre o p da síntese principal do NSE dos contrastes da família presentes",
    "leitura": "diferença: p de Holm < 0,05 na síntese e média do efeito com o mesmo sinal nas duas bacias; "
               "equivalência: equivalência pela inversão na síntese e as médias das duas bacias dentro da margem; "
               "as duas juntas saem como 'diferença e equivalência'; qualquer outro caso, inconclusivo (P0 8)",
    "pedist_perto": "equivalência pela inversão (IC90) da bacia dentro de +-0,047 no NSE (P0 5)",
    "iuh": "réplica em numpy da DUHLayer.compute_iuh do vendor (gaussiana nos bins de 1 h, n_bins = max(120, "
           "ceil(5 tc_max + 60) + 1), normalizada por soma + 1e-9), com o tc_base_h do fold, o tc_scale (s_tc) e o "
           "sigma aprendidos; fração dentro de 240 h = soma dos 240 primeiros bins (a do T2b)",
}


# ------------------------------------------------------------------------------------------------ utilidades


def _sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def _rel(caminho: Path) -> str:
    """Caminho relativo a grade_cv_p1 quando dá (a saída não depende da pasta de onde se roda)."""
    try:
        return Path(os.path.relpath(Path(caminho).resolve(), AQUI)).as_posix()
    except ValueError:
        return Path(caminho).resolve().as_posix()


def _resolver(texto: str) -> Path:
    p = Path(texto)
    return p if p.is_absolute() else (AQUI / p)


def _ler_json(caminho: Path) -> dict | None:
    try:
        return json.loads(caminho.read_text(encoding="utf-8"))
    except Exception:
        return None


def _float(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _media(valores) -> float:
    v = [float(x) for x in valores]
    if not v or not all(math.isfinite(x) for x in v):
        return float("nan")
    return float(np.mean(np.array(v, dtype=np.float64)))


def _para_json(o: Any) -> Any:
    """Converte para tipos do json, de forma determinística: NaN vira null e infinito vira "inf" ou "-inf"."""
    if isinstance(o, dict):
        return {str(k): _para_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_para_json(v) for v in o]
    if isinstance(o, (set, frozenset)):
        return [_para_json(v) for v in sorted(o)]
    if isinstance(o, np.ndarray):
        return [_para_json(v) for v in o.tolist()]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        x = float(o)
        if math.isnan(x):
            return None
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return x
    if isinstance(o, Path):
        return _rel(o)
    if o is None or isinstance(o, str):
        return o
    return str(o)


def _inicio_ano(ano: int) -> int:
    return int(np.datetime64(f"{ano:04d}-01-01T00:00:00", "s").astype(np.int64))


# ------------------------------------------------------------------------------------------------ métricas


def metricas_horarias(sim: np.ndarray, obs: np.ndarray) -> dict[str, float]:
    """Métricas horárias do texto submetido (Métodos 3.6; SI S11, eq. S1 e S2), em float64, nos pares finitos."""
    s = np.asarray(sim, dtype=np.float64).reshape(-1)
    o = np.asarray(obs, dtype=np.float64).reshape(-1)
    ok = np.isfinite(s) & np.isfinite(o)
    s, o = s[ok], o[ok]
    n = int(s.size)
    nan = float("nan")
    m = {k: nan for k in ("nse", "kge", "r", "alpha", "beta", "lognse", "pbias", "fhv", "flv", "flv_y")}
    m["n_horas"] = n
    if n < 2:
        return _com_modulos(m)
    with np.errstate(all="ignore"):
        # NSE, r, alfa, beta e KGE: compute_metrics do treinar_cv.py (o mesmo do submetido)
        m["nse"] = float(1.0 - np.sum((o - s) ** 2) / (np.sum((o - np.mean(o)) ** 2) + 1e-10))
        r = float(np.corrcoef(s, o)[0, 1])
        alpha = float(np.std(s) / (np.std(o) + 1e-10))
        beta = float(np.mean(s) / (np.mean(o) + 1e-10))
        m["r"], m["alpha"], m["beta"] = r, alpha, beta
        m["kge"] = float(1.0 - math.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)) if math.isfinite(r) else nan
        # logNSE: table3.log_nse (eps = 0,01 da média observada do período avaliado)
        eps = 0.01 * float(np.mean(o))
        ls, lo = np.log(s + eps), np.log(o + eps)
        den = float(np.sum((lo - lo.mean()) ** 2))
        m["lognse"] = float(1.0 - np.sum((ls - lo) ** 2) / den) if den > 0 else nan
        # PBIAS: table3.percent_bias
        m["pbias"] = float(100.0 * (s.sum() - o.sum()) / (o.sum() + 1e-9))
        # FHV e FLV (eq. S1): table3.fhv_flv
        k_alto = max(1, int(0.02 * n))
        alto_s, alto_o = np.sort(s)[::-1][:k_alto].sum(), np.sort(o)[::-1][:k_alto].sum()
        m["fhv"] = float(100.0 * (alto_s - alto_o) / (alto_o + 1e-9))
        k_baixo = int(0.3 * n)
        cauda_s, cauda_o = np.sort(s)[:k_baixo], np.sort(o)[:k_baixo]
        a_s = float(np.log(cauda_s + 1e-3).sum())
        a_o = float(np.log(cauda_o + 1e-3).sum())
        m["flv"] = float(100.0 * (a_s - a_o) / (abs(a_o) + 1e-9))
        # FLV de Yilmaz (eq. S2): flv_signatures.flv_yilmaz, sem regularização
        if k_baixo >= 1 and float(cauda_s.min()) > 0 and float(cauda_o.min()) > 0:
            b_s = float(np.sum(np.log(cauda_s) - np.log(cauda_s.min())))
            b_o = float(np.sum(np.log(cauda_o) - np.log(cauda_o.min())))
            m["flv_y"] = float(-100.0 * (b_s - b_o) / b_o) if b_o > 0 else nan
    return _com_modulos({k: (v if (isinstance(v, int) or math.isfinite(v)) else nan) for k, v in m.items()})


def _com_modulos(m: dict) -> dict:
    for k in ("pbias", "fhv", "flv", "flv_y"):
        m[f"abs_{k}"] = abs(m[k]) if math.isfinite(m[k]) else float("nan")
    return m


def pbias_medias_diarias(ts: np.ndarray, sim: np.ndarray, obs: np.ndarray, *, fuso_s: int, min_horas: int,
                         meses: tuple[int, ...]) -> tuple[float, int]:
    """PBIAS nas médias diárias dos meses dados (dia = (ts - fuso) // 86400); devolve o PBIAS e o número de dias."""
    s = np.asarray(sim, dtype=np.float64).reshape(-1)
    o = np.asarray(obs, dtype=np.float64).reshape(-1)
    t = np.asarray(ts, dtype=np.int64).reshape(-1)
    ok = np.isfinite(s) & np.isfinite(o)
    s, o, t = s[ok], o[ok], t[ok]
    if t.size == 0:
        return float("nan"), 0
    dia = (t - int(fuso_s)) // 86400
    unicos, inv, cont = np.unique(dia, return_inverse=True, return_counts=True)
    media_s = np.bincount(inv, weights=s) / cont
    media_o = np.bincount(inv, weights=o) / cont
    mes = (unicos * 86400).astype("datetime64[s]").astype("datetime64[M]").astype(np.int64) % 12 + 1
    sel = (cont >= int(min_horas)) & np.isin(mes, np.array(meses))
    n = int(sel.sum())
    if n == 0:
        return float("nan"), 0
    return float(100.0 * np.sum(media_s[sel] - media_o[sel]) / (np.sum(media_o[sel]) + 1e-10)), n


def metricas_da_rodada(ts: np.ndarray, sim: np.ndarray, obs: np.ndarray, pont: np.ndarray) -> dict[str, float]:
    """Todas as métricas de uma série (horárias e diárias) nas horas pontuadas, mais a variante diária do I0b."""
    m = metricas_horarias(sim[pont], obs[pont])
    pb, nd = pbias_medias_diarias(ts[pont], sim[pont], obs[pont], fuso_s=0, min_horas=MIN_HORAS_DIA,
                                  meses=MESES_JUL_OUT)
    m["pbias_jul_out"], m["abs_pbias_jul_out"], m["n_dias_jul_out"] = pb, abs(pb) if math.isfinite(pb) else pb, nd
    pb2, nd2 = pbias_medias_diarias(ts, sim, obs, fuso_s=FUSO_LOCAL_S, min_horas=MIN_HORAS_DIA, meses=MESES_JUL_OUT)
    m["pbias_jul_out_i0b"], m["abs_pbias_jul_out_i0b"] = pb2, abs(pb2) if math.isfinite(pb2) else pb2
    m["n_dias_jul_out_i0b"] = nd2
    return m


# ------------------------------------------------------------------------------------------------ IUH e s_tc


def n_bins_iuh(tc_base_h: np.ndarray) -> int:
    """O n_bins da DUHLayer do vendor: max(120, ceil(5 tc_max + 4 x 15) + 1), com dt = 1 h."""
    t_max = 5.0 * float(np.asarray(tc_base_h, dtype=np.float32).max()) + 4.0 * 15.0
    return max(120, int(np.ceil(t_max / 1.0)) + 1)


def fracao_iuh_na_janela(tc_base_h: np.ndarray, s_tc: float, sigma: float, janela: int = JANELA_H) -> np.ndarray:
    """Fração do IUH normalizado (réplica da DUHLayer.compute_iuh) dentro dos `janela` primeiros bins, por unidade."""
    tc = np.asarray(tc_base_h, dtype=np.float64).reshape(-1, 1)
    nb = n_bins_iuh(tc_base_h)
    t = np.arange(nb, dtype=np.float64).reshape(1, -1)
    w = np.exp(-0.5 * ((t - tc * float(s_tc)) / (float(sigma) + 1e-6)) ** 2)
    iuh = w / (w.sum(axis=1, keepdims=True) + 1e-9)
    return iuh[:, :janela].sum(axis=1)


def diagnostico_iuh(tc_base_h: np.ndarray, area_km2: np.ndarray, s_tc: float, sigma: float) -> dict[str, Any]:
    frac = fracao_iuh_na_janela(tc_base_h, s_tc, sigma)
    area = np.asarray(area_km2, dtype=np.float64).reshape(-1)
    return {
        "s_tc": float(s_tc),
        "sigma_h": float(sigma),
        "n_bins": n_bins_iuh(tc_base_h),
        "tc_efetivo_max_h": float(np.max(np.asarray(tc_base_h, dtype=np.float64)) * float(s_tc)),
        "fracao_240h_min": float(frac.min()),
        "n_unidades": int(frac.size),
        "n_unidades_abaixo_0_99": int((frac < 0.99).sum()),
        "n_unidades_abaixo_0_95": int((frac < 0.95).sum()),
        "massa_fora_240h_ponderada_area": float(np.sum(area * (1.0 - frac)) / np.sum(area)),
    }


def conferir_iuh_contra_t2b(refs: dict) -> dict[str, Any]:
    """Confere a réplica do IUH contra resultados/t2b/t2b_iuh.csv (s_tc 1, 2, 2,8 e 5; sigma 3; Tc base)."""
    arq = AQUI / "resultados" / "t2b" / "t2b_iuh.csv"
    if not arq.exists():
        return {"feita": False, "motivo": "t2b_iuh.csv ausente"}
    nomes = {"Preto": ("preto", 2021), "Jacare-Guacu": ("jg", 2017)}
    linhas: dict[tuple[str, float], list[float]] = {}
    with open(arq, encoding="utf-8", newline="") as f:
        for lin in csv.DictReader(f):
            if lin["tc_tipo"] != "base" or lin["bacia"] not in nomes:
                continue
            linhas.setdefault((lin["bacia"], float(lin["s_tc"])), []).append(float(lin["frac_240h"]))
    maior = 0.0
    casos = 0
    for (bacia_t2b, s), fr in sorted(linhas.items()):
        chave = nomes[bacia_t2b]
        ref = refs.get(chave) or carregar_referencia(*chave)
        refs[chave] = ref
        minha = fracao_iuh_na_janela(ref.tc_base_h, s, 3.0)
        if minha.size != len(fr):
            return {"feita": True, "confere": False, "motivo": f"{bacia_t2b}: {minha.size} unidades contra {len(fr)}"}
        maior = max(maior, float(np.max(np.abs(minha - np.array(fr)))))
        casos += 1
    return {"feita": True, "casos": casos, "max_dif_fracao": maior, "confere": bool(maior <= 1e-5),
            "tolerancia": 1e-5, "arquivo": _rel(arq)}


# ------------------------------------------------------------------------------------------------ referência (h5)


@dataclass
class Referencia:
    """As horas pontuáveis do ano de teste no h5 do fold: horas com vazão, alvo, máscara e o Tc das unidades."""

    bacia: str
    ano: int
    arquivo: Path
    sha256: str
    sha256_folds_json: str | None
    ts: np.ndarray
    q: np.ndarray
    mascara: np.ndarray
    idx: np.ndarray
    horas_folds_json: int | None
    pulso_folds_json: int | None
    tc_base_h: np.ndarray
    area_km2: np.ndarray

    def resumo(self) -> dict[str, Any]:
        ini, fim = _inicio_ano(self.ano), _inicio_ano(self.ano + 1)
        return {
            "arquivo": _rel(self.arquivo),
            "sha256": self.sha256,
            "sha256_folds_json": self.sha256_folds_json,
            "sha_confere": self.sha256 == self.sha256_folds_json,
            "horas_com_vazao": int(self.ts.size),
            "horas_com_vazao_folds_json": self.horas_folds_json,
            "horas_confere": self.horas_folds_json is None or int(self.ts.size) == int(self.horas_folds_json),
            "horas_mascara": int(self.mascara.sum()),
            "horas_mascara_folds_json": self.pulso_folds_json,
            "mascara_confere": self.pulso_folds_json is None or int(self.mascara.sum()) == int(self.pulso_folds_json),
            "horas_pontuadas": int((~self.mascara).sum()),
            "horas_no_ano": bool(self.ts.size > 0 and self.ts.min() >= ini and self.ts.max() < fim),
            "ordem_crescente": bool(np.all(np.diff(self.ts) > 0)),
            "n_unidades": int(self.tc_base_h.size),
        }

    def ok(self) -> bool:
        r = self.resumo()
        return all(r[k] for k in ("sha_confere", "horas_confere", "mascara_confere", "horas_no_ano", "ordem_crescente"))


def carregar_referencia(bacia: str, ano: int) -> Referencia:
    pasta = FOLDS_DIR[bacia]
    arq = pasta / f"fold_{ano}.h5"
    folds = _ler_json(pasta / "folds.json") or {}
    info = folds.get("folds", {}).get(str(ano), {})
    with h5py.File(arq, "r") as f:
        g = f["test"]
        q = np.asarray(g["streamflow"][:]).reshape(-1)
        ts = np.asarray(g["timestamps"][:]).astype(np.int64).reshape(-1)
        m = (np.asarray(g["pulse_mask"][:]).astype(bool).reshape(-1) if "pulse_mask" in g
             else np.zeros(q.shape, dtype=bool))
        tc = np.asarray(f["ottobacia/tc_base_h"][:], dtype=np.float32).reshape(-1)
        area = np.asarray(f["ottobacia/area_km2"][:], dtype=np.float32).reshape(-1)
    idx = np.flatnonzero(np.isfinite(q))
    teste = info.get("test", {})
    return Referencia(
        bacia=bacia, ano=ano, arquivo=arq, sha256=_sha256(arq),
        sha256_folds_json=info.get("arquivo", {}).get("sha256"),
        ts=ts[idx], q=q[idx], mascara=m[idx], idx=idx,
        horas_folds_json=teste.get("horas_com_vazao"), pulso_folds_json=teste.get("horas_pulso_com_vazao"),
        tc_base_h=tc, area_km2=area,
    )


# ------------------------------------------------------------------------------------------------ rodadas


@dataclass
class Rodada:
    """Uma rodada (bacia, ano, pasta, semente) ou uma saída extra, com estado, conferências e métricas."""

    bacia: str
    ano: int
    nome: str
    semente: int | None
    pasta: Path
    extra: bool = False
    estado: str = "faltando"     # ok, falhou, em_falha, faltando, invalida
    motivos: list[str] = field(default_factory=list)
    n_falhas: int = 0
    gpu: str | None = None
    res: dict | None = None
    done: dict | None = None
    sha256_npz: str | None = None
    ts: np.ndarray | None = None
    sim: np.ndarray | None = None
    obs: np.ndarray | None = None
    pont: np.ndarray | None = None
    metricas: dict | None = None
    conferencias: dict = field(default_factory=dict)
    esperada: dict | None = None
    iuh: dict | None = None

    @property
    def id(self) -> str:
        s = "" if self.semente is None else f"/seed{self.semente}"
        return f"{self.bacia}/fold_{self.ano}/{self.nome}{s}"

    @property
    def config(self) -> str:
        return self.nome.split("_L720")[0]

    def para_json(self) -> dict[str, Any]:
        res = self.res or {}
        lp = res.get("learned_params") if isinstance(res.get("learned_params"), dict) else None
        return {
            "id": self.id,
            "bacia": self.bacia,
            "ano": self.ano,
            "nome": self.nome,
            "config": self.config,
            "semente": self.semente,
            "extra": self.extra,
            "camada": (self.esperada or {}).get("camada"),
            "estado": self.estado,
            "motivos": self.motivos,
            "n_falhas": self.n_falhas,
            "gpu_name": self.gpu,
            "epochs_trained": res.get("epochs_trained"),
            "n_params": res.get("n_params"),
            "sha256_npz": self.sha256_npz,
            "n_horas": None if self.ts is None else int(self.ts.size),
            "n_pontuadas": None if self.pont is None else int(self.pont.sum()),
            "lotes_pulados_por_epoca": res.get("lotes_pulados_por_epoca"),
            "lotes_total_por_epoca": res.get("lotes_total_por_epoca"),
            "fracao_pulada_max": res.get("fracao_pulada_max"),
            "metricas": self.metricas,
            "conferencias": self.conferencias,
            "learned_params": lp,
            "iuh": self.iuh,
        }


def _contar_falhas(pasta: Path) -> int:
    return len(list(pasta.glob(".falha_*"))) if pasta.is_dir() else 0


def _ler_npz(arq: Path) -> dict[str, np.ndarray]:
    with np.load(arq) as z:
        out = {k: np.asarray(z[k]) for k in z.files}
    pred = out["pred"]
    alvo = out["target"]
    out["pred"] = (pred[:, 0] if pred.ndim == 2 else pred).reshape(-1)
    out["target"] = (alvo[:, 0] if alvo.ndim == 2 else alvo).reshape(-1)
    out["target_ts"] = out["target_ts"].astype(np.int64).reshape(-1)
    if "pulse_mask" in out:
        out["pulse_mask"] = out["pulse_mask"].astype(bool).reshape(-1)
    if "target_idx" in out:
        out["target_idx"] = out["target_idx"].astype(np.int64).reshape(-1)
    return out


def _conferir_e_medir(rod: Rodada, arq_npz: Path, ref: Referencia) -> None:
    """Confere o npz contra o h5 do fold e, se tudo bate, calcula as métricas nas horas pontuadas."""
    z = _ler_npz(arq_npz)
    rod.sha256_npz = _sha256(arq_npz)
    pred, alvo, ts = z["pred"], z["target"], z["target_ts"]
    n = int(ts.size)
    c: dict[str, Any] = {"n_linhas": n}
    ini, fim = _inicio_ano(rod.ano), _inicio_ano(rod.ano + 1)
    c["no_ano_de_teste"] = bool(n > 0 and ts.min() >= ini and ts.max() < fim)
    c["tamanhos_iguais"] = bool(pred.size == n and alvo.size == n)
    pos = np.searchsorted(ref.ts, ts)
    posc = np.minimum(pos, max(ref.ts.size - 1, 0))
    achou = (pos < ref.ts.size) & (ref.ts[posc] == ts) if ref.ts.size else np.zeros(n, dtype=bool)
    c["horas_na_referencia"] = bool(achou.all())
    c["horas_sem_repeticao"] = bool(np.unique(ts).size == n)
    c["cobre_todas_as_horas"] = bool(n == ref.ts.size and c["horas_na_referencia"] and c["horas_sem_repeticao"])
    if c["horas_na_referencia"] and c["tamanhos_iguais"]:
        c["alvo_igual_h5"] = bool(np.array_equal(alvo.astype(np.float32), ref.q[pos].astype(np.float32)))
        c["mascara_igual_h5"] = bool(np.array_equal(z["pulse_mask"], ref.mascara[pos])) if "pulse_mask" in z else None
        c["indice_igual_h5"] = bool(np.array_equal(z["target_idx"], ref.idx[pos])) if "target_idx" in z else None
    c["previsao_finita"] = bool(np.isfinite(pred).all())
    obrigatorias = ("no_ano_de_teste", "tamanhos_iguais", "horas_na_referencia", "horas_sem_repeticao",
                    "cobre_todas_as_horas", "alvo_igual_h5", "previsao_finita")
    falhas = [k for k in obrigatorias if c.get(k) is not True]
    falhas += [k for k in ("mascara_igual_h5", "indice_igual_h5") if c.get(k) is False]
    if falhas:
        rod.conferencias = c
        if "previsao_finita" in falhas:
            rod.estado = "falhou"
            rod.motivos.append("previsão não finita no predictions.npz")
            falhas.remove("previsao_finita")
        if falhas:
            rod.estado = "invalida"
            rod.motivos.append("conferência contra o h5 falhou: " + ", ".join(falhas))
        return
    pont = ~ref.mascara[pos]
    rod.ts, rod.sim, rod.obs, rod.pont = ts, pred, alvo, pont
    rod.metricas = metricas_da_rodada(ts, pred, alvo, pont)
    # T3: NSE recalculado contra o do results.json (quando há results.json)
    tm = (rod.res or {}).get("test_metrics") or {}
    if "nse" in tm:
        dif = abs(rod.metricas["nse"] - _float(tm["nse"]))
        c["nse_results_json"] = _float(tm["nse"])
        c["dif_nse_results_json"] = dif
        c["t3_nse_confere"] = bool(dif <= TOL_T3)
    if rod.res is not None:
        c["n_pontuadas_results_json"] = rod.res.get("n_test_pontuadas")
        c["pontuadas_confere"] = (rod.res.get("n_test_pontuadas") is None
                                  or int(rod.res["n_test_pontuadas"]) == int(pont.sum()))
        if c["pontuadas_confere"] is False:
            rod.estado = "invalida"
            rod.motivos.append("n_test_pontuadas do results.json diferente das horas pontuadas do h5")
    rod.conferencias = c


def carregar_rodada(runs_dir: Path, chave: tuple, esperada: dict | None, refs: dict) -> Rodada:
    bacia, ano, nome, semente = chave
    pasta = runs_dir / bacia / f"fold_{ano}" / nome / f"seed{semente}"
    rod = Rodada(bacia=bacia, ano=ano, nome=nome, semente=semente, pasta=pasta, esperada=esperada)
    rod.n_falhas = _contar_falhas(pasta)
    done = _ler_json(pasta / ".done") if (pasta / ".done").exists() else None
    done_ok = done is not None and math.isfinite(_float(done.get("nse")))
    if not done_ok:
        if rod.n_falhas >= 2 or (done is not None):
            rod.estado = "falhou"
            rod.motivos.append(f"{rod.n_falhas} falhas, sem .done válido" if done is None else ".done sem NSE finito")
        elif rod.n_falhas == 1:
            rod.estado = "em_falha"
            rod.motivos.append("1 falha, sem segunda tentativa concluída")
        else:
            rod.estado = "faltando"
        return rod
    rod.done = done
    res = _ler_json(pasta / "results.json")
    rod.res = res
    if res is None or not (pasta / "predictions.npz").exists():
        rod.estado = "falhou"
        rod.motivos.append("saída sem results.json ou predictions.npz")
        return rod
    rod.gpu = res.get("gpu_name")
    motivos = []
    if not math.isfinite(_float((res.get("test_metrics") or {}).get("nse"))):
        motivos.append("NSE não finito")
    if not res.get("previsoes_finitas", False):
        motivos.append("previsão não finita")
    pul, tot = res.get("lotes_pulados_por_epoca") or [], res.get("lotes_total_por_epoca") or []
    frac = [p / t if t else 0.0 for p, t in zip(pul, tot)]
    frac_max = max(frac + [_float(res.get("fracao_pulada_max", 0.0))])
    if frac_max > LIMITE_PULADOS:
        motivos.append(f"lotes pulados acima de 1% ({frac_max:.4f})")
    if motivos:
        rod.estado = "falhou"
        rod.motivos += motivos
        return rod
    if (bacia, ano) not in refs:
        refs[(bacia, ano)] = carregar_referencia(bacia, ano)
    ref = refs[(bacia, ano)]
    rod.estado = "ok"
    # conferências da rodada: placa e fold no .done, tipo de modelo da lista
    if done.get("gpu") is not None and rod.gpu is not None and done.get("gpu") != rod.gpu:
        rod.estado = "invalida"
        rod.motivos.append("gpu do .done diferente da do results.json")
    sha_done = done.get("fold_sha256")
    if sha_done is not None and sha_done != ref.sha256:
        rod.estado = "invalida"
        rod.motivos.append("fold_sha256 do .done diferente do SHA-256 do h5")
    mt = (esperada or {}).get("model_type")
    if mt is not None and res.get("model_type") is not None and mt != res.get("model_type"):
        rod.estado = "invalida"
        rod.motivos.append(f"model_type {res.get('model_type')} diferente do da lista ({mt})")
    _conferir_e_medir(rod, pasta / "predictions.npz", ref)
    rod.conferencias["fold_sha256_done_confere"] = None if sha_done is None else bool(sha_done == ref.sha256)
    if rod.estado != "ok":
        rod.metricas = None if rod.estado == "invalida" else rod.metricas
        return rod
    lp = res.get("learned_params")
    if isinstance(lp, dict) and "tc_scale" in lp:
        rod.iuh = diagnostico_iuh(ref.tc_base_h, ref.area_km2, _float(lp["tc_scale"]), _float(lp.get("sigma", 3.0)))
    return rod


def carregar_extra(spec: dict, base_extras: Path, runs_dir: Path, bacia: str, ano: int, semente: int | None,
                   refs: dict) -> Rodada | None:
    raiz = runs_dir if spec["raiz"] == "{runs}" else base_extras / spec["raiz"]
    arq = raiz / spec["molde"].format(bacia=bacia, ano=ano, semente=semente)
    if not arq.exists():
        return None
    rod = Rodada(bacia=bacia, ano=ano, nome=spec["nome"], semente=semente, pasta=arq.parent, extra=True)
    if spec.get("pronto") and not (arq.parent / spec["pronto"]).exists():
        rod.estado = "faltando"
        rod.motivos.append(f"sem {spec['pronto']}")
        return rod
    res = _ler_json(arq.parent / "results.json") if (arq.parent / "results.json").exists() else None
    rod.res = res
    rod.gpu = (res or {}).get("gpu_name")
    if (bacia, ano) not in refs:
        refs[(bacia, ano)] = carregar_referencia(bacia, ano)
    rod.estado = "ok"
    _conferir_e_medir(rod, arq, refs[(bacia, ano)])
    return rod


# ------------------------------------------------------------------------------------------------ grade esperada


def ler_listas(caminhos: list[Path]) -> tuple[dict[tuple, dict], list[dict]]:
    """A grade esperada (bacia, ano, pasta, semente) das listas do executor; o que não é desta grade fica de lado."""
    grade: dict[tuple, dict] = {}
    ignoradas: list[dict] = []
    for c in caminhos:
        d = _ler_json(c)
        if d is None:
            raise SystemExit(f"lista ilegível: {c}")
        for r in d.get("rodadas", []):
            if r.get("tipo", "treino") != "treino" or r.get("bacia") not in ANOS:
                ignoradas.append({"lista": c.name, "id": r.get("id"), "motivo": "tipo ou bacia fora da grade"})
                continue
            lb = int(r.get("lookback", 240))
            pasta = r["config"] if lb == 240 else f"{r['config']}_L{lb}"
            if pasta not in PASTAS or int(r["fold"]) not in ANOS[r["bacia"]]:
                ignoradas.append({"lista": c.name, "id": r.get("id"), "motivo": "configuração ou ano fora da grade"})
                continue
            chave = (r["bacia"], int(r["fold"]), pasta, int(r["seed"]))
            grade[chave] = {"id": r.get("id"), "camada": r.get("camada"), "model_type": r.get("model_type"),
                            "lista": c.name}
    return grade, ignoradas


def varrer_runs(runs_dir: Path) -> set[tuple]:
    achados: set[tuple] = set()
    for b in BACIAS:
        for a in ANOS[b]:
            for p in PASTAS:
                d = runs_dir / b / f"fold_{a}" / p
                if not d.is_dir():
                    continue
                for sd in d.glob("seed*"):
                    if sd.is_dir() and sd.name[4:].isdigit():
                        achados.add((b, a, p, int(sd.name[4:])))
    return achados


# ------------------------------------------------------------------------------------------------ pareamento


class Base:
    """Acesso às rodadas (grade e extras), às sementes esperadas e às regras de troca de semente."""

    def __init__(self, grade: dict, rodadas: dict, extras: dict, specs: dict):
        self.grade = grade
        self.rodadas = rodadas
        self.extras = extras          # (bacia, ano, nome, semente|None) -> Rodada
        self.specs = specs            # nome -> spec
        self._indice: dict[tuple, list[int]] = {}
        for (b, a, p, s) in grade:
            if s in SEMENTES_BASE:
                self._indice.setdefault((b, a, p), []).append(s)
        for k in self._indice:
            self._indice[k].sort()

    def sem_semente(self, nome: str) -> bool:
        return nome in self.specs and not self.specs[nome]["sementes"]

    def obter(self, b: str, a: int, nome: str, s: int | None) -> Rodada | None:
        if nome in self.specs:
            return self.extras.get((b, a, nome, None if self.sem_semente(nome) else s))
        return self.rodadas.get((b, a, nome, s))

    def esperadas(self, b: str, a: int, nome: str) -> list[int] | None:
        """Sementes base esperadas; None para modelo sem semente; [] se não há nada para o par."""
        if nome in self.specs:
            if self.sem_semente(nome):
                return None if self.extras.get((b, a, nome, None)) is not None else []
            return [s for s in SEMENTES_BASE if self.extras.get((b, a, nome, s)) is not None]
        return list(self._indice.get((b, a, nome), []))

    @staticmethod
    def estado(r: Rodada | None) -> str:
        return "faltando" if r is None else r.estado

    @staticmethod
    def incompativel(ra: Rodada, rb: Rodada) -> str | None:
        if ra.gpu is not None and rb.gpu is not None and ra.gpu != rb.gpu:
            return f"placa diferente ({ra.gpu} / {rb.gpu})"
        if not np.array_equal(ra.ts, rb.ts):
            return "horas de teste diferentes"
        if not np.array_equal(ra.pont, rb.pont):
            return "horas pontuadas diferentes"
        return None

    def troca_permitida(self, nomes: tuple[str, ...]) -> bool:
        return not any(n in FISICA_PURA or n in self.specs for n in nomes)

    def parear(self, A: str, B: str, b: str, a: int) -> dict[str, Any]:
        ea, eb = self.esperadas(b, a, A), self.esperadas(b, a, B)
        if ea is None and eb is None:
            sementes: list = [None]
        elif ea is None:
            sementes = list(eb)
        elif eb is None:
            sementes = list(ea)
        else:
            sementes = sorted(set(ea) & set(eb))
        out = {"esperadas": sementes, "usados": [], "reposicoes": [], "recusados": [], "faltando": [],
               "sem_reposicao": []}
        usados_s: set = set()
        for s in sementes:
            ra, rb = self.obter(b, a, A, s), self.obter(b, a, B, s)
            sa, sb = self.estado(ra), self.estado(rb)
            if sa == "ok" and sb == "ok":
                motivo = self.incompativel(ra, rb)
                if motivo:
                    out["recusados"].append({"semente": s, "A": ra.id, "B": rb.id, "motivo": motivo})
                else:
                    out["usados"].append((s, ra, rb))
                    usados_s.add(s)
                continue
            if "falhou" in (sa, sb) and self.troca_permitida((A, B)):
                for r in SEMENTES_REPOSICAO:
                    if r in usados_s:
                        continue
                    ra2, rb2 = self.obter(b, a, A, r), self.obter(b, a, B, r)
                    if self.estado(ra2) == "ok" and self.estado(rb2) == "ok" and not self.incompativel(ra2, rb2):
                        out["usados"].append((r, ra2, rb2))
                        usados_s.add(r)
                        out["reposicoes"].append({"semente": s, "reposta_por": r,
                                                  "falhou": [x.id for x in (ra, rb) if self.estado(x) == "falhou"]})
                        break
                else:
                    out["sem_reposicao"].append({"semente": s, "estados": {A: sa, B: sb}})
                continue
            out["faltando"].append({"semente": s, "estados": {A: sa, B: sb}})
        out["usados"].sort(key=lambda x: -1 if x[0] is None else x[0])
        return out

    def sementes_da_config(self, b: str, a: int, nome: str) -> dict[str, Any]:
        e = self.esperadas(b, a, nome)
        out = {"esperadas": e, "usados": [], "reposicoes": [], "faltando": []}
        if e is None:
            r = self.obter(b, a, nome, None)
            if self.estado(r) == "ok":
                out["usados"].append((None, r))
            return out
        usados_s: set = set()
        for s in e:
            r = self.obter(b, a, nome, s)
            st = self.estado(r)
            if st == "ok":
                out["usados"].append((s, r))
                usados_s.add(s)
            elif st == "falhou" and self.troca_permitida((nome,)):
                for rs in SEMENTES_REPOSICAO:
                    r2 = self.obter(b, a, nome, rs)
                    if rs not in usados_s and self.estado(r2) == "ok":
                        out["usados"].append((rs, r2))
                        usados_s.add(rs)
                        out["reposicoes"].append({"semente": s, "reposta_por": rs})
                        break
                else:
                    out["faltando"].append({"semente": s, "estado": st})
            else:
                out["faltando"].append({"semente": s, "estado": st})
        out["usados"].sort(key=lambda x: -1 if x[0] is None else x[0])
        return out


# ------------------------------------------------------------------------------------------------ estatística


def _direcao(metrica: str) -> str | None:
    if metrica in MAIOR_MELHOR:
        return "maior_melhor"
    if metrica in MENOR_MELHOR:
        return "menor_melhor"
    return None


def _favoraveis(efeitos: dict[int, float], metrica: str) -> int | None:
    d = _direcao(metrica)
    if d is None:
        return None
    return int(sum(1 for v in efeitos.values() if (v > 0 if d == "maior_melhor" else v < 0)))


def _ic(ic: dict) -> dict[str, Any]:
    return {k: ic[k] for k in ("nivel", "estimativa", "inferior", "superior", "convexo", "componentes", "envoltorio",
                               "piso_do_p")}


def _eq(eq: dict) -> dict[str, Any]:
    return {k: eq[k] for k in ("margem", "nivel", "equivalente", "nao_rejeita_menos_margem",
                               "nao_rejeita_mais_margem", "envoltorio", "rotulo")}


def _tost(t: dict) -> dict[str, Any]:
    return {k: t[k] for k in ("k", "media", "se", "margem", "p_inferior", "p_superior", "p_tost", "ic", "nivel_ic",
                              "constante", "dentro_da_margem", "equivalente")}


def bloco_por_bacia(efeitos: dict[int, float], metrica: str, inferencia: bool) -> dict[str, Any]:
    anos = sorted(efeitos)
    vals = [efeitos[a] for a in anos]
    out: dict[str, Any] = {"k": len(anos), "efeitos": {a: efeitos[a] for a in anos}, "media": _media(vals),
                           "direcao": _direcao(metrica), "anos_favoraveis": _favoraveis(efeitos, metrica)}
    if not inferencia:
        return out
    erros = []
    margem = MARGENS[metrica]
    try:
        r = permutacao.p_permutacao(efeitos)
        out.update({"p": r.p, "piso": r.piso, "n_arranjos": r.n_arranjos, "n_extremos": r.n_extremos})
    except (ValueError, AssertionError) as e:
        erros.append(f"permutação: {e}")
    try:
        esq = permutacao.esquema_da_bacia(efeitos)
        out["ic90"] = _ic(intervalos.ic_por_inversao(esq, NIVEL_IC))
        out["equivalencia_inversao"] = _eq(intervalos.equivalencia_pela_inversao(esq, margem, NIVEL_IC))
        if metrica == "nse":
            out["sensibilidade_inversao"] = {m: bool(intervalos.equivalencia_pela_inversao(esq, m, NIVEL_IC)
                                                     ["equivalente"]) for m in MARGENS_SENSIBILIDADE_NSE}
    except (ValueError, AssertionError) as e:
        erros.append(f"inversão: {e}")
    try:
        out["tost"] = _tost(tost_p1nv.tost(vals, margem, alfa=ALFA))
        if metrica == "nse":
            out["tost_sensibilidade"] = {m: _tost(t) for m, t in
                                         tost_p1nv.tost_por_margem(vals, MARGENS_SENSIBILIDADE_NSE, alfa=ALFA).items()}
    except (ValueError, AssertionError) as e:
        erros.append(f"TOST: {e}")
    if erros:
        out["erros"] = erros
    return out


def bloco_sintese(por_bacia: dict[str, dict[int, float]], metrica: str, inferencia: bool) -> dict[str, Any]:
    bacias = sorted(b for b in por_bacia if por_bacia[b])
    if not bacias:
        return {"bacias": []}
    medias = [_media(list(por_bacia[b].values())) for b in bacias]
    todos = [v for b in bacias for v in por_bacia[b].values()]
    out: dict[str, Any] = {"bacias": bacias, "uma_bacia_so": len(bacias) == 1,
                           "estimativa_principal": _media(medias), "media_doze": _media(todos),
                           "n_bacia_anos": len(todos)}
    if not inferencia:
        return out
    pb = {b: por_bacia[b] for b in bacias}
    erros = []
    try:
        rp = permutacao.p_permutacao_sintese(pb, forma="principal")
        rd = permutacao.p_permutacao_sintese(pb, forma="doze")
        out.update({"p_principal": rp.p, "p_doze": rd.p, "k_unidades": rp.k, "piso": rp.piso,
                    "n_extremos_principal": rp.n_extremos, "n_arranjos": rp.n_arranjos})
    except (ValueError, AssertionError) as e:
        erros.append(f"permutação: {e}")
    try:
        esq = permutacao.esquema_da_sintese(pb, forma="principal")
        out["ic90"] = _ic(intervalos.ic_por_inversao(esq, NIVEL_IC))
        out["equivalencia_inversao"] = _eq(intervalos.equivalencia_pela_inversao(esq, MARGENS[metrica], NIVEL_IC))
        if metrica == "nse":
            out["sensibilidade_inversao"] = {m: bool(intervalos.equivalencia_pela_inversao(esq, m, NIVEL_IC)
                                                     ["equivalente"]) for m in MARGENS_SENSIBILIDADE_NSE}
    except (ValueError, AssertionError) as e:
        erros.append(f"inversão: {e}")
    if erros:
        out["erros"] = erros
    return out


def analisar_contraste(base: Base, cid: str, A: str, B: str, tipo: str) -> dict[str, Any]:
    inferencia = tipo in ("familia", "descritivo_com_p", "pedist")
    pareamento: dict[str, dict] = {}
    efeitos: dict[str, dict[str, dict[int, float]]] = {m: {} for m in METRICAS}
    for b in BACIAS_DO_CONTRASTE.get(cid, BACIAS):
        for a in ANOS[b]:
            p = base.parear(A, B, b, a)
            if not p["esperadas"] and not p["usados"]:
                continue
            ent = {"sementes": [s for s, _, _ in p["usados"]], "reposicoes": p["reposicoes"],
                   "recusados": p["recusados"], "faltando": p["faltando"], "sem_reposicao": p["sem_reposicao"],
                   "esperadas": p["esperadas"], "efeito": {}, "por_semente": {}}
            for m in METRICAS:
                difs = {s: ra.metricas[m] - rb.metricas[m] for s, ra, rb in p["usados"]}
                ent["por_semente"][m] = difs
                if difs:
                    ef = _media(list(difs.values()))
                    ent["efeito"][m] = ef
                    if math.isfinite(ef):
                        efeitos[m].setdefault(b, {})[a] = ef
            pareamento.setdefault(b, {})[a] = ent
    por_metrica = {}
    for m in METRICAS:
        inf_m = inferencia and m in METRICAS_INFERENCIA
        pb = {b: efeitos[m][b] for b in BACIAS if efeitos[m].get(b)}
        por_metrica[m] = {"por_bacia": {b: bloco_por_bacia(pb[b], m, inf_m) for b in pb},
                          "sintese": bloco_sintese(pb, m, inf_m)}
    return {"id": cid, "A": A, "B": B, "tipo": tipo, "pareamento": pareamento, "por_metrica": por_metrica}


def leitura_do_contraste(c: dict, metrica: str, p_holm: float | None) -> dict[str, Any]:
    pm = c["por_metrica"][metrica]
    margem = MARGENS[metrica]
    medias = {b: pm["por_bacia"][b]["media"] for b in pm["por_bacia"]}
    duas = set(medias) == set(BACIAS) and all(math.isfinite(v) for v in medias.values())
    mesmo_sinal = duas and (all(v > 0 for v in medias.values()) or all(v < 0 for v in medias.values()))
    eq_sint = bool(pm["sintese"].get("equivalencia_inversao", {}).get("equivalente", False))
    dentro_bacias = duas and all(abs(v) < margem for v in medias.values())
    equivalencia = eq_sint and dentro_bacias
    diferenca = p_holm is not None and p_holm < ALFA and mesmo_sinal
    if diferenca and equivalencia:
        cat = "diferença e equivalência"
    elif diferenca:
        cat = "diferença"
    elif equivalencia:
        cat = "equivalência"
    else:
        cat = "inconclusivo"
    return {"metrica": metrica, "margem": margem, "p_holm": p_holm, "duas_bacias": duas, "medias_bacias": medias,
            "mesmo_sinal_nas_bacias": mesmo_sinal, "equivalencia_sintese_inversao": eq_sint,
            "medias_dentro_da_margem": dentro_bacias, "diferenca": diferenca, "equivalencia": equivalencia,
            "categoria": cat}


def leitura_pedist(contrastes: dict) -> dict[str, Any]:
    out = {}
    for b in BACIAS:
        perto = {}
        for cid in ("PD1", "PD2"):
            pb = contrastes[cid]["por_metrica"]["nse"]["por_bacia"].get(b)
            perto[cid] = None if pb is None else pb.get("equivalencia_inversao", {}).get("equivalente")
        if perto["PD1"] is None or perto["PD2"] is None:
            texto = "sem dados"
        elif perto["PD1"] and not perto["PD2"]:
            texto = "PeDist perto do PeOnly: o ganho vem da espacialização da Pe"
        elif perto["PD2"] and not perto["PD1"]:
            texto = "PeDist perto do Topmodel normal: o ganho vem de fechar o atalho da chuva bruta"
        elif perto["PD1"] and perto["PD2"]:
            texto = "PeDist perto dos dois: os contrastes não separam as explicações"
        else:
            texto = "nenhum dos dois perto: leitura pelo sinal e pelo intervalo"
        sementes = sorted({len(e["sementes"]) for e in contrastes["PD1"]["pareamento"].get(b, {}).values()})
        out[b] = {"perto_do_peonly_PD1": perto["PD1"], "perto_do_topmodel_PD2": perto["PD2"], "leitura": texto,
                  "sementes_por_ano": sementes}
    return out


# ------------------------------------------------------------------------------------------------ agregações


def media_por_config(base: Base, nomes: list[str]) -> dict[str, dict[str, dict[int, dict]]]:
    """Por bacia, configuração e ano: as sementes usadas, a média das métricas e o conjunto de sementes."""
    out: dict = {}
    for b in BACIAS:
        for nome in nomes:
            for a in ANOS[b]:
                sc = base.sementes_da_config(b, a, nome)
                if not sc["usados"] and not sc["faltando"]:
                    continue
                ent: dict[str, Any] = {"sementes": [s for s, _ in sc["usados"]], "reposicoes": sc["reposicoes"],
                                       "faltando": sc["faltando"], "metricas": {}, "conjunto": None}
                rods = [r for _, r in sc["usados"]]
                if rods:
                    ent["metricas"] = {m: _media([r.metricas[m] for r in rods]) for m in METRICAS}
                    if len(rods) > 1 or rods[0].semente is not None:
                        r0 = rods[0]
                        if all(np.array_equal(r.ts, r0.ts) and np.array_equal(r.pont, r0.pont) for r in rods):
                            sim = np.mean(np.stack([r.sim.astype(np.float64) for r in rods]), axis=0)
                            ent["conjunto"] = metricas_da_rodada(r0.ts, sim, r0.obs, r0.pont)
                            ent["conjunto"]["n_sementes"] = len(rods)
                out.setdefault(b, {}).setdefault(nome, {})[a] = ent
    return out


def tabela3(base: Base, por_config: dict, nomes: list[str]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    contra_lstm = {nome: analisar_contraste(base, f"tab3_{nome}", nome, REFERENCIA_TAB3, "tab3")
                   for nome in nomes if nome != REFERENCIA_TAB3}
    for b in BACIAS:
        linhas = []
        for nome in nomes:
            anos = por_config.get(b, {}).get(nome, {})
            validos = {a: e for a, e in anos.items() if e["sementes"]}
            if not validos:
                continue
            lin: dict[str, Any] = {"config": nome, "grupo": _grupo(nome, base), "k_anos": len(validos),
                                   "anos": sorted(validos), "n_rodadas": sum(len(e["sementes"]) for e in validos.values()),
                                   "sementes_por_ano": sorted({len(e["sementes"]) for e in validos.values()})}
            for m in TAB3_METRICAS:
                lin[m] = _media([e["metricas"][m] for e in validos.values()])
            conj = [e["conjunto"]["nse"] for e in validos.values() if e.get("conjunto")]
            lin["nse_conjunto"] = _media(conj) if len(conj) == len(validos) else float("nan")
            if nome != REFERENCIA_TAB3:
                ef = contra_lstm[nome]["pareamento"].get(b, {})
                efe = {a: e["efeito"]["nse"] for a, e in ef.items() if math.isfinite(e["efeito"].get("nse", float("nan")))}
                if efe:
                    lin["delta_nse_lstm"] = _media(list(efe.values()))
                    lin["anos_favoraveis"] = _favoraveis(efe, "nse")
                    lin["k_delta"] = len(efe)
                    lin["sementes_delta_por_ano"] = sorted({len(e["sementes"]) for e in ef.values()})
                    lin["pares_recusados_delta"] = sum(len(e["recusados"]) for e in ef.values())
                    lin["pares_sem_reposicao_delta"] = sum(len(e["sem_reposicao"]) for e in ef.values())
                    try:
                        ic = intervalos.ic_por_inversao(permutacao.esquema_da_bacia(efe), NIVEL_IC)
                        lin["ic90_inferior"], lin["ic90_superior"] = ic["inferior"], ic["superior"]
                    except (ValueError, AssertionError) as e:
                        lin["erro_ic90"] = str(e)
            linhas.append(lin)
        out[b] = linhas
    return out


def _grupo(nome: str, base: Base) -> str:
    if nome in base.specs:
        return "extra"
    if nome in FISICA_PURA:
        return "fisica_pura"
    if nome.endswith("_L720"):
        return "janela_720"
    principais = {x for _, a, b in FAMILIA + PEDIST for x in (a, b)}
    return "principal" if nome in principais else "descritivo"


def resumo_parametros(rodadas: list[Rodada]) -> dict[str, Any]:
    por: dict = {}
    for r in rodadas:
        lp = (r.res or {}).get("learned_params")
        if r.estado != "ok" or not isinstance(lp, dict) or not lp:
            continue
        ent = por.setdefault(r.bacia, {}).setdefault(r.nome, {})
        for k in sorted(lp):
            v = _float(lp[k])
            if math.isfinite(v):
                ent.setdefault(k, []).append(v)
        if r.iuh:
            ent.setdefault("_massa_fora_240h", []).append(r.iuh["massa_fora_240h_ponderada_area"])
            ent.setdefault("_fracao_240h_min", []).append(r.iuh["fracao_240h_min"])
    resumo: dict = {}
    for b in BACIAS:
        for nome in sorted(por.get(b, {}), key=lambda x: (PASTAS.index(x) if x in PASTAS else 99, x)):
            ent = {}
            for k, v in por[b][nome].items():
                arr = np.array(v, dtype=np.float64)
                ent[k] = {"n": int(arr.size), "media": float(arr.mean()), "mediana": float(np.median(arr)),
                          "minimo": float(arr.min()), "maximo": float(arr.max())}
                if k == "tc_scale":
                    ent[k]["n_acima_2_8"] = int((arr > LIMIAR_STC_JG).sum())
            resumo.setdefault(b, {})[nome] = ent
    jg = [{"id": r.id, "s_tc": r.iuh["s_tc"], "sigma_h": r.iuh["sigma_h"],
           "massa_fora_240h_ponderada_area": r.iuh["massa_fora_240h_ponderada_area"],
           "fracao_240h_min": r.iuh["fracao_240h_min"], "n_unidades_abaixo_0_95": r.iuh["n_unidades_abaixo_0_95"]}
          for r in rodadas if r.estado == "ok" and r.bacia == "jg" and r.iuh and r.iuh["s_tc"] > LIMIAR_STC_JG]
    t2b = []
    arq = AQUI / "resultados" / "t2b" / "t2b_resumo.csv"
    if arq.exists():
        with open(arq, encoding="utf-8", newline="") as f:
            t2b = [{k: (v if k in ("tc_tipo", "bacia") else _float(v)) for k, v in lin.items()}
                   for lin in csv.DictReader(f) if lin.get("tc_tipo") == "base"]
    return {"resumo_por_bacia_e_config": resumo, "jg_s_tc_acima_de_2_8": jg, "t2b_referencia": t2b}


# ------------------------------------------------------------------------------------------------ saídas


def _arred(x: Any, casas: int) -> Decimal | None:
    v = _float(x)
    if not math.isfinite(v):
        return None
    return Decimal(repr(v)).quantize(Decimal(1).scaleb(-casas), rounding=ROUND_HALF_UP)


def _fmt(x: Any, casas: int, tex: bool = False) -> str:
    d = _arred(x, casas)
    if d is None:
        return "NA" if tex else ""
    if d == 0:
        d = abs(d)
    s = f"{d:.{casas}f}"
    if tex and s.startswith("-"):
        s = "$-$" + s[1:]
    return s


def _fmt_sinal(x: Any, casas: int, tex: bool = False) -> str:
    s = _fmt(x, casas, tex)
    if s in ("", "NA"):
        return s
    if not s.startswith("-") and not s.startswith("$-$") and _arred(x, casas) != 0:
        s = "+" + s
    return s


def _tex(texto: str) -> str:
    return texto.replace("_", "\\_").replace("%", "\\%")


def _csv(linhas: list[dict], colunas: list[str]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=colunas, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for lin in linhas:
        w.writerow({k: _celula_csv(lin.get(k)) for k in colunas})
    return buf.getvalue()


def _celula_csv(v: Any) -> Any:
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return repr(v)
    if isinstance(v, (list, tuple)):
        return " ".join(str(x) for x in v)
    return "" if v is None else v


def tex_tab3(b: str, linhas: list[dict], provisorio: bool) -> str:
    cab = ("Configuration & NSE & Ens. NSE & logNSE & KGE & PBIAS & FHV & FLV & $|$PBIAS$|$ Jul-Oct & "
           "$\\Delta$NSE vs LSTM [90\\% CI] & Years $>0$ \\\\")
    out = ["% Gerado por consolida_cv.py; não editar à mão." + (" PROVISÓRIO: grade incompleta." if provisorio else ""),
           "\\begin{table}[htbp]", "\\centering", "\\small",
           f"\\caption{{{'(PROVISIONAL) ' if provisorio else ''}Test-year metrics in the {NOME_BACIA_EN[b]} basin "
           f"({len(ANOS[b])} test years, {ANOS[b][0]} to {ANOS[b][-1]}): mean over the test years of the seed means; "
           f"ensemble = mean of the seed predictions; $\\Delta$NSE: "
           f"mean of the yearly paired effects against the LSTM, 90\\% CI by inversion of the exact sign-permutation "
           f"test.}}",
           f"\\label{{tab:tab3_{b}}}", "\\begin{tabular}{lrrrrrrrrcc}", "\\toprule", cab, "\\midrule"]
    grupo_ant = None
    for lin in linhas:
        if grupo_ant is not None and lin["grupo"] != grupo_ant and lin["grupo"] in ("extra", "fisica_pura",
                                                                                     "janela_720"):
            out.append("\\midrule")
        grupo_ant = lin["grupo"]
        if lin["config"] == REFERENCIA_TAB3:
            ic, fav = "---", "---"           # linha de referência (esclarecimento 1)
        elif "delta_nse_lstm" in lin:
            ic = (f"{_fmt_sinal(lin['delta_nse_lstm'], 3, True)} [{_fmt_sinal(lin.get('ic90_inferior'), 3, True)}, "
                  f"{_fmt_sinal(lin.get('ic90_superior'), 3, True)}]")
            fav = f"{lin['anos_favoraveis']}/{lin['k_delta']}"
        else:
            ic, fav = "NA", "NA"
        cel = [_tex(lin["config"]), _fmt(lin["nse"], 2, True), _fmt(lin["nse_conjunto"], 2, True),
               _fmt(lin["lognse"], 2, True), _fmt(lin["kge"], 2, True), _fmt_sinal(lin["pbias"], 1, True),
               _fmt_sinal(lin["fhv"], 1, True), _fmt_sinal(lin["flv"], 1, True),
               _fmt(lin["abs_pbias_jul_out"], 1, True), ic, fav]
        out.append(" & ".join(cel) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(out)


def linhas_familia(contrastes: dict, holm: dict) -> list[dict]:
    linhas = []
    for cid, A, B in FAMILIA + DESCRITIVOS_COM_P + PEDIST:
        c = contrastes[cid]
        pm = c["por_metrica"]["nse"]
        lin: dict[str, Any] = {"contraste": cid, "A": A, "B": B, "tipo": c["tipo"]}
        for b in BACIAS:
            pb = pm["por_bacia"].get(b, {})
            lin[f"{b}_k"] = pb.get("k")
            lin[f"{b}_media"] = pb.get("media", float("nan"))
            lin[f"{b}_ic90_inf"] = pb.get("ic90", {}).get("inferior", float("nan"))
            lin[f"{b}_ic90_sup"] = pb.get("ic90", {}).get("superior", float("nan"))
            lin[f"{b}_p"] = pb.get("p", float("nan"))
            lin[f"{b}_anos_favoraveis"] = pb.get("anos_favoraveis")
            lin[f"{b}_tost_p"] = pb.get("tost", {}).get("p_tost", float("nan"))
        s = pm["sintese"]
        lin["sintese_estimativa"] = s.get("estimativa_principal", float("nan"))
        lin["sintese_ic90_inf"] = s.get("ic90", {}).get("inferior", float("nan"))
        lin["sintese_ic90_sup"] = s.get("ic90", {}).get("superior", float("nan"))
        lin["sintese_p_principal"] = s.get("p_principal", float("nan"))
        lin["sintese_p_doze"] = s.get("p_doze", float("nan"))
        lin["sintese_equivalente"] = s.get("equivalencia_inversao", {}).get("equivalente")
        lin["p_holm"] = holm.get("p_ajustado_por_contraste", {}).get(cid, float("nan"))
        lin["leitura"] = holm.get("leituras", {}).get(cid, {}).get("categoria", "")
        linhas.append(lin)
    return linhas


LEITURA_EN = {"diferença": "difference", "equivalência": "equivalence",
              "diferença e equivalência": "difference and equivalence", "inconclusivo": "inconclusive"}


def tex_familia(linhas: list[dict], provisorio: bool) -> str:
    out = ["% Gerado por consolida_cv.py; não editar à mão." + (" PROVISÓRIO: grade incompleta." if provisorio else ""),
           "\\begin{table}[htbp]", "\\centering", "\\scriptsize",
           f"\\caption{{{'(PROVISIONAL) ' if provisorio else ''}Paired NSE effects (A minus B): mean of the yearly "
           f"effects with the 90\\% CI by inversion of the exact sign-permutation test, the raw two-sided p and the "
           f"number of years with a positive effect over the number of test years, per basin, and in the synthesis "
           f"(mean of the two basin means, calendar year as the sign unit); Holm over the five contrasts of the main "
           f"family (C1 to C5), in the synthesis only; D1 to D4 descriptive with raw p; PD1 and PD2 estimation.}}",
           "\\label{tab:familia_principal}", "\\begin{tabular}{llcccccl}", "\\toprule",
           "Id & Contrast & Preto [90\\% CI], p, years $>0$ & Jacar\\'e-Gua\\c{c}u [90\\% CI], p, years $>0$ & "
           "Synthesis [90\\% CI] & p & p Holm & Reading \\\\", "\\midrule"]
    for i, lin in enumerate(linhas):
        if i == len(FAMILIA) or i == len(FAMILIA) + len(DESCRITIVOS_COM_P):
            out.append("\\midrule")

        def cel(pref: str) -> str:
            if not math.isfinite(_float(lin.get(f"{pref}_media", lin.get("sintese_estimativa")))):
                return "NA"
            return (f"{_fmt_sinal(lin[f'{pref}_media'], 3, True)} [{_fmt_sinal(lin[f'{pref}_ic90_inf'], 3, True)}, "
                    f"{_fmt_sinal(lin[f'{pref}_ic90_sup'], 3, True)}], {_fmt(lin[f'{pref}_p'], 3, True)}, "
                    f"{lin[f'{pref}_anos_favoraveis']}/{lin[f'{pref}_k']}")
        sint = ("NA" if not math.isfinite(_float(lin["sintese_estimativa"])) else
                f"{_fmt_sinal(lin['sintese_estimativa'], 3, True)} [{_fmt_sinal(lin['sintese_ic90_inf'], 3, True)}, "
                f"{_fmt_sinal(lin['sintese_ic90_sup'], 3, True)}]")
        out.append(" & ".join([lin["contraste"], _tex(f"{lin['A']} - {lin['B']}"), cel("preto"), cel("jg"), sint,
                               _fmt(lin["sintese_p_principal"], 4, True),
                               _fmt(lin["p_holm"], 4, True) if lin["tipo"] == "familia" else "",
                               LEITURA_EN.get(lin["leitura"], lin["leitura"])]) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(out)


def tex_painel(b: str, por_config: dict, nomes: list[str], provisorio: bool) -> str:
    anos = ANOS[b]
    out = ["% Gerado por consolida_cv.py; não editar à mão." + (" PROVISÓRIO: grade incompleta." if provisorio else ""),
           "\\begin{table}[htbp]", "\\centering", "\\small",
           f"\\caption{{{'(PROVISIONAL) ' if provisorio else ''}Test NSE per year in the {NOME_BACIA_EN[b]} basin "
           f"(mean of the seeds).}}",
           f"\\label{{tab:painel_{b}}}", "\\begin{tabular}{l" + "r" * len(anos) + "}", "\\toprule",
           "Configuration & " + " & ".join(str(a) for a in anos) + " \\\\", "\\midrule"]
    for nome in nomes:
        ent = por_config.get(b, {}).get(nome)
        if not ent or not any(e["sementes"] for e in ent.values()):
            continue
        cel = [_fmt(ent[a]["metricas"]["nse"], 2, True) if a in ent and ent[a]["sementes"] else "NA" for a in anos]
        out.append(_tex(nome) + " & " + " & ".join(cel) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(out)


def _gravar(destino: Path, texto: str) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name(destino.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(texto)
    os.replace(tmp, destino)


# ------------------------------------------------------------------------------------------------ principal


def conferir_plano() -> dict[str, Any]:
    sha = _sha256(PLANO) if PLANO.exists() else None
    reg = PLANO_SHA.read_text(encoding="utf-8").split()[0] if PLANO_SHA.exists() else None
    esc = {"arquivo": _rel(ESCLARECIMENTOS),
           "sha256": _sha256(ESCLARECIMENTOS) if ESCLARECIMENTOS.exists() else None}
    return {"arquivo": _rel(PLANO), "sha256": sha, "sha256_registrado": reg, "confere": bool(sha and sha == reg),
            "esclarecimentos": esc}


def consolidar(runs_dir: Path, listas: list[Path], base_extras: Path, com_extras: bool, provisorio: bool,
               ) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    plano = conferir_plano()
    grade, ignoradas = ler_listas(listas)
    achados = varrer_runs(runs_dir)
    refs: dict = {}
    rodadas: dict[tuple, Rodada] = {}
    fora_da_lista = []
    for chave in sorted(set(grade) | achados, key=lambda k: (BACIAS.index(k[0]), k[1], PASTAS.index(k[2]), k[3])):
        esperada = grade.get(chave)
        if esperada is None and chave[3] not in SEMENTES_REPOSICAO:
            fora_da_lista.append("/".join([chave[0], f"fold_{chave[1]}", chave[2], f"seed{chave[3]}"]))
            continue
        rodadas[chave] = carregar_rodada(runs_dir, chave, esperada, refs)
    specs = {s["nome"]: s for s in EXTRAS} if com_extras else {}
    extras: dict[tuple, Rodada] = {}
    for spec in specs.values():
        for b in BACIAS:
            for a in ANOS[b]:
                for s in (SEMENTES_BASE if spec["sementes"] else (None,)):
                    r = carregar_extra(spec, base_extras, runs_dir, b, a, s, refs)
                    if r is not None:
                        extras[(b, a, spec["nome"], s)] = r
    base = Base(grade, rodadas, extras, specs)

    # contrastes
    contrastes: dict[str, dict] = {}
    for grupo, tipo in ((FAMILIA, "familia"), (DESCRITIVOS_COM_P, "descritivo_com_p"), (PEDIST, "pedist"),
                        (DESCRITIVOS, "descritivo")):
        for cid, A, B in grupo:
            contrastes[cid] = analisar_contraste(base, cid, A, B, tipo)
    for cid, A, B in (CONTRASTES_EXTRAS if com_extras else ()):
        contrastes[cid] = analisar_contraste(base, cid, A, B, "extra")

    # Holm (síntese principal do NSE da família) e leituras
    pf = {cid: contrastes[cid]["por_metrica"]["nse"]["sintese"].get("p_principal") for cid, _, _ in FAMILIA}
    pf = {k: v for k, v in pf.items() if v is not None and math.isfinite(v)}
    holm: dict[str, Any] = {"m": len(pf), "contrastes": list(pf), "faltam": [c for c, _, _ in FAMILIA if c not in pf]}
    if pf:
        h = multiplicidade.holm(pf, alfa=ALFA)
        holm.update({"p": dict(zip(h["nomes"], h["p"])), "p_ajustado_por_contraste": dict(zip(h["nomes"], h["p_ajustado"])),
                     "rejeita": dict(zip(h["nomes"], h["rejeita"]))})
    leituras = {}
    for cid, _, _ in FAMILIA:
        ph = holm.get("p_ajustado_por_contraste", {}).get(cid)
        leituras[cid] = leitura_do_contraste(contrastes[cid], "nse", ph)
        leituras[cid]["equivalencia_outras_metricas"] = {
            m: leitura_do_contraste(contrastes[cid], m, None) for m in METRICAS_INFERENCIA if m != "nse"}
    holm["leituras"] = leituras

    # agregações
    nomes_tab = [p for p in PASTAS] + [s["nome"] for s in specs.values() if s["tab3"]]
    nomes_cfg = list(PASTAS) + list(specs)
    por_config = media_por_config(base, nomes_cfg)
    tab3 = tabela3(base, por_config, nomes_tab)

    # problemas e cobertura
    todas = list(rodadas.values())
    probl: dict[str, list] = {"faltando": [], "em_falha": [], "falhas_definitivas": [], "invalidas": [],
                              "pares_recusados": [], "pares_sem_reposicao": [], "pares_faltando": []}
    for r in todas:
        if r.esperada is None:
            continue
        if r.estado in ("faltando", "em_falha"):
            probl[r.estado].append(r.id)
        elif r.estado == "falhou":
            probl["falhas_definitivas"].append({"id": r.id, "motivos": r.motivos, "n_falhas": r.n_falhas,
                                                "fisica_pura": r.config in FISICA_PURA})
        elif r.estado == "invalida":
            probl["invalidas"].append({"id": r.id, "motivos": r.motivos})
    reposicoes = []
    for cid, c in contrastes.items():
        for b, anos in c["pareamento"].items():
            for a, e in anos.items():
                for x in e["recusados"]:
                    probl["pares_recusados"].append({"contraste": cid, "bacia": b, "ano": a, **x})
                for x in e["sem_reposicao"]:
                    probl["pares_sem_reposicao"].append({"contraste": cid, "bacia": b, "ano": a, **x})
                for x in e["faltando"]:
                    probl["pares_faltando"].append({"contraste": cid, "bacia": b, "ano": a, **x})
                for x in e["reposicoes"]:
                    reposicoes.append({"contraste": cid, "bacia": b, "ano": a, **x})
    probl["configs_sem_reposicao"] = []
    for b, cfgs in por_config.items():
        for nome, anos in cfgs.items():
            for a, e in anos.items():
                for x in e["reposicoes"]:
                    reposicoes.append({"config": nome, "bacia": b, "ano": a, **x})
                for x in e["faltando"]:
                    if x["estado"] == "falhou" and nome not in FISICA_PURA and nome not in specs:
                        probl["configs_sem_reposicao"].append({"config": nome, "bacia": b, "ano": a, **x})
    iuh_t2b = conferir_iuh_contra_t2b(refs)
    bloqueantes = []
    if probl["faltando"] or probl["em_falha"]:
        bloqueantes.append(f"{len(probl['faltando']) + len(probl['em_falha'])} rodadas da grade sem .done válido")
    if probl["invalidas"]:
        bloqueantes.append(f"{len(probl['invalidas'])} rodadas com conferência falha")
    sem_rep = [x for x in probl["pares_sem_reposicao"] if contrastes[x["contraste"]]["tipo"] != "extra"]
    if sem_rep or probl["configs_sem_reposicao"]:
        bloqueantes.append(f"{len(sem_rep) + len(probl['configs_sem_reposicao'])} falhas definitivas sem semente de "
                           f"reposição (pares e configurações)")
    if probl["pares_recusados"]:
        bloqueantes.append(f"{len(probl['pares_recusados'])} pares recusados")
    refs_res = {b: {a: refs[(b, a)].resumo() for a in ANOS[b] if (b, a) in refs} for b in BACIAS}
    if any(not refs[k].ok() for k in refs):
        bloqueantes.append("h5 de fold que não confere com o folds.json")
    if iuh_t2b.get("feita") and not iuh_t2b.get("confere"):
        bloqueantes.append("réplica do IUH não confere com o T2b")

    cobertura: dict = {}
    for b in BACIAS:
        for nome in PASTAS:
            chaves = [k for k in grade if k[0] == b and k[2] == nome]
            if not chaves:
                continue
            est = [rodadas[k].estado for k in chaves]
            cobertura.setdefault(b, {})[nome] = {"esperadas": len(chaves), **{e: est.count(e) for e in sorted(set(est))}}
    cob_extras: dict = {}
    for (b, a, nome, s), r in sorted(extras.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3] or 0)):
        d = cob_extras.setdefault(nome, {}).setdefault(b, {})
        d[r.estado] = d.get(r.estado, 0) + 1

    # lotes pulados
    pulados = []
    for r in todas:
        res = r.res or {}
        pul = res.get("lotes_pulados_por_epoca") or []
        if sum(pul) > 0:
            pulados.append({"id": r.id, "total_pulados": int(sum(pul)), "fracao_pulada_max": res.get("fracao_pulada_max"),
                            "estado": r.estado})

    # T3 e IUH
    difs = [(r.id, r.conferencias.get("dif_nse_results_json")) for r in todas if r.estado == "ok"]
    difs = [(i, d) for i, d in difs if d is not None]
    t3 = {"tolerancia": TOL_T3, "n_rodadas": len(difs),
          "max_dif_nse": max((d for _, d in difs), default=None),
          "acima_da_tolerancia": [{"id": i, "dif": d} for i, d in difs if d > TOL_T3]}
    if t3["acima_da_tolerancia"]:
        bloqueantes.append(f"{len(t3['acima_da_tolerancia'])} rodadas com NSE diferente do results.json (T3)")

    numeros: dict[str, Any] = {
        "descricao": "Números da nova versão do P1 (CV anual, Preto e Jacaré-Guaçu), gerados por consolida_cv.py; "
                     "fonte única do texto, das tabelas e das figuras.",
        "provisorio": bool(provisorio),
        "bloqueantes": bloqueantes,
        "plano": plano,
        "ambiente": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "h5py": h5py.__version__, "p1nv": getattr(p1nv, "__version__", None),
                     "torch_carregado": "torch" in sys.modules},
        "argumentos": {"runs": _rel(runs_dir), "listas": [_rel(c) for c in listas], "base_extras": _rel(base_extras),
                       "extras": com_extras, "provisorio": bool(provisorio)},
        "definicoes": DEFINICOES,
        "constantes": {"margens": MARGENS, "margens_sensibilidade_nse": MARGENS_SENSIBILIDADE_NSE, "alfa": ALFA,
                       "nivel_ic": NIVEL_IC, "sementes_base": SEMENTES_BASE,
                       "sementes_reposicao": SEMENTES_REPOSICAO, "limite_pulados": LIMITE_PULADOS,
                       "min_horas_dia": MIN_HORAS_DIA, "meses_jul_out": MESES_JUL_OUT, "janela_h": JANELA_H,
                       "limiar_s_tc_jg": LIMIAR_STC_JG, "tolerancia_t3": TOL_T3,
                       "familia": FAMILIA, "descritivos_com_p": DESCRITIVOS_COM_P,
                       "bacias_do_contraste": BACIAS_DO_CONTRASTE, "pedist": PEDIST,
                       "descritivos": DESCRITIVOS, "extras": EXTRAS if com_extras else [],
                       "contrastes_extras": CONTRASTES_EXTRAS if com_extras else []},
        "referencias": refs_res,
        "cobertura": {"grade": cobertura, "extras": cob_extras, "rodadas_na_grade": len(grade),
                      "fora_da_lista": fora_da_lista, "listas_ignoradas": ignoradas},
        "problemas": probl,
        "reposicoes": reposicoes,
        "lotes_pulados": {"rodadas_com_lote_pulado": pulados, "limite": LIMITE_PULADOS},
        "conferencias": {"t3_nse_results_json": t3, "iuh_contra_t2b": iuh_t2b},
        "holm_familia_nse": {k: v for k, v in holm.items() if k != "leituras"},
        "leituras_familia": leituras,
        "pedist": leitura_pedist(contrastes),
        "tab3": tab3,
        "contrastes": contrastes,
        "por_config_ano": por_config,
        "parametros_aprendidos": resumo_parametros(todas),
        "rodadas": [r.para_json() for r in todas],
        "extras_rodadas": [r.para_json() for _, r in sorted(extras.items(),
                                                             key=lambda kv: (kv[0][2], kv[0][0], kv[0][1],
                                                                             kv[0][3] or 0))],
    }

    # tabelas
    arquivos: dict[str, str] = {}
    col_tab3 = (["provisorio", "config", "grupo", "k_anos", "anos", "n_rodadas", "sementes_por_ano"]
                + list(TAB3_METRICAS) + ["nse_conjunto", "delta_nse_lstm", "ic90_inferior", "ic90_superior",
                                         "anos_favoraveis", "k_delta", "sementes_delta_por_ano",
                                         "pares_recusados_delta", "pares_sem_reposicao_delta"])
    col_delta = col_tab3[col_tab3.index("delta_nse_lstm"):]
    for b in BACIAS:
        linhas = [{"provisorio": provisorio, **lin,
                   **({c: "—" for c in col_delta} if lin["config"] == REFERENCIA_TAB3 else {})} for lin in tab3[b]]
        arquivos[f"tab3_{b}.csv"] = _csv(linhas, col_tab3)
        arquivos[f"tab3_{b}.tex"] = tex_tab3(b, tab3[b], provisorio)
        arquivos[f"painel_por_ano_nse_{b}.tex"] = tex_painel(b, por_config, nomes_tab, provisorio)
    fam = linhas_familia(contrastes, holm)
    col_fam = ["provisorio"] + list(fam[0].keys()) if fam else ["provisorio"]
    arquivos["familia_principal.csv"] = _csv([{"provisorio": provisorio, **x} for x in fam], col_fam)
    arquivos["familia_principal.tex"] = tex_familia(fam, provisorio)
    painel = []
    for b in BACIAS:
        for nome in nomes_cfg:
            for a, e in sorted(por_config.get(b, {}).get(nome, {}).items()):
                if not e["sementes"]:
                    continue
                lin = {"provisorio": provisorio, "bacia": b, "ano": a, "config": nome, "semente": "media",
                       "n_sementes": len(e["sementes"]), **e["metricas"]}
                painel.append(lin)
                if e.get("conjunto"):
                    painel.append({"provisorio": provisorio, "bacia": b, "ano": a, "config": nome, "semente": "conjunto",
                                   "n_sementes": e["conjunto"]["n_sementes"],
                                   **{m: e["conjunto"][m] for m in METRICAS}})
    arquivos["painel_por_ano.csv"] = _csv(painel, ["provisorio", "bacia", "ano", "config", "semente", "n_sementes"]
                                          + list(METRICAS))
    efe = []
    for cid, c in contrastes.items():
        for b, anos in c["pareamento"].items():
            for a, e in sorted(anos.items()):
                for m in METRICAS:
                    if m in e["efeito"]:
                        efe.append({"provisorio": provisorio, "contraste": cid, "A": c["A"], "B": c["B"], "bacia": b,
                                    "ano": a, "metrica": m, "efeito": e["efeito"][m], "n_sementes": len(e["sementes"]),
                                    "sementes": e["sementes"]})
    arquivos["efeitos_por_ano.csv"] = _csv(efe, ["provisorio", "contraste", "A", "B", "bacia", "ano", "metrica",
                                                 "efeito", "n_sementes", "sementes"])
    rod_csv = []
    for r in todas + [r for _, r in sorted(extras.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1], kv[0][3] or 0))]:
        lin = {"provisorio": provisorio, "id": r.id, "bacia": r.bacia, "ano": r.ano, "nome": r.nome,
               "semente": r.semente, "estado": r.estado, "gpu_name": r.gpu,
               "s_tc": (r.iuh or {}).get("s_tc"), "massa_fora_240h": (r.iuh or {}).get("massa_fora_240h_ponderada_area")}
        lin.update(r.metricas or {})
        rod_csv.append(lin)
    arquivos["rodadas.csv"] = _csv(rod_csv, ["provisorio", "id", "bacia", "ano", "nome", "semente", "estado",
                                             "gpu_name", "s_tc", "massa_fora_240h"] + list(METRICAS)
                                   + ["n_horas", "n_dias_jul_out", "n_dias_jul_out_i0b"])
    return numeros, arquivos, bloqueantes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default="runs", help="pasta das rodadas (relativa a grade_cv_p1); padrão runs")
    ap.add_argument("--saida", default="resultados", help="pasta de saída (relativa a grade_cv_p1); padrão resultados")
    ap.add_argument("--provisorio", action="store_true", help="aceita grade incompleta e marca tudo como provisório")
    ap.add_argument("--listas", nargs="+", default=["listas/preto.json", "listas/jg.json"],
                    help="listas do executor que definem a grade esperada")
    ap.add_argument("--base-extras", default=".", help="pasta base das raízes dos extras (padrão grade_cv_p1)")
    ap.add_argument("--sem-extras", action="store_true", help="não lê GR4H, ABC nem I0")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    runs_dir, saida = _resolver(a.runs), _resolver(a.saida)
    listas = [_resolver(x) for x in a.listas]
    numeros, arquivos, bloqueantes = consolidar(runs_dir, listas, _resolver(a.base_extras), not a.sem_extras,
                                                a.provisorio)
    pr = numeros["problemas"]
    print(f"rodadas carregadas: {len(numeros['rodadas'])} (grade esperada {numeros['cobertura']['rodadas_na_grade']}); "
          f"extras: {len(numeros['extras_rodadas'])}")
    print(f"faltando {len(pr['faltando'])}, em falha {len(pr['em_falha'])}, falhas definitivas "
          f"{len(pr['falhas_definitivas'])}, inválidas {len(pr['invalidas'])}, pares recusados "
          f"{len(pr['pares_recusados'])}, reposições {len(numeros['reposicoes'])}")
    print(f"plano P0 confere: {numeros['plano']['confere']}; T3 max |dNSE| = "
          f"{numeros['conferencias']['t3_nse_results_json']['max_dif_nse']}; IUH contra T2b: "
          f"{numeros['conferencias']['iuh_contra_t2b'].get('confere')}")
    if bloqueantes and not a.provisorio:
        print("RECUSADO (sem --provisorio): " + "; ".join(bloqueantes))
        for k in ("faltando", "em_falha", "invalidas", "pares_recusados", "pares_sem_reposicao"):
            for x in pr[k][:20]:
                print(f"  {k}: {x}")
        return 3
    texto = json.dumps(_para_json(numeros), ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    _gravar(saida / "numeros_artigo.json", texto)
    for nome, conteudo in arquivos.items():
        _gravar(saida / nome, conteudo)
    linhas = [f"{hashlib.sha256(texto.encode('utf-8')).hexdigest()}  numeros_artigo.json"]
    linhas += [f"{hashlib.sha256(c.encode('utf-8')).hexdigest()}  {n}" for n, c in sorted(arquivos.items())]
    _gravar(saida / "numeros_artigo.sha256", "\n".join(linhas) + "\n")
    print(f"gravado em {_rel(saida)}" + (" (PROVISÓRIO)" if a.provisorio else "") + f": numeros_artigo.json "
          f"(sha256 {linhas[0][:16]}...) e {len(arquivos)} tabelas")
    if bloqueantes:
        print("pendências: " + "; ".join(bloqueantes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
