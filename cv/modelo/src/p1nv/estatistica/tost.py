"""TOST de equivalência dos efeitos dos anos (DESENHO_CODIGO.md, 10.5; registro 7.3 e 7.6; tarefa B10).

Dois testes t unilaterais contra ±margem, com k − 1 graus de liberdade; o p do TOST é o maior dos dois; há
equivalência quando o IC90 cabe na margem, escrita "within ±0.047" para o NSE [V: 7.3]. Margens do registro (7.6):
±0,047 em NSE, ±0,035 em logNSE e ±8 pontos em |PBIAS| de julho a outubro. O TOST e o IC90 dizem a mesma coisa:
p do TOST < 0,05 se e somente se o IC90 por t está dentro de (−margem, +margem) [V: o teste confere em dados
aleatórios].

H0 inferior: μ ≤ −margem, com t = (média + margem)/ep e p = P(T ≥ t); H0 superior: μ ≥ +margem, com
t = (média − margem)/ep e p = P(T ≤ t). Com o desvio nulo (efeitos todos iguais), o ep é zero e cada p é 0 ou 1.

Constância e borda da margem (correção da B10, achado 3 do Sol): a constância se detecta pelos valores de entrada
(todos iguais, bit a bit), antes de calcular média e desvio, e a média é então o próprio valor; sete efeitos de 0,047
não viram 0,04699999999999999 com um desvio positivo de arredondamento. E a equivalência exige as duas condições ao
mesmo tempo, com as mesmas desigualdades estritas: o p do TOST abaixo de α e o IC90 estritamente dentro de
(−margem, +margem). As duas dizem o mesmo em aritmética exata; em ponto flutuante, exigir as duas impede a falsa
equivalência na borda (`equivalente` e `dentro_da_margem` nunca discordam no sentido de declarar equivalência fora).

Na síntese, a equivalência é a do IC90 por inversão do teste de permutação (`equivalencia_por_intervalo`, ou a
leitura direta pelo teste em `intervalos.equivalencia_pela_inversao`): nenhuma alegação depende só da síntese (7.4).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import stats

__all__ = [
    "ALFA",
    "MARGENS",
    "equivalencia_por_intervalo",
    "margens_do_registro",
    "rotulo_da_margem",
    "tost",
    "tost_por_margem",
]

ALFA = 0.05
MARGENS: dict[str, float] = {"nse": 0.047, "lognse": 0.035, "abs_pbias_jul_out": 8.0}  # registro 7.6


def rotulo_da_margem(margem: float, *, digitos: int = 3) -> str:
    """O rótulo do registro, "within ±0.047" (a margem com `digitos` casas, sem zeros à direita desnecessários)."""
    texto = f"{float(margem):.{digitos}f}".rstrip("0").rstrip(".")
    return f"within ±{texto}"


def tost(efeitos: Any, margem: float, *, alfa: float = ALFA) -> dict[str, Any]:
    """TOST dos efeitos dos anos de uma bacia contra ±margem (registro 7.3): os dois p, o p do TOST e o IC90."""
    x = np.asarray(efeitos, dtype=np.float64).reshape(-1)
    k = int(x.size)
    m = float(margem)
    if k < 2:
        raise ValueError(f"{k} efeito: o TOST pede pelo menos 2 anos")
    if not m > 0:
        raise ValueError(f"margem {margem}: tem de ser positiva")
    if not bool(np.isfinite(x).all()):
        raise ValueError("efeito não finito")
    gl = k - 1
    t_critico = float(stats.t.ppf(1.0 - float(alfa), gl))  # IC de nível 1 − 2α (90% com α = 0,05)
    constante = bool(np.all(x == x[0]))  # pelos valores de entrada, antes de qualquer conta (achado 3 do Sol)
    if constante:  # efeitos todos iguais: o desvio é nulo e cada teste unilateral decide sem incerteza
        media = float(x[0])
        se = 0.0
        t_inf = math.inf if media > -m else (-math.inf if media < -m else 0.0)
        t_sup = -math.inf if media < m else (math.inf if media > m else 0.0)
        p_inf = 0.0 if media > -m else 1.0
        p_sup = 0.0 if media < m else 1.0
        ic = (media, media)
    else:
        media = float(x.mean())
        se = float(x.std(ddof=1)) / math.sqrt(k)
        t_inf = (media + m) / se
        t_sup = (media - m) / se
        p_inf = float(stats.t.sf(t_inf, gl))
        p_sup = float(stats.t.cdf(t_sup, gl))
        ic = (media - t_critico * se, media + t_critico * se)
    p_tost = max(p_inf, p_sup)
    dentro = bool(ic[0] > -m and ic[1] < m)
    equivalente = bool(p_tost < float(alfa) and dentro)
    return {
        "k": k,
        "gl": gl,
        "media": media,
        "se": se,
        "margem": m,
        "t_inferior": t_inf,
        "t_superior": t_sup,
        "p_inferior": p_inf,
        "p_superior": p_sup,
        "p_tost": p_tost,
        "ic": ic,
        "nivel_ic": 1.0 - 2.0 * float(alfa),
        "constante": constante,
        "dentro_da_margem": dentro,
        "equivalente": equivalente,
        "rotulo": rotulo_da_margem(m) if equivalente else None,
    }


def tost_por_margem(efeitos: Any, margens: Sequence[float], *, alfa: float = ALFA) -> dict[float, dict[str, Any]]:
    """O TOST em cada margem de uma lista (S5, de 0,03 a 0,06): o veredito por margem, sem escolher uma."""
    return {float(m): tost(efeitos, float(m), alfa=alfa) for m in margens}


def equivalencia_por_intervalo(ic90: tuple[float, float], margem: float) -> dict[str, Any]:
    """Equivalência de um IC90 já calculado (por exemplo, o da síntese por inversão): dentro de (−margem, +margem)?"""
    inferior, superior = float(ic90[0]), float(ic90[1])
    m = float(margem)
    if not m > 0:
        raise ValueError(f"margem {margem}: tem de ser positiva")
    dentro = bool(inferior > -m and superior < m)
    return {
        "ic90": (inferior, superior),
        "margem": m,
        "equivalente": dentro,
        "rotulo": rotulo_da_margem(m) if dentro else None,
    }


def margens_do_registro(cfg_contrastes: Mapping[str, Any] | None = None) -> dict[str, float]:
    """As margens do registro: a de NSE vem de `configs/contrastes.yaml` e as de logNSE e |PBIAS|, do registro (7.6)."""
    from p1nv.configs import carregar_yaml  # só aqui: o módulo não precisa de disco para os testes numéricos

    cfg = carregar_yaml("contrastes") if cfg_contrastes is None else cfg_contrastes
    return {**MARGENS, "nse": float(cfg["margens"]["nse"])}
