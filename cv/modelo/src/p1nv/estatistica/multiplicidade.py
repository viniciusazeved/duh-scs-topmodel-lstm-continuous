"""Multiplicidade (DESENHO_CODIGO.md, 10.5; registro 7.5 e 6.1; tarefa B10).

- Família 1 (Q1.1, Q1.2, Q1.3): Holm nos três p de superioridade. A alegação conjunta de que as três diferenças
  ficam dentro de ±0,047 é um teste de interseção-união e não pede ajuste: vale se os três p do TOST ficam abaixo de
  0,05 (o maior deles decide). Alegação individual de equivalência leva Holm nos p do TOST [V: 7.5].
- Família 2 (Q2.1, Q2.2, Q2.3): sequência fixa a 0,05, cada passo bilateral, que para no primeiro passo cuja
  superioridade não rejeita; os contrastes não alcançados viram secundários pré-registrados. Só a superioridade abre o
  passo seguinte: a equivalência no Q2.1 encerra a sequência. No Q2.1, a superioridade e o TOST dentro de ±0,047 são
  testados a 0,05. No recuo para a M04, a sequência é Q2.1 e Q2.2 [V: 7.5; 6.1].
- Família 3: um contraste a 0,05, sem ajuste.
- Benjamini-Hochberg só como triagem exploratória, com o rótulo [V: 7.5].

"Rejeita" num passo da sequência é a diferença demonstrada da 7.4: p da permutação abaixo de 0,05 e IC95 sem o zero,
em qualquer direção (o critério `rejeita` do `poder_i0b.py`, que mede o poder da sequência; D-01, votação de
26/11/2026). O caso duplo do Q2.1 (diferença e equivalência demonstradas) abre o Q2.2, e só a equivalência sem
diferença demonstrada encerra a sequência; um passo alcançado com menos de dois anos elegíveis não tem teste e encerra a
sequência sem categoria confirmatória, com o motivo, o k e o piso. `exigir_ic=False` (só o p) e
`equivalencia_encerra=True` são as leituras que a votação recusou: `leituras_da_sequencia` as grava ao lado da
registrada, só para reproduzir (correção da B10).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "ALFA",
    "CASO_DUPLO_PADRAO",
    "CRITERIOS_DE_REJEICAO",
    "CRITERIO_PADRAO",
    "LEITURAS_DO_CASO_DUPLO",
    "ORDEM_FAMILIA_2",
    "ORDEM_FAMILIA_2_RECUO_M04",
    "Passo",
    "benjamini_hochberg",
    "holm",
    "interseccao_uniao",
    "leituras_da_sequencia",
    "sequencia_fixa",
]

ALFA = 0.05
ORDEM_FAMILIA_2: tuple[str, ...] = ("Q2.1", "Q2.2", "Q2.3")
ORDEM_FAMILIA_2_RECUO_M04: tuple[str, ...] = ("Q2.1", "Q2.2")


def _vetor_p(pvalores: Mapping[str, float] | Sequence[float]) -> tuple[list[str], np.ndarray]:
    if isinstance(pvalores, Mapping):
        nomes = [str(k) for k in pvalores]
        p = np.array([float(v) for v in pvalores.values()], dtype=np.float64)
    else:
        p = np.array([float(v) for v in pvalores], dtype=np.float64)
        nomes = [str(i) for i in range(p.size)]
    if p.size == 0:
        raise ValueError("nenhum p")
    if not bool(np.isfinite(p).all()) or float(p.min()) < 0 or float(p.max()) > 1:
        raise ValueError("p fora de [0, 1] ou não finito")
    return nomes, p


def holm(pvalores: Mapping[str, float] | Sequence[float], *, alfa: float = ALFA) -> dict[str, Any]:
    """Holm (passo a passo descendente): p ajustado e a rejeição de cada hipótese.

    Com os p ordenados p(1) ≤ … ≤ p(m), o ajustado é max_{j ≤ i} min(1, (m − j + 1)·p(j)); rejeita-se se o ajustado
    é menor que α (equivale ao procedimento de limiares α/(m − i + 1) parando no primeiro que falha). Empates saem na
    ordem dada. Devolve os p ajustados e as rejeições na ordem de entrada.
    """
    nomes, p = _vetor_p(pvalores)
    m = p.size
    ordem = np.argsort(p, kind="stable")
    multiplicado = np.minimum(1.0, (m - np.arange(m)) * p[ordem])
    ajustado_ordenado = np.maximum.accumulate(multiplicado)
    ajustado = np.empty(m)
    ajustado[ordem] = ajustado_ordenado
    return {
        "alfa": float(alfa),
        "m": m,
        "nomes": nomes,
        "p": p.tolist(),
        "p_ajustado": ajustado.tolist(),
        "rejeita": (ajustado < float(alfa)).tolist(),
        "ordem": [int(i) for i in ordem],
    }


def interseccao_uniao(pvalores_tost: Mapping[str, float] | Sequence[float], *, alfa: float = ALFA) -> dict[str, Any]:
    """Alegação conjunta de equivalência por interseção-união: vale se todos os p do TOST ficam abaixo de α, sem ajuste.

    O p da alegação conjunta é o maior dos p do TOST.
    """
    nomes, p = _vetor_p(pvalores_tost)
    pior = int(np.argmax(p))
    return {
        "alfa": float(alfa),
        "p": float(p[pior]),
        "pior": nomes[pior],
        "equivalencia_conjunta": bool(float(p[pior]) < float(alfa)),
    }


def benjamini_hochberg(pvalores: Mapping[str, float] | Sequence[float]) -> dict[str, Any]:
    """Benjamini-Hochberg: p ajustado (q), só para triagem exploratória, com o rótulo do registro (7.5)."""
    nomes, p = _vetor_p(pvalores)
    m = p.size
    ordem = np.argsort(p, kind="stable")
    q_ordenado = np.minimum.accumulate((m / (np.arange(m) + 1.0) * p[ordem])[::-1])[::-1]
    q = np.empty(m)
    q[ordem] = np.minimum(1.0, q_ordenado)
    return {"nomes": nomes, "p": p.tolist(), "q": q.tolist(), "rotulo": "triagem exploratória (Benjamini-Hochberg)"}


@dataclass(frozen=True)
class Passo:
    """Um passo da sequência fixa: o p de superioridade, se o IC95 exclui o zero e, no Q2.1, o p do TOST.

    `p_superioridade` None, ou `k` abaixo de 2 com `ic95_exclui_zero` None, é um passo sem teste estimável (sem anos,
    ou com um ano só e sem IC por t): a sequência para nele, com o motivo, o `k` e o `piso` quando definido
    (correção da B10, achado 4 do Sol). Sem o `k`, a falta do IC com `exigir_ic` continua sendo erro de quem chama.

    `equivalencia`: o indicador completo de equivalência da 7.4 (o p do TOST abaixo de α e o IC90 estritamente dentro
    da margem, `tost.tost["equivalente"]`). O `p_tost` sozinho não decide: na borda da margem ele pode ficar abaixo de
    α com o IC90 tocando a margem, e a sequência pararia por uma equivalência que a classificação recusou. Quem traz o
    `p_tost` traz também a `equivalencia` (segunda rodada da correção da B10, item 2 do Sol).
    """

    nome: str
    p_superioridade: float | None
    ic95_exclui_zero: bool | None = None
    p_tost: float | None = None
    efeito: float | None = None
    k: int | None = None
    piso: float | None = None
    equivalencia: bool | None = None


CRITERIOS_DE_REJEICAO: tuple[str, ...] = ("p_e_ic95", "so_p")  # D-01: a primeira é a registrada
CRITERIO_PADRAO = "p_e_ic95"  # o registrado: a diferença demonstrada da 7.4 (o `rejeita` do `poder_i0b.py`)
LEITURAS_DO_CASO_DUPLO: tuple[str, ...] = ("superioridade_abre", "equivalencia_encerra")  # D-01: a primeira
CASO_DUPLO_PADRAO = "superioridade_abre"  # o registrado: a diferença demonstrada abre o passo seguinte


def _nao_estimavel(p: Passo, exigir_ic: bool) -> str | None:
    """O motivo de o passo não ter teste estimável, ou None.

    Com k abaixo de 2 (um ano só) o passo não é confirmatório em nenhuma das quatro leituras da sequência: o p de
    permutação de um ano é o piso de 1 e não decide, e não há IC95 por t. O limite vale também sem `exigir_ic` (a
    leitura `so_p`): o p fica no passo só como diagnóstico (terceira rodada da correção da B10, item 5 do Sol).
    `exigir_ic` não muda o limite, só diz se o IC é exigido nos demais.
    """
    if p.p_superioridade is None:
        return "sem teste estimável (nenhum ano com efeito)"
    if p.k is not None and int(p.k) < 2:
        return f"sem teste estimável (k = {int(p.k)}: um ano só não decide e não há IC95 por t)"
    return None


def sequencia_fixa(
    passos: Sequence[Passo],
    *,
    ordem: Sequence[str] = ORDEM_FAMILIA_2,
    alfa: float = ALFA,
    exigir_ic: bool = True,
    equivalencia_encerra: bool = False,
) -> dict[str, Any]:
    """A sequência fixa da família 2: a ordem do registro, cada passo bilateral a α, até o primeiro que não rejeita.

    `passos` pode vir em qualquer ordem e tem de ter exatamente os nomes de `ordem` (o recuo da M04 usa só Q2.1 e
    Q2.2). Um passo rejeita se o p de superioridade é menor que α e, com `exigir_ic`, o IC95 não contém o zero (a
    registrada, D-01; `exigir_ic=False`, só o p, foi recusada na votação). O primeiro passo que não rejeita encerra a
    sequência; os seguintes ficam `nao_alcancado` (secundários pré-registrados). A equivalência no Q2.1 (o indicador
    completo `equivalencia`, não só o p do TOST) sem a superioridade rejeitar encerra a sequência e aparece no
    motivo. No caso duplo (diferença e
    equivalência ao mesmo tempo), `equivalencia_encerra=False` (a registrada) segue para o passo seguinte, e
    `equivalencia_encerra=True` (recusada na votação) encerra. Passo sem teste estimável encerra a sequência com o
    motivo, o `k` e o piso.
    """
    por_nome = {p.nome: p for p in passos}
    if len(por_nome) != len(passos):
        raise ValueError("passo repetido")
    if set(por_nome) != set(ordem):
        raise ValueError(f"os passos {sorted(por_nome)} não são os da ordem {list(ordem)}")
    resultado: list[dict[str, Any]] = []
    parou_em: str | None = None
    motivo = "a sequência chegou ao fim: todos os passos rejeitaram"
    for nome in ordem:
        p = por_nome[nome]
        if p.p_superioridade is not None and not 0.0 <= float(p.p_superioridade) <= 1.0:
            raise ValueError(f"{nome}: p de superioridade fora de [0, 1]")
        if parou_em is not None:
            resultado.append({"nome": nome, "situacao": "nao_alcancado", "rejeita": None})
            continue
        sem_teste = _nao_estimavel(p, exigir_ic)
        if sem_teste is not None:
            resultado.append(
                {
                    "nome": nome,
                    "situacao": "nao_estimavel",
                    "rejeita": False,
                    "p_superioridade_diagnostico": None if p.p_superioridade is None else float(p.p_superioridade),
                    "k": p.k,
                    "piso": p.piso,
                    "efeito": p.efeito,
                }
            )
            parou_em = nome
            motivo = f"{nome}: {sem_teste}" + (f"; piso do p {p.piso:g}" if p.piso is not None else "")
            continue
        if exigir_ic and p.ic95_exclui_zero is None:
            raise ValueError(f"{nome}: com `exigir_ic`, o passo precisa dizer se o IC95 exclui o zero")
        superioridade = float(p.p_superioridade) < float(alfa) and (not exigir_ic or bool(p.ic95_exclui_zero))
        if p.p_tost is not None and p.equivalencia is None:
            raise ValueError(
                f"{nome}: com o p do TOST, o passo precisa trazer o indicador completo de equivalência "
                "(`equivalencia`: p abaixo de α e IC90 estritamente dentro da margem)"
            )
        equivalencia = bool(p.equivalencia)
        rejeita = superioridade and not (equivalencia_encerra and equivalencia)
        resultado.append(
            {
                "nome": nome,
                "situacao": "testado",
                "rejeita": bool(rejeita),
                "superioridade_rejeita": bool(superioridade),
                "p_superioridade": float(p.p_superioridade),
                "equivalencia": bool(equivalencia) if (p.p_tost is not None or p.equivalencia is not None) else None,
                "p_tost": None if p.p_tost is None else float(p.p_tost),
                "efeito": p.efeito,
                "k": p.k,
                "piso": p.piso,
            }
        )
        if not rejeita:
            parou_em = nome
            if superioridade and equivalencia:
                motivo = (
                    f"{nome}: diferença e equivalência demonstradas; nesta leitura, a equivalência encerra a sequência"
                )
            elif equivalencia:
                motivo = f"{nome}: equivalência demonstrada sem diferença; a equivalência encerra a sequência"
            else:
                motivo = f"{nome}: a superioridade não rejeita"
    return {
        "alfa": float(alfa),
        "ordem": list(ordem),
        "criterio_de_rejeicao": "p_e_ic95" if exigir_ic else "so_p",
        "caso_duplo": "equivalencia_encerra" if equivalencia_encerra else "superioridade_abre",
        "passos": resultado,
        "parou_em": parou_em,
        "motivo": motivo,
        "rejeitados": [r["nome"] for r in resultado if r.get("rejeita")],
        "alcancados": [r["nome"] for r in resultado if r["situacao"] in ("testado", "nao_estimavel")],
        "nao_alcancados": [r["nome"] for r in resultado if r["situacao"] == "nao_alcancado"],
    }


def leituras_da_sequencia(
    passos: Sequence[Passo], *, ordem: Sequence[str] = ORDEM_FAMILIA_2, alfa: float = ALFA
) -> dict[str, Any]:
    """A sequência fixa nas quatro combinações de critério e caso duplo, lado a lado, com a registrada marcada (D-01).

    As chaves são "<critério>|<caso duplo>": o critério de rejeição de um passo (`p_e_ic95`, o registrado, ou `so_p`)
    e o caso duplo do Q2.1 (`superioridade_abre`, o registrado, ou `equivalencia_encerra`). `padrao` é a chave
    registrada; as outras três foram recusadas na votação e saem só para reproduzir. Os números de cada passo são os
    mesmos nas quatro; só muda quais passos são alcançados.
    """
    saida: dict[str, Any] = {}
    for criterio in CRITERIOS_DE_REJEICAO:
        for duplo in LEITURAS_DO_CASO_DUPLO:
            saida[f"{criterio}|{duplo}"] = sequencia_fixa(
                passos,
                ordem=ordem,
                alfa=alfa,
                exigir_ic=criterio == "p_e_ic95",
                equivalencia_encerra=duplo == "equivalencia_encerra",
            )
    return {"padrao": f"{CRITERIO_PADRAO}|{CASO_DUPLO_PADRAO}", "leituras": saida}
