"""Intervalos de confiança dos efeitos (DESENHO_CODIGO.md, 10.5; registro 7.3 e 9.3 S4 e S18; tarefa B10).

- `ic_t`: IC90 e IC95 por t com k − 1 graus de liberdade em cada bacia (registro 7.3).
- `ic_por_inversao`: IC da síntese pela inversão do teste de permutação registrado: o conjunto dos δ para os quais
  o teste, aplicado aos efeitos dos anos menos δ e com as mesmas trocas conjuntas dos anos civis, não rejeita no nível
  do intervalo (p ≥ 1 − nível; rejeita com p < 1 − nível, a desigualdade da 7.4) [V: 7.3]. Com T_s(δ) = A_s − δ·Z_s
  (A_s = Σ w·s·d e Z_s = Σ w·s), cada arranjo s entra no p enquanto |A_s − δ·Z_s| ≥ |A_1 − δ·Z_1| − tolerância, a
  mesma desigualdade e a mesma tolerância do teste, e a indicadora só muda nas raízes dessas retas, com a tolerância
  (`permutacao.quebras_do_esquema`). O p(δ) é constante por partes, e o conjunto sai exato e único: o teste, o intervalo
  e a leitura da margem usam o mesmo p (`permutacao.PCanonico`), que vale, em cada raiz, o que a conta do teste dá nela
  e, em cada trecho entre raízes, o que a conta dá no ponto do meio. O ruído de arredondamento da conta
  bruta perto de uma raiz (centenas de valores representáveis) não cria nem tira δ do conjunto: o δ isolado que a conta
  bruta aceitava depois de dois rejeitados já não contradiz o intervalo publicado, e o extremo de cada trecho é um δ
  aceito cujo vizinho representável de fora é rejeitado (terceira rodada da correção da B10, item 2 do Sol; as duas
  anteriores usavam a bisseção da conta bruta e a margem como candidato extra).
  Quinta rodada (item 5 do Sol, L103): o p de um valor representável é a contagem exata NELE (o racional exato do
  double), e nunca o p da raiz que arredonda para ele (com todos os bacia-anos em 0,046999999997666665, a contagem em
  0,047 é 50/512, e a raiz de 58/512 que arredonda para 0,047 fica abaixo dele); os extremos de cada trecho saem das
  raízes racionais exatas, arredondados para o lado aceito (o inferior de um trecho fechado em r é o menor double que
  não fica abaixo de r; o de um trecho aberto em r, o menor double acima de r; o superior, o simétrico), e uma
  conferência pela contagem exata direta garante que o extremo publicado é aceito e o representável de fora,
  rejeitado. A leitura da margem consulta o p no próprio valor dela (`nao_rejeita_em`). Um trecho sem nenhum valor
  representável (entre dois doubles vizinhos) não tem δ e não entra: é o limite declarado.
  Quarta rodada (achado 5 do Sol; item 104 da cédula): as quebras são racionais exatos e a contagem em cada quebra e em
  cada trecho é exata (`permutacao._Exato`: inteiros, com o ponto flutuante só como filtro de banda), então o p, o
  conjunto e os extremos do intervalo não dependem da versão do NumPy nem da ordem das somas, e o empate exato entre
  arranjos com efeitos grandes (1e4 ou mais, onde um ulp passa de 1e-12) não se desfaz por arredondamento: o caso de
  sete anos na JG, cinco no Preto e três em comum que dava 26/512 num NumPy e 24/512 em outro dá 26/512 em qualquer um.
  O desenho (10.5) previa bisseção com uma varredura em grade fina para conferir a monotonia [T]; a versão
  exata dispensa a hipótese de monotonia, e `ic_por_inversao_em_grade` é a conferência independente que o teste
  usa. `convexo` diz se o conjunto dos δ não rejeitados é um intervalo só; os `componentes` saem todos, e
  `equivalencia_pela_inversao` lê a equivalência no conjunto inteiro (achado do Astra, seção 3).
- `bootstrap_sintese` (S18): bootstrap percentil sobre os 9 anos civis com reposição, pesos das bacias fixos, 10.000
  reamostras e semente 42; a reamostra sem nenhum ano de uma das bacias é descartada e sorteada de novo, e o número
  de descartes é relatado [V: 7.3]. Só sensibilidade: num teste independente do registro, este bootstrap excluiu o
  zero em 11% dos casos nulos.
- `bootstrap_condicional` (S4): bootstrap em dois estágios dentro de um ano, sementes e blocos circulares de 240 h
  (24 a 720 h na S4), condicional aos anos avaliados, e não generalização entre anos [V: 7.3]. D-21 (votação de
  26/11/2026; registro 7.3): as 240 h são horas de relógio na grade horária UTC do ano, e cada bloco leva junto os
  alvos, a máscara e as previsões pareadas (as horas não pontuadas do bloco saem); as mesmas horas reamostradas valem
  para os dois braços (o par se preserva), e as mesmas sementes sorteadas também. Só vale para métricas calculadas nos
  vetores horários reamostrados: o volume dos eventos (Q2.2) e a recessão diária (Q2.3) ficam fora do escopo
  (`METRICAS_FORA_DO_ESCOPO_S4`), porque a identidade do evento e a do dia não atravessam os blocos. A leitura por 240
  observações pontuadas em sequência (a de antes da votação) não é a registrada e só sai se pedida
  (`escala="observacoes_pontuadas"`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from scipy import stats

from p1nv.estatistica import permutacao as perm
from p1nv.estatistica.tost import rotulo_da_margem

__all__ = [
    "BLOCO_BOOTSTRAP_H",
    "BLOCOS_S4_H",
    "ESCALAS_S4",
    "ESCALA_PADRAO_S4",
    "MAX_UNIDADES_INVERSAO",
    "METRICAS_FORA_DO_ESCOPO_S4",
    "N_REAMOSTRAS",
    "SEMENTE_BOOTSTRAP",
    "bootstrap_condicional",
    "bootstrap_sintese",
    "equivalencia_pela_inversao",
    "ic_por_inversao",
    "ic_por_inversao_em_grade",
    "ic_t",
    "nao_rejeita_em",
]

N_REAMOSTRAS = 10_000  # registro 7.3
SEMENTE_BOOTSTRAP = 42  # registro 7.3
BLOCO_BOOTSTRAP_H = 240  # registro 7.3
MAX_UNIDADES_INVERSAO = 16  # a inversão exata guarda os 2^k arranjos (9 unidades no registro)
BLOCOS_S4_H: tuple[int, ...] = (24, 48, 120, 240, 480, 720)  # S4: de 24 a 720 h (os valores intermediários são [T])


def ic_t(efeitos: Any, nivel: float = 0.95) -> dict[str, float]:
    """IC por t com k − 1 graus de liberdade: média ± t·desvio/√k, o desvio com k − 1 no denominador."""
    x = np.asarray(efeitos, dtype=np.float64).reshape(-1)
    k = int(x.size)
    if k < 2:
        raise ValueError(f"{k} efeito: o IC por t pede pelo menos 2 anos")
    if not bool(np.isfinite(x).all()):
        raise ValueError("efeito não finito")
    if not 0.0 < float(nivel) < 1.0:
        raise ValueError(f"nível {nivel}: tem de estar em (0, 1)")
    media = float(x.mean())
    se = float(x.std(ddof=1)) / math.sqrt(k)
    t = float(stats.t.ppf(0.5 + float(nivel) / 2.0, k - 1))
    return {
        "nivel": float(nivel),
        "k": k,
        "gl": k - 1,
        "media": media,
        "se": se,
        "t_critico": t,
        "inferior": media - t * se,
        "superior": media + t * se,
    }


# ------------------------------------------------------------------------------------- inversão do teste de permutação


def _nao_rejeita(p: np.ndarray, alfa: float) -> np.ndarray:
    """O teste não rejeita com p ≥ α: rejeita com p < α, a mesma desigualdade da 7.4 (`categorias.classificar`)."""
    return p >= float(alfa)


def _trechos(nao: np.ndarray) -> list[tuple[int, int]]:
    """Os índices (primeiro, último) de cada sequência de elementos não rejeitados."""
    saida: list[tuple[int, int]] = []
    i, n = 0, nao.size
    while i < n:
        if not nao[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and nao[j + 1]:
            j += 1
        saida.append((i, j))
        i = j + 1
    return saida


def _componentes(candidatos: np.ndarray, nao: np.ndarray) -> list[tuple[float, float]]:
    """Os trechos conexos dos candidatos não rejeitados; o que toca uma ponta de fora é ilimitado desse lado."""
    n = nao.size
    return [
        (-math.inf if i == 0 else float(candidatos[i]), math.inf if j == n - 1 else float(candidatos[j]))
        for i, j in _trechos(nao)
    ]


def _conferir_extremos(esq: perm.Esquema, trechos: list[tuple[float, float]], alfa: float, tolerancia: float) -> None:
    """Confere, pela contagem exata direta, que cada extremo finito é aceito e o representável de fora é rejeitado.

    É a propriedade que o intervalo publicado promete (o double publicado pertence ao conjunto não rejeitado, e o
    vizinho representável imediatamente fora dele, não): a estrutura das raízes (`PCanonico.componentes`) e a conta
    direta em cada valor têm de concordar nos extremos. Discordância é defeito do código, e não dado ruim
    (AssertionError).
    """
    dentro: list[float] = []
    fora: list[float] = []
    for inferior, superior in trechos:
        if math.isfinite(inferior):
            dentro.append(inferior)
            fora.append(math.nextafter(inferior, -math.inf))
        if math.isfinite(superior):
            dentro.append(superior)
            fora.append(math.nextafter(superior, math.inf))
    if not dentro:
        return
    if not bool(_nao_rejeita(perm.p_canonico_em_deltas(esq, dentro, tolerancia=tolerancia), alfa).all()):
        raise AssertionError("um extremo publicado do intervalo é rejeitado pela contagem exata no próprio valor")
    if bool(_nao_rejeita(perm.p_canonico_em_deltas(esq, fora, tolerancia=tolerancia), alfa).any()):
        raise AssertionError("o representável imediatamente fora de um extremo publicado não é rejeitado")


def _conjunto_nao_rejeitado(
    esq: perm.Esquema, alfa: float, tolerancia: float
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """Os elementos da reta (trecho, raiz, trecho, ...), a decisão do teste em cada um e os trechos de representáveis.

    Intercala os trechos abertos e as raízes (2n + 1 elementos, em ordem de δ; o primeiro e o último são ilimitados),
    decide cada um pela contagem exata (`permutacao.PCanonico`) e junta os vizinhos aceitos. Os extremos saem das raízes
    racionais exatas, arredondados para o lado aceito (`PCanonico.componentes`): o inferior de um trecho fechado numa
    raiz é o menor double que não fica abaixo dela, e o de um trecho aberto nela, o menor double acima dela; o superior,
    o simétrico. Em todo extremo finito, o δ é aceito e o valor representável imediatamente fora é rejeitado (item 3 da
    segunda rodada; item 2 da terceira; item 5 da quinta), o que se confere, no fim, pela contagem exata direta.
    """
    pc = perm.canonico_do_esquema(esq, tolerancia)
    pt, tr = pc.aceitos(alfa)
    n = len(pc.raizes)
    nao = np.empty(2 * n + 1, dtype=bool)
    nao[0::2] = tr
    nao[1::2] = pt
    elementos = np.empty(2 * n + 1, dtype=np.float64)
    elementos[0::2] = pc.representantes
    elementos[1::2] = [float(r) for r in pc.raizes]
    trechos = pc.componentes(alfa)
    if not trechos:
        raise AssertionError("o teste rejeita em todo valor representável: o p deveria ser 1 na estimativa")
    _conferir_extremos(esq, trechos, alfa, tolerancia)
    return elementos, nao, trechos


def _preparar_inversao(esq: perm.Esquema, nivel: float) -> float:
    """O α do nível (1 − nível), conferido o nível e o teto de unidades da inversão exata."""
    if not 0.0 < float(nivel) < 1.0:
        raise ValueError(f"nível {nivel}: tem de estar em (0, 1)")
    if esq.n_unidades > MAX_UNIDADES_INVERSAO:
        raise ValueError(
            f"{esq.n_unidades} unidades: a inversão exata guarda os 2^k arranjos (teto {MAX_UNIDADES_INVERSAO})"
        )
    return 1.0 - float(nivel)


def ic_por_inversao(esq: perm.Esquema, nivel: float = 0.95, *, tolerancia: float = perm.TOLERANCIA) -> dict[str, Any]:
    """O IC da síntese (ou de uma bacia) pela inversão do teste de permutação, exato (ver o docstring do módulo).

    O conjunto dos δ não rejeitados é o do p exato (`permutacao.PCanonico`: a contagem de arranjos em cada raiz e em
    cada trecho entre raízes, e em cada valor representável a contagem nele), e o teste não rejeita com p ≥ α (rejeita
    com p < α, como na 7.4): cada extremo devolvido é um δ que o próprio teste não rejeita (arredondado para o lado
    aceito da raiz) e o valor representável imediatamente fora dele é rejeitado.
    Devolve `inferior` e `superior` (o trecho que contém a `estimativa`, o δ com T(1) = 0, onde p = 1),
    `convexo` (o conjunto é um trecho só), `componentes` (todos os trechos, inclusive os de um ponto só) e
    `envoltorio` (do menor ao maior δ não rejeitado). Se o conjunto não é convexo, `inferior` e `superior` não
    descrevem o conjunto inteiro, e quem classifica usa os `componentes`: é o mesmo conjunto que a leitura da margem
    (`equivalencia_pela_inversao`) lê (achado do Astra, seção 3; terceira rodada, item 2). Com o piso do p acima de α
    (poucos anos), o intervalo é ilimitado (±inf).
    """
    alfa = _preparar_inversao(esq, nivel)
    estimativa = perm.estimativa_do_esquema(esq)
    elementos, nao, componentes = _conjunto_nao_rejeitado(esq, alfa, tolerancia)
    proprio = next((c for c in componentes if c[0] <= estimativa <= c[1]), None)
    if proprio is None:
        raise AssertionError("o teste rejeita na própria estimativa (p deveria ser 1)")
    return {
        "nivel": float(nivel),
        "estimativa": float(estimativa),
        "inferior": proprio[0],
        "superior": proprio[1],
        "convexo": len(componentes) == 1,
        "componentes": componentes,
        "envoltorio": (componentes[0][0], componentes[-1][1]),
        "n_quebras": int(elementos.size),
        "piso_do_p": esq.piso,
        "tolerancia": float(tolerancia),
    }


def _pertence(componentes: list[tuple[float, float]], valor: float) -> bool:
    """Se o valor está em algum dos trechos (fechados) do conjunto publicado."""
    return any(lo <= valor <= hi for lo, hi in componentes)


def nao_rejeita_em(
    esq: perm.Esquema, deltas: Any, nivel: float = 0.95, *, tolerancia: float = perm.TOLERANCIA
) -> np.ndarray:
    """Se o teste da inversão não rejeita cada δ dado (p ≥ 1 − nível), pelo mesmo conjunto que o intervalo publica."""
    alfa = _preparar_inversao(esq, nivel)
    return _nao_rejeita(perm.p_canonico_em_deltas(esq, deltas, tolerancia=tolerancia), alfa)


def equivalencia_pela_inversao(
    esq: perm.Esquema, margem: float, nivel: float = 0.90, *, tolerancia: float = perm.TOLERANCIA
) -> dict[str, Any]:
    """Equivalência lida no conjunto inteiro da inversão: todo δ fora de (−margem, +margem) é rejeitado?

    É "o IC90 estritamente dentro da margem" sem depender de o conjunto ser convexo: lê os `componentes` que
    `ic_por_inversao` publica (o mesmo conjunto, calculado uma vez pelo mesmo p, sem pôr a margem entre os candidatos),
    e é equivalente se o envoltório do conjunto fica estritamente dentro de (−margem, +margem) e a margem não pertence
    ao conjunto. A margem tocada pelo conjunto (δ = ±margem não rejeitado) não é equivalência (achado 11 do Sol:
    efeitos todos iguais a 0,047 − 10⁻¹² não são equivalentes a ±0,047); a margem, o conjunto e o IC publicado
    concordam por construção, inclusive quando o teste volta a aceitar um δ isolado depois de dois valores rejeitados
    (item 2 da terceira rodada do Sol). Quinta rodada (item 5 do Sol): a pertinência da margem é a contagem exata NO
    PRÓPRIO valor da margem (`nao_rejeita_em`), e não a de uma quebra que arredonda para ela: com todos os bacia-anos em
    0,046999999997666665, a contagem em 0,047 é 50/512 (rejeitada a 90%), e a quebra de 58/512 que arredonda para 0,047
    fica abaixo dele, então o conjunto de 90% termina no valor representável antes de 0,047 e a equivalência vale.
    """
    m = float(margem)
    if not m > 0:
        raise ValueError(f"margem {margem}: tem de ser positiva")
    alfa = _preparar_inversao(esq, nivel)
    _, _, trechos = _conjunto_nao_rejeitado(esq, alfa, tolerancia)
    na_menos, na_mais = (bool(x) for x in nao_rejeita_em(esq, [-m, m], nivel, tolerancia=tolerancia))
    envoltorio = (trechos[0][0], trechos[-1][1])
    dentro = bool(envoltorio[0] > -m and envoltorio[1] < m)
    equivalente = dentro and not (na_menos or na_mais)
    return {
        "margem": m,
        "nivel": float(nivel),
        "equivalente": equivalente,
        "nao_rejeita_menos_margem": bool(na_menos),
        "nao_rejeita_mais_margem": bool(na_mais),
        "envoltorio": envoltorio,
        "componentes": trechos,
        "rotulo": rotulo_da_margem(m) if equivalente else None,
    }


def ic_por_inversao_em_grade(
    esq: perm.Esquema, nivel: float = 0.95, *, meia_largura: float | None = None, passos: int = 4001
) -> dict[str, Any]:
    """Conferência independente: o p em uma grade fina de δ, o mesmo conjunto dos não rejeitados e a monotonia.

    Varre `passos` valores de δ em torno da estimativa (por padrão, ±4 vezes a amplitude dos efeitos), conta o p
    por força bruta (`perm.p_bruto_do_esquema`, que não usa as quebras) e devolve o menor e o maior δ não rejeitados da
    grade, se o conjunto da grade é um intervalo só e se o p decresce afastando-se da estimativa (monotonia, a
    hipótese da bisseção do desenho).
    """
    alfa = 1.0 - float(nivel)
    estimativa = float(np.sum(esq.w * esq.d) / np.sum(esq.w))
    amplitude = float(np.ptp(esq.d)) or 1.0
    largura = 4.0 * amplitude if meia_largura is None else float(meia_largura)
    grade = np.linspace(estimativa - largura, estimativa + largura, int(passos))
    p = np.array([perm.p_bruto_do_esquema(esq, float(d)) for d in grade])
    nao_rejeita = _nao_rejeita(p, alfa)
    idx = np.flatnonzero(nao_rejeita)
    centro = int(np.argmin(np.abs(grade - estimativa)))
    monotona_esq = bool(np.all(np.diff(p[: centro + 1]) >= -1e-12))
    monotona_dir = bool(np.all(np.diff(p[centro:]) <= 1e-12))
    return {
        "inferior": float(grade[idx[0]]) if idx.size else math.nan,
        "superior": float(grade[idx[-1]]) if idx.size else math.nan,
        "um_intervalo": bool(idx.size == 0 or idx[-1] - idx[0] + 1 == idx.size),
        "monotona": monotona_esq and monotona_dir,
        "passo": float(grade[1] - grade[0]),
    }


# --------------------------------------------------------------------------------------- bootstrap


def bootstrap_sintese(
    por_bacia: Mapping[str, Mapping[int, float]],
    *,
    n_reamostras: int = N_REAMOSTRAS,
    semente: int = SEMENTE_BOOTSTRAP,
    nivel: float = 0.95,
    forma: str = "principal",
) -> dict[str, Any]:
    """Bootstrap percentil da síntese (S18): os anos civis reamostrados com reposição, os pesos das bacias fixos.

    Cada reamostra sorteia, com reposição, tantos anos civis quanto há (9, de 2017 a 2025); a estimativa de uma
    bacia é a média dos efeitos dos anos sorteados que ela tem (um ano sorteado duas vezes pesa duas), e a síntese,
    a média das bacias (`principal`) ou a média dos bacia-anos sorteados (`doze`). A reamostra em que alguma bacia
    fica sem ano é descartada e sorteada de novo; os descartes dentro do consumo das `n_reamostras` válidas saem
    em `n_descartadas`. O gerador é `np.random.default_rng(semente)`, em blocos de `n_reamostras` linhas.
    """
    if forma not in perm.FORMAS_DA_SINTESE:
        raise ValueError(f"forma {forma!r}: as opções são {perm.FORMAS_DA_SINTESE}")
    bacias = sorted(por_bacia)
    anos = sorted({int(a) for b in bacias for a in por_bacia[b]})
    u = len(anos)
    d = np.zeros((u, len(bacias)))
    m = np.zeros((u, len(bacias)))
    for j, b in enumerate(bacias):
        for a, v in por_bacia[b].items():
            d[anos.index(int(a)), j] = float(v)
            m[anos.index(int(a)), j] = 1.0
    if not bool((m.sum(axis=0) > 0).all()):
        raise ValueError("bacia sem efeitos")
    n = int(n_reamostras)
    rng = np.random.default_rng(int(semente))
    estatisticas: list[np.ndarray] = []
    validas = 0
    while validas < n:
        sorteio = rng.integers(0, u, size=(n, u))
        contagem = (sorteio[:, :, None] == np.arange(u)[None, None, :]).sum(axis=1).astype(np.float64)
        soma, cont = contagem @ d, contagem @ m
        ok = (cont > 0).all(axis=1)
        est = np.full(n, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            if forma == "principal":
                est[ok] = (soma[ok] / cont[ok]).mean(axis=1)
            else:
                est[ok] = soma[ok].sum(axis=1) / cont[ok].sum(axis=1)
        estatisticas.append(est)
        validas += int(ok.sum())
    todas = np.concatenate(estatisticas)
    posicoes = np.flatnonzero(np.isfinite(todas))
    escolhidas = todas[posicoes[:n]]
    descartadas = int(posicoes[n - 1]) + 1 - n
    alfa = 1.0 - float(nivel)
    inferior, superior = (float(x) for x in np.quantile(escolhidas, [alfa / 2.0, 1.0 - alfa / 2.0]))
    return {
        "nivel": float(nivel),
        "forma": forma,
        "n_reamostras": n,
        "semente": int(semente),
        "n_descartadas": descartadas,
        "inferior": inferior,
        "superior": superior,
        "media": float(escolhidas.mean()),
        "exclui_zero": bool(inferior > 0 or superior < 0),
        "estatisticas": escolhidas,
    }


def _indices_de_blocos(rng: np.random.Generator, n_horas: int, bloco: int) -> np.ndarray:
    """Índices de uma reamostra por blocos circulares de `bloco` horas, com n_horas no total."""
    n_blocos = -(-n_horas // bloco)
    inicios = rng.integers(0, n_horas, size=n_blocos)
    return ((inicios[:, None] + np.arange(bloco)[None, :]) % n_horas).reshape(-1)[:n_horas]


ESCALAS_S4: tuple[str, ...] = ("grade_horaria", "observacoes_pontuadas")
ESCALA_PADRAO_S4 = "grade_horaria"  # a registrada (7.3, D-21): 240 horas de relógio na grade UTC, com a máscara
# as métricas que não se calculam nos vetores horários reamostrados (7.3: "the event-volume and daily recession
# contrasts are outside its scope"): o erro de volume dos eventos (Q2.2) e a taxa de recessão diária (Q2.3)
METRICAS_FORA_DO_ESCOPO_S4: tuple[str, ...] = ("q22", "q23", "erro_de_volume_dos_eventos", "taxa_de_recessao_diaria")


def _bootstrap_uma_escala(
    o: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    metrica: Callable[[np.ndarray, np.ndarray], float],
    pontuada: np.ndarray,
    *,
    bloco_h: int,
    n_reamostras: int,
    semente: int,
    nivel: float,
) -> dict[str, Any]:
    """Uma leitura da S4: blocos circulares de `bloco_h` posições sobre o vetor dado, só as posições `pontuada`.

    Na leitura das observações pontuadas, o vetor já é o das horas pontuadas em sequência (`pontuada` todo True); na
    da grade horária, o vetor é a grade do ano e as posições não pontuadas saem depois de sorteado o bloco (o bloco
    cobre `bloco_h` horas de relógio). Os mesmos índices valem para os dois braços e para todas as sementes.
    """
    n = o.size
    if not 1 <= int(bloco_h) <= n:
        raise ValueError(f"bloco de {bloco_h} h para {n} posições")
    n_sem = a.shape[0]
    rng = np.random.default_rng(int(semente))
    efeitos = np.full(int(n_reamostras), np.nan)
    vazias = 0
    for r in range(int(n_reamostras)):
        sementes = rng.integers(0, n_sem, size=n_sem)
        h = _indices_de_blocos(rng, n, int(bloco_h))
        h = h[pontuada[h]]
        if h.size < 2:
            vazias += 1
            continue
        efeitos[r] = float(np.mean([metrica(o[h], a[s][h]) - metrica(o[h], b[s][h]) for s in sementes]))
    validos = efeitos[np.isfinite(efeitos)]
    if validos.size == 0:
        raise ValueError("nenhuma reamostra com horas pontuadas suficientes")
    alfa = 1.0 - float(nivel)
    inferior, superior = (float(x) for x in np.quantile(validos, [alfa / 2.0, 1.0 - alfa / 2.0]))
    todas = np.flatnonzero(pontuada)
    estimativa = float(np.mean([metrica(o[todas], a[s][todas]) - metrica(o[todas], b[s][todas]) for s in range(n_sem)]))
    return {
        "nivel": float(nivel),
        "bloco_h": int(bloco_h),
        "n_reamostras": int(n_reamostras),
        "n_reamostras_vazias": int(vazias),
        "semente": int(semente),
        "estimativa": estimativa,
        "inferior": inferior,
        "superior": superior,
        "efeitos": validos,
    }


def bootstrap_condicional(
    obs: Any,
    sim_a: Any,
    sim_b: Any,
    metrica: Callable[[np.ndarray, np.ndarray], float],
    *,
    pontuada: Any | None = None,
    bloco_h: int = BLOCO_BOOTSTRAP_H,
    n_reamostras: int = 1000,
    semente: int = SEMENTE_BOOTSTRAP,
    nivel: float = 0.95,
    escala: str = ESCALA_PADRAO_S4,
    nome_da_metrica: str | None = None,
) -> dict[str, Any]:
    """Bootstrap condicional em dois estágios do efeito de um ano (primeiro braço menos segundo), S4.

    D-21 (registro 7.3): os blocos circulares são de `bloco_h` horas de relógio na grade horária UTC do ano, e cada
    bloco leva os alvos, a máscara e as previsões pareadas. `obs`, `sim_a` e `sim_b` são, então, os vetores da grade
    inteira do ano (`obs` com n posições; `sim_a` e `sim_b`, (n_sementes, n), linha a linha da mesma semente), e
    `pontuada` é a máscara booleana das horas pontuadas na grade (as horas com vazão observada, fora da máscara de
    pulsos); as horas não pontuadas de um bloco sorteado saem da reamostra. Sem `pontuada`, a leitura registrada se
    recusa: passar só as horas pontuadas em sequência trocaria a unidade do bloco, sem aviso (para uma grade toda
    pontuada, passe `pontuada` toda verdadeira).

    A cada reamostra: sorteia sementes com reposição e blocos circulares (os mesmos índices para todas as sementes e
    para os dois braços); o efeito é a média, nas sementes sorteadas, de `metrica(obs[h], sim_a[s][h]) −
    metrica(obs[h], sim_b[s][h])`. É evidência condicional aos anos avaliados, e não generalização entre anos [V: 7.3].
    Só as métricas horárias de vetor (NSE e afins) cabem aqui; `nome_da_metrica` em `METRICAS_FORA_DO_ESCOPO_S4` (o
    erro de volume dos eventos do Q2.2 e a taxa de recessão do Q2.3, que precisam da identidade do evento e do dia) é
    recusado.

    `escala="observacoes_pontuadas"` (não registrada; só diagnóstico): os blocos de `bloco_h` observações pontuadas em
    sequência, que fecham por cima das lacunas da máscara; com `pontuada`, só as horas pontuadas entram, e sem ela
    os vetores já são as horas pontuadas em sequência.
    """
    if escala not in ESCALAS_S4:
        raise ValueError(f"escala {escala!r}: as opções são {ESCALAS_S4}")
    if nome_da_metrica is not None and str(nome_da_metrica) in METRICAS_FORA_DO_ESCOPO_S4:
        raise ValueError(
            f"a métrica {nome_da_metrica!r} está fora do escopo do bootstrap condicional (registro 7.3: só métricas "
            "calculadas nos vetores horários reamostrados; o volume dos eventos e a recessão diária ficam de fora)"
        )
    o = np.asarray(obs, dtype=np.float64).reshape(-1)
    a = np.asarray(sim_a, dtype=np.float64)
    b = np.asarray(sim_b, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape or a.shape[1] != o.size:
        raise ValueError(f"obs {o.shape}, sim_a {a.shape} e sim_b {b.shape} não combinam (sementes, horas)")
    opcoes = {"bloco_h": bloco_h, "n_reamostras": n_reamostras, "semente": semente, "nivel": nivel}
    pt: np.ndarray | None = None
    if pontuada is not None:
        pt = np.asarray(pontuada)
        if pt.dtype != np.bool_ or pt.shape != o.shape:
            raise ValueError(f"`pontuada` tem de ser booleana na grade, com a forma {o.shape}")
        if not bool(np.isfinite(o[pt]).all() and np.isfinite(a[:, pt]).all() and np.isfinite(b[:, pt]).all()):
            raise ValueError("valor não finito numa hora pontuada")
    if escala == "grade_horaria":
        if pt is None:
            raise ValueError(
                "a leitura da grade horária pede a máscara `pontuada` na grade (D-21: os blocos são de horas de "
                "relógio); para uma grade toda pontuada, passe `pontuada` toda verdadeira"
            )
        leitura = _bootstrap_uma_escala(o, a, b, metrica, pt, **opcoes)
        unidade = "horas de relógio na grade UTC do ano, com os alvos, a máscara e as previsões pareadas de cada bloco"
    else:
        idx = np.arange(o.size) if pt is None else np.flatnonzero(pt)
        leitura = _bootstrap_uma_escala(o[idx], a[:, idx], b[:, idx], metrica, np.ones(idx.size, dtype=bool), **opcoes)
        unidade = "observações pontuadas em sequência (não registrada: diagnóstico)"
    return {
        **leitura,
        "escala": escala,
        "escala_registrada": ESCALA_PADRAO_S4,
        "registrada": escala == ESCALA_PADRAO_S4,
        "unidade_do_bloco": unidade,
        "nome_da_metrica": nome_da_metrica,
    }
