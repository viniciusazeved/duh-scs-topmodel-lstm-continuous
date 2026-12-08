"""Permutação exata de sinal dos efeitos dos anos (DESENHO_CODIGO.md, 10.5; registro 7.3; tarefa B10).

Valor p de superioridade, bicaudal: a distribuição exata de permutação de sinal dos efeitos dos anos (2^k arranjos).
Premissas do registro: efeitos simétricos em torno de zero sob a nula e anos permutáveis dado o protocolo de
treino. Por bacia, p = proporção dos 2^k arranjos com |Σ s_i·d_i| ≥ |Σ d_i| − 1e-12 (a conta do `poder_i0b.py`,
L57 a L64 [V: o teste a compara]); pisos de 0,0625 com k = 5 (Preto) e 0,0156 com k = 7 (JG), que são 2/2^k [V: 7.3].

Na síntese, a unidade permutável é o ano civil: 9 unidades (2017 a 2025), com os anos 2021 a 2023 trocando de sinal
juntos nas duas bacias (a dependência entre anos simultâneos); a estatística é ½(média da JG + média do Preto), com
512 arranjos e piso de 0,0039 [V: 7.3]. A mesma máquina serve à média dos 12 bacia-anos (secundária) e ao intervalo
por inversão (`p1nv.estatistica.intervalos`).

`Esquema` é a estatística linear T(s) = Σ_i w_i·s_{u(i)}·(d_i − δ): `d` os efeitos, `w` os pesos, `u(i)` a unidade
(ano) de cada efeito e δ o deslocamento da nula (δ = 0 é o teste do registro; os δ ≠ 0 formam o intervalo por
inversão). Na bacia, w = 1 (a soma do registro); na síntese, os pesos do estimando (7.2).

Aritmética (quarta rodada da correção da B10, achado 5 do Sol; item 104 da cédula). A decisão de cada arranjo ("o
valor absoluto da estatística é pelo menos o observado menos 1e-12") se toma em aritmética exata, e não em ponto
flutuante: os efeitos e a tolerância entram como os racionais exatos dos doubles dados, e os pesos, como os racionais
exatos que o construtor conhece (1/(B·k_b) e 1/N; `Esquema.pesos_exatos`; sem eles, o racional exato do double). Em
ponto flutuante, com efeitos grandes (por volta de 1e4 ou mais, onde um ulp passa de 1e-12) o arredondamento de cada
soma desfazia empates exatos e dependia da ordem de soma da versão do NumPy (7 anos na JG, 5 no Preto e 3 em comum:
26/512 exato, 24/512 num NumPy e 26/512 em outro). Agora o ponto flutuante só serve de filtro (`_Exato.contar`): um
arranjo decidido pela folga acima do erro máximo do filtro entra ou sai por ela, e o que cai dentro da banda de erro
(todo empate, toda raiz) se decide com inteiros exatos. O resultado não depende da versão do NumPy nem da ordem dos
efeitos. Acima de `MAX_UNIDADES_CANONICO` unidades, o p só existe em ponto flutuante (`contagens_em_deltas`), um
limite declarado (o registro tem no máximo 9 unidades).

O p de um valor consultado é a contagem exata NAQUELE valor representável (o racional exato do double), e nunca o p de
uma raiz que arredonda para ele (quinta rodada, item 5 do Sol; registro 7.3: "the confidence set holds every shift δ
with p(δ) at least the level α"). Os extremos do intervalo saem das raízes racionais exatas, arredondados para o lado
aceito (`PCanonico.componentes`), de modo que o double publicado pertence ao conjunto não rejeitado.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

__all__ = [
    "BANDA_DO_FILTRO",
    "FORMAS_DA_SINTESE",
    "MAX_UNIDADES",
    "MAX_UNIDADES_CANONICO",
    "PCanonico",
    "TOLERANCIA",
    "Esquema",
    "ResultadoPermutacao",
    "arranjos_lineares",
    "canonico_do_esquema",
    "contagens_em_deltas",
    "esquema_da_bacia",
    "esquema_da_sintese",
    "estimativa_do_esquema",
    "p_bruto_do_esquema",
    "p_canonico_em_deltas",
    "p_do_esquema",
    "p_em_deltas",
    "p_permutacao",
    "p_permutacao_sintese",
    "piso_do_p",
    "quebras_do_esquema",
    "todos_os_sinais",
]

TOLERANCIA = 1e-12  # a do `poder_i0b.py` (L63): |Σ s·d| ≥ |Σ d| − 1e-12
MAX_UNIDADES = 24  # 2^24 arranjos: o teto da enumeração exata, em blocos
MAX_UNIDADES_CANONICO = 16  # o p exato guarda os 2^k arranjos e as quebras deles (9 unidades no registro)
FORMAS_DA_SINTESE: tuple[str, ...] = ("principal", "doze")
# Banda do filtro de ponto flutuante: 2^-47 (cerca de 7e-15), vezes a soma das grandezas que entram na folga. O erro
# de arredondamento da folga de um arranjo (A_s − δ·Z_s, o módulo, a diferença para o observado e a tolerância) é de
# no máximo cerca de 10 vezes 2^-53 desta soma, e o do δ aproximado a um double entra na mesma conta: a banda tem
# cerca de 6 vezes essa folga, e o que cai dentro dela vai à conta exata.
BANDA_DO_FILTRO = 2.0**-47
_BLOCO = 1 << 16
_ELEMENTOS_POR_BLOCO = 1 << 21  # pontos × arranjos de cada bloco do filtro


def piso_do_p(k: int) -> float:
    """O menor p bicaudal possível com k unidades: 2/2^k (só os arranjos todo mais e todo menos)."""
    return 2.0 / float(1 << int(k))


def todos_os_sinais(k: int, inicio: int = 0, fim: int | None = None) -> np.ndarray:
    """Os arranjos de sinal (±1, float64), linhas de `inicio` a `fim` dos 2^k (o bit j da linha i: unidade j).

    A linha 0 é a observada (todos +1).
    """
    n = int(k)
    if not 1 <= n <= MAX_UNIDADES:
        raise ValueError(f"{k} unidades: a enumeração exata vai de 1 a {MAX_UNIDADES}")
    total = 1 << n
    a, b = int(inicio), total if fim is None else int(fim)
    if not 0 <= a <= b <= total:
        raise ValueError(f"faixa [{a}, {b}) fora dos {total} arranjos")
    bits = (np.arange(a, b, dtype=np.int64)[:, None] >> np.arange(n, dtype=np.int64)[None, :]) & 1
    return 1.0 - 2.0 * bits.astype(np.float64)


@dataclass(frozen=True, eq=False)
class Esquema:
    """A estatística de permutação: efeitos `d`, pesos `w` e a unidade de sinal de cada efeito.

    `rotulos[i]` identifica o efeito i (por exemplo, `(bacia, ano)`); `unidade[i]` é o índice, de 0 a
    `n_unidades − 1`, da unidade que troca de sinal com ele (o ano, na bacia; o ano civil, na síntese).
    `pesos_exatos` (opcional) são os pesos como racionais exatos (1/(B·k_b), 1/N, 1): a conta exata do p os usa, de modo
    que um empate entre unidades de pesos diferentes (por exemplo, 7·(1/14) e 5·(1/10)) seja empate de verdade, e não
    uma diferença de arredondamento dos pesos; sem eles, o racional exato do `w` (o double) vale. Têm de arredondar
    para o `w`.
    """

    rotulos: tuple[object, ...]
    d: np.ndarray
    w: np.ndarray
    unidade: np.ndarray
    n_unidades: int
    unidades: tuple[object, ...]
    pesos_exatos: tuple[Fraction, ...] | None = None

    def __post_init__(self) -> None:
        n = len(self.rotulos)
        if not (self.d.shape == self.w.shape == self.unidade.shape == (n,)):
            raise ValueError("rótulos, efeitos, pesos e unidades com tamanhos diferentes")
        if n == 0:
            raise ValueError("nenhum efeito")
        if not bool(np.isfinite(self.d).all() and np.isfinite(self.w).all()):
            raise ValueError("efeito ou peso não finito")
        if int(self.unidade.min()) < 0 or int(self.unidade.max()) >= self.n_unidades:
            raise ValueError("unidade fora de 0 a n_unidades − 1")
        if len(set(self.unidade.tolist())) != self.n_unidades:
            raise ValueError("unidade sem efeito")
        if self.n_unidades > MAX_UNIDADES:
            raise ValueError(f"{self.n_unidades} unidades: o teto da enumeração exata é {MAX_UNIDADES}")
        if self.pesos_exatos is not None:
            exatos = tuple(Fraction(p) for p in self.pesos_exatos)
            if len(exatos) != n or any(float(p) != float(x) for p, x in zip(exatos, self.w.tolist(), strict=True)):
                raise ValueError("os pesos exatos não são os de `w` (um por efeito, arredondados para o mesmo double)")
            object.__setattr__(self, "pesos_exatos", exatos)

    @property
    def piso(self) -> float:
        """O menor p possível do esquema."""
        return piso_do_p(self.n_unidades)

    @property
    def peso_total(self) -> float:
        """Σ w_i: a estatística observada de um efeito constante δ é δ vezes isto."""
        return float(self.w.sum())


def esquema_da_bacia(efeitos: Mapping[int, float]) -> Esquema:
    """O esquema de uma bacia: a soma dos efeitos dos anos (w = 1), uma unidade por ano."""
    anos = sorted(int(a) for a in efeitos)
    return Esquema(
        rotulos=tuple(anos),
        d=np.array([float(efeitos[a]) for a in anos], dtype=np.float64),
        w=np.ones(len(anos)),
        unidade=np.arange(len(anos), dtype=np.int64),
        n_unidades=len(anos),
        unidades=tuple(anos),
        pesos_exatos=(Fraction(1),) * len(anos),
    )


def esquema_da_sintese(por_bacia: Mapping[str, Mapping[int, float]], *, forma: str = "principal") -> Esquema:
    """O esquema da síntese: o ano civil é a unidade de sinal, comum às bacias (2021 a 2023 trocam juntos).

    `forma='principal'`: estatística = a média das médias das bacias (peso 1/(B·k_b) em cada efeito);
    `forma='doze'`: a média dos bacia-anos (peso 1/N).
    """
    if forma not in FORMAS_DA_SINTESE:
        raise ValueError(f"forma {forma!r}: as opções são {FORMAS_DA_SINTESE}")
    if not por_bacia:
        raise ValueError("nenhuma bacia")
    bacias = sorted(por_bacia)
    anos = sorted({int(a) for b in bacias for a in por_bacia[b]})
    indice = {a: i for i, a in enumerate(anos)}
    rotulos: list[object] = []
    d: list[float] = []
    w: list[float] = []
    exatos: list[Fraction] = []
    u: list[int] = []
    n_total = sum(len(por_bacia[b]) for b in bacias)
    for b in bacias:
        if not por_bacia[b]:
            raise ValueError(f"bacia {b!r} sem efeitos")
        for a in sorted(int(x) for x in por_bacia[b]):
            rotulos.append((b, a))
            d.append(float(por_bacia[b][a]))
            peso = Fraction(1, len(bacias) * len(por_bacia[b])) if forma == "principal" else Fraction(1, n_total)
            exatos.append(peso)
            w.append(float(peso))
            u.append(indice[a])
    return Esquema(
        rotulos=tuple(rotulos),
        d=np.array(d),
        w=np.array(w),
        unidade=np.array(u, dtype=np.int64),
        n_unidades=len(anos),
        unidades=tuple(anos),
        pesos_exatos=tuple(exatos),
    )


# ------------------------------------------------------------------------------------------- a conta exata


class _Exato:
    """O esquema em aritmética exata: A_s e Z_s de todos os arranjos como inteiros, e o contador do teste.

    Com A_s = Σ_i w_i·s_{u(i)}·d_i e Z_s = Σ_i w_i·s_{u(i)} (tudo racional exato), T_s(δ) = A_s − δ·Z_s, e o arranjo s
    entra no p em δ quando |T_s(δ)| ≥ |T_1(δ)| − tolerância (o "≥" do registro, com a tolerância como racional exato do
    double). Os A_s e Z_s são inteiros na escala comum `escala` (o mínimo múltiplo dos denominadores), construídos por
    duplicação (a linha i do arranjo tem o bit j ligado quando a unidade j troca de sinal: `todos_os_sinais`), e os
    doubles `af` e `zf` são os arredondados corretos deles. A decisão de cada arranjo em um δ = P/Q é o filtro de ponto
    flutuante com banda de erro (`BANDA_DO_FILTRO`) e, dentro da banda, a comparação de inteiros
    |A_s·Q − P·Z_s| ≥ |A_1·Q − P·Z_1| − tolerância·escala·Q, sem arredondamento nenhum.
    """

    def __init__(self, esq: Esquema, tolerancia: float) -> None:
        if esq.n_unidades > MAX_UNIDADES_CANONICO:
            raise ValueError(
                f"{esq.n_unidades} unidades: a conta exata guarda os 2^k arranjos (teto {MAX_UNIDADES_CANONICO})"
            )
        n_u = esq.n_unidades
        pesos = esq.pesos_exatos if esq.pesos_exatos is not None else tuple(Fraction(float(x)) for x in esq.w)
        v = [Fraction(0)] * n_u
        zeta = [Fraction(0)] * n_u
        for i in range(len(esq.rotulos)):
            u = int(esq.unidade[i])
            v[u] += pesos[i] * Fraction(float(esq.d[i]))
            zeta[u] += pesos[i]
        tol = Fraction(float(tolerancia))
        escala = math.lcm(*(f.denominator for f in (*v, *zeta, tol)))
        vi = [f.numerator * (escala // f.denominator) for f in v]
        zi = [f.numerator * (escala // f.denominator) for f in zeta]
        a = [sum(vi)]
        z = [sum(zi)]
        for j in range(n_u):  # duplicação: as linhas com o bit j ligado têm a unidade j com o sinal trocado
            a += [x - 2 * vi[j] for x in a]
            z += [x - 2 * zi[j] for x in z]
        self.escala = escala
        self.tolerancia = float(tolerancia)
        self.tol_int = tol.numerator * (escala // tol.denominator)
        self.a = a
        self.z = z
        try:
            self.af = np.array([x / escala for x in a], dtype=np.float64)
            self.zf = np.array([x / escala for x in z], dtype=np.float64)
        except OverflowError as erro:
            raise ValueError("efeito ou peso fora do alcance de um double na soma dos arranjos") from erro
        self.abs_a = np.abs(self.af)
        self.abs_z = np.abs(self.zf)
        self.total = 1 << n_u

    # ---------------------------------------------------------------------------------------- contagem

    def contar(self, num: Sequence[int], den: Sequence[int], aproximados: np.ndarray | None = None) -> np.ndarray:
        """Para cada δ = num/den (den > 0), o número de arranjos com |T_s(δ)| ≥ |T_1(δ)| − tolerância, exato.

        `aproximados`: os δ como doubles (o arredondamento correto de num/den); sem eles, se calculam. O filtro de
        ponto flutuante decide o que cai fora da banda de erro, e a conta de inteiros, o que cai dentro dela.
        """
        n = len(num)
        saida = np.zeros(n, dtype=np.int64)
        if n == 0:
            return saida
        try:
            df = np.array([p / q for p, q in zip(num, den, strict=True)]) if aproximados is None else aproximados
        except OverflowError as erro:
            raise ValueError("δ fora do alcance de um double") from erro
        a0, z0, tol_int = self.a[0], self.z[0], self.tol_int
        tol_f = self.tolerancia
        por_bloco = max(1, _ELEMENTOS_POR_BLOCO // self.af.size)
        for i0 in range(0, n, por_bloco):
            d = df[i0 : i0 + por_bloco]
            u = self.af[None, :] - d[:, None] * self.zf[None, :]  # (δ, arranjos)
            folga = np.abs(u) - np.abs(u[:, :1]) + tol_f
            ad = np.abs(d)[:, None]
            banda = BANDA_DO_FILTRO * (
                self.abs_a[None, :] + ad * self.abs_z[None, :] + (self.abs_a[0] + ad * self.abs_z[0]) + tol_f
            )
            contagem = np.count_nonzero(folga > banda, axis=1).astype(np.int64)
            duvidosos = np.nonzero(np.abs(folga) <= banda)
            for r, s in zip(duvidosos[0].tolist(), duvidosos[1].tolist(), strict=True):
                p, q = num[i0 + r], den[i0 + r]
                if abs(self.a[s] * q - p * self.z[s]) >= abs(a0 * q - p * z0) - tol_int * q:
                    contagem[r] += 1
            saida[i0 : i0 + d.size] = contagem
        return saida

    def contar_em_doubles(self, deltas: np.ndarray) -> np.ndarray:
        """`contar` nos δ dados como doubles (cada um é o racional exato dele)."""
        d = np.asarray(deltas, dtype=np.float64).reshape(-1)
        racionais = [float(x).as_integer_ratio() for x in d.tolist()]
        return self.contar([p for p, _ in racionais], [q for _, q in racionais], d)

    # ----------------------------------------------------------------------------------------- quebras

    def raizes(self) -> list[Fraction]:
        """As quebras do p(δ) como racionais exatos, em ordem e sem repetição.

        A indicadora do arranjo s, g_s(δ) = |u_s(δ)| − |u_1(δ)| + tolerância ≥ 0 com u(δ) = A − δ·Z, só muda nas raízes
        de σ_s·u_s(δ) − σ_1·u_1(δ) + tolerância = 0 (os quatro sinais σ) e nas dobras u_s = 0 e u_1 = 0: δ = (σ_s·A_s −
        σ_1·A_1 + tolerância)/(σ_s·Z_s − σ_1·Z_1), A_s/Z_s e A_1/Z_1. Duas raízes iguais em racional são uma só.
        """
        a, z, t = self.a, self.z, self.tol_int
        a1, z1 = a[0], z[0]
        achados: set[Fraction] = set()
        if z1 != 0:
            achados.add(Fraction(a1, z1))
        for s in range(len(a)):
            a_s, z_s = a[s], z[s]
            if z_s != 0:
                achados.add(Fraction(a_s, z_s))
            for sigma_s in (1, -1):
                for sigma_1 in (1, -1):
                    den = sigma_s * z_s - sigma_1 * z1
                    if den != 0:
                        achados.add(Fraction(sigma_s * a_s - sigma_1 * a1 + t, den))
        return sorted(achados, key=lambda r: (float(r), r))


_ATRIBUTO_EXATO = "_exato_por_tolerancia"


def _exato_do_esquema(esq: Esquema, tolerancia: float) -> _Exato:
    """O `_Exato` do esquema, guardado nele (o esquema é imutável: os efeitos não mudam) por tolerância."""
    cache: dict[float, _Exato] | None = getattr(esq, _ATRIBUTO_EXATO, None)
    if cache is None:
        cache = {}
        object.__setattr__(esq, _ATRIBUTO_EXATO, cache)
    chave = float(tolerancia)
    if chave not in cache:
        cache[chave] = _Exato(esq, chave)
    return cache[chave]


_BLOCO_DELTAS = 64
_BLOCO_ARRANJOS = 4096


def _contagens_em_ponto_flutuante(esq: Esquema, deltas: np.ndarray, tolerancia: float) -> tuple[np.ndarray, int]:
    """A conta bruta em ponto flutuante, em blocos: só para os esquemas acima de `MAX_UNIDADES_CANONICO` unidades."""
    d = np.asarray(deltas, dtype=np.float64).reshape(-1)
    total = 1 << esq.n_unidades
    contagem = np.zeros(d.size, dtype=np.int64)
    for i in range(0, d.size, _BLOCO_DELTAS):
        v = esq.w[None, :] * (esq.d[None, :] - d[i : i + _BLOCO_DELTAS, None])  # (δ, efeitos)
        limite = np.abs(v.sum(axis=1)) - float(tolerancia)
        for a in range(0, total, _BLOCO_ARRANJOS):
            # (arranjos, efeitos)
            s = todos_os_sinais(esq.n_unidades, a, min(a + _BLOCO_ARRANJOS, total))[:, esq.unidade]
            t = np.abs((v[:, None, :] * s[None, :, :]).sum(axis=2))  # (δ, arranjos)
            contagem[i : i + _BLOCO_DELTAS] += np.count_nonzero(t >= limite[:, None], axis=1)
    return contagem, total


def contagens_em_deltas(esq: Esquema, deltas: np.ndarray, tolerancia: float = TOLERANCIA) -> tuple[np.ndarray, int]:
    """Para cada δ, os arranjos com |T_s(δ)| ≥ |T_1(δ)| − tolerância, e o total de arranjos.

    É a conta única do teste: o p do registro (δ = 0), o p deslocado e o intervalo por inversão a usam. Até
    `MAX_UNIDADES_CANONICO` unidades, é exata (`_Exato`: o δ é o racional exato do double dado, e a decisão de cada
    arranjo, a dos inteiros), e não depende da versão do NumPy nem da ordem das somas (quarta rodada da B10, achado 5
    do Sol). Acima disso, é a conta em ponto flutuante, um limite declarado.
    """
    if esq.n_unidades > MAX_UNIDADES_CANONICO:
        return _contagens_em_ponto_flutuante(esq, deltas, tolerancia)
    nuc = _exato_do_esquema(esq, tolerancia)
    return nuc.contar_em_doubles(deltas), nuc.total


def p_em_deltas(esq: Esquema, deltas: np.ndarray, *, tolerancia: float = TOLERANCIA) -> np.ndarray:
    """O p bicaudal do esquema em cada δ dado (`contagens_em_deltas`)."""
    contagem, total = contagens_em_deltas(esq, deltas, tolerancia)
    return contagem / total


def arranjos_lineares(esq: Esquema) -> tuple[np.ndarray, np.ndarray]:
    """A_s = Σ w·s·d e Z_s = Σ w·s de todos os arranjos (a linha 0 é a observada); T_s(δ) = A_s − δ·Z_s.

    Até `MAX_UNIDADES_CANONICO` unidades, são os doubles arredondados corretamente dos valores exatos (sem a ordem de
    soma de uma biblioteca de álgebra linear); acima, o produto em ponto flutuante.
    """
    if esq.n_unidades <= MAX_UNIDADES_CANONICO:
        nuc = _exato_do_esquema(esq, TOLERANCIA)
        return nuc.af.copy(), nuc.zf.copy()
    s = todos_os_sinais(esq.n_unidades)[:, esq.unidade]
    return s @ (esq.w * esq.d), s @ esq.w


def estimativa_do_esquema(esq: Esquema) -> float:
    """O δ em que a estatística observada se anula, T(1) = 0, isto é, A_1/Z_1: o racional exato arredondado.

    O quociente dos doubles de A_1 e Z_1 pode errar um ulp, que com efeitos grandes passa da largura da região em que o
    p vale 1 (cerca de 1e-12 sobre Z_1); o quociente exato arredondado corretamente cai sempre nela quando o efeito é
    representável (efeitos todos iguais a c dão exatamente c). Acima de `MAX_UNIDADES_CANONICO`, o quociente das somas.
    """
    if esq.n_unidades > MAX_UNIDADES_CANONICO:
        return float(np.sum(esq.w * esq.d) / np.sum(esq.w))
    nuc = _exato_do_esquema(esq, TOLERANCIA)
    if nuc.z[0] == 0:
        raise ValueError("os pesos somam zero: a estimativa do esquema não existe")
    return float(Fraction(nuc.a[0], nuc.z[0]))


def quebras_do_esquema(esq: Esquema, tolerancia: float = TOLERANCIA) -> np.ndarray:
    """As quebras do p(δ), com a tolerância do teste, em ordem e sem repetição: o double de cada raiz exata.

    As raízes são racionais exatos (`_Exato.raizes`); o double de cada uma é o arredondamento correto, e duas raízes
    que arredondam para o mesmo double são uma quebra só. Entre duas quebras seguidas o p é constante.
    """
    raizes = _exato_do_esquema(esq, tolerancia).raizes()
    return np.unique(np.array([float(r) for r in raizes], dtype=np.float64))


def _para_double(r: Fraction) -> float:
    """O double mais próximo do racional exato `r` (o arredondamento correto do Python)."""
    try:
        return float(r)
    except OverflowError as erro:
        raise ValueError("quebra do p fora do alcance de um double") from erro


def _double_acima(r: Fraction) -> float:
    """O menor double estritamente maior que o racional exato `r`."""
    f = _para_double(r)
    return f if Fraction(f) > r else math.nextafter(f, math.inf)


def _double_abaixo(r: Fraction) -> float:
    """O maior double estritamente menor que o racional exato `r`."""
    f = _para_double(r)
    return f if Fraction(f) < r else math.nextafter(f, -math.inf)


class PCanonico:
    """O p(δ) do teste como função constante por partes entre as quebras exatas, e o conjunto dos δ não rejeitados.

    Uma aritmética só para o teste, para a inversão e para a leitura da margem: a contagem exata de arranjos em cada
    δ (`contagens_em_deltas`). Entre duas raízes vizinhas (os racionais exatos em que a indicadora de um arranjo muda)
    o p é constante, e em cada raiz vale o que a conta exata dá nela (o arranjo entra com "≥", então a raiz fecha o
    trecho que a toca). O p de um δ representável é a contagem exata NAQUELE valor (o racional exato do double), nunca a
    de uma raiz que arredonda para ele: o double mais próximo de uma raiz fica de um dos lados dela, e a raiz de p maior
    (a que fecha) não é o double (quinta rodada da correção da B10, item 5 do Sol, L103: com todos os bacia-anos em
    0,046999999997666665, a contagem em 0,047 é 50/512, e a quebra de 58/512 que arredonda para 0,047 fazia a margem
    pertencer ao conjunto de 90% e suprimia a equivalência). Terceira rodada: a mesma função para o teste e para o
    intervalo. Quarta rodada: as raízes são racionais exatos e a contagem em cada raiz e em cada meio é exata
    (`_Exato`).

    `componentes(alfa)` devolve o conjunto dos δ representáveis não rejeitados como trechos de valores representáveis
    consecutivos: os extremos saem das raízes racionais exatas, arredondados para o lado aceito (o extremo inferior de
    um trecho fechado em `r` é o menor double ≥ r, o de um trecho aberto em `r` é o menor double > r, e o simétrico no
    superior), de modo que o double publicado pertence ao conjunto, e o representável imediatamente fora é rejeitado.
    Um trecho que não contém nenhum valor representável (entre dois doubles vizinhos) não tem δ e não entra.
    """

    def __init__(self, esq: Esquema, tolerancia: float = TOLERANCIA) -> None:
        if esq.n_unidades > MAX_UNIDADES_CANONICO:
            raise ValueError(
                f"{esq.n_unidades} unidades: o p canônico guarda os 2^k arranjos (teto {MAX_UNIDADES_CANONICO})"
            )
        nuc = _exato_do_esquema(esq, tolerancia)
        raizes = nuc.raizes()
        n = len(raizes)
        # os pontos a contar, em racionais exatos: as raízes e, em cada trecho aberto entre elas, o meio exato das duas
        # raízes vizinhas (nas pontas, uma folga além da primeira e da última)
        num = [r.numerator for r in raizes]
        den = [r.denominator for r in raizes]
        if n:
            escala = max(1.0, *(abs(_para_double(r)) for r in raizes))
            folga = Fraction(escala)
            esquerda, direita = raizes[0] - folga, raizes[-1] + folga
            meios_num, meios_den = [esquerda.numerator], [esquerda.denominator]
            for ra, rb in zip(raizes, raizes[1:], strict=False):
                meios_num.append(ra.numerator * rb.denominator + rb.numerator * ra.denominator)
                meios_den.append(2 * ra.denominator * rb.denominator)
            meios_num.append(direita.numerator)
            meios_den.append(direita.denominator)
        else:
            meios_num, meios_den = [0], [1]
        contagem = nuc.contar([*num, *meios_num], [*den, *meios_den])
        total = float(nuc.total)
        self._exato = nuc
        self.tolerancia = float(tolerancia)
        self.raizes: tuple[Fraction, ...] = tuple(raizes)
        self.total = int(nuc.total)
        self.contagem_nas_raizes = contagem[:n]
        self.contagem_nos_trechos = contagem[n:]
        self.p_raizes = contagem[:n].astype(np.float64) / total
        self.p_trechos = contagem[n:].astype(np.float64) / total
        # as quebras como doubles (o arredondamento de cada raiz, sem repetição) e um δ de cada trecho aberto, só para
        # leitura: a decisão do conjunto nunca passa por eles
        self.pontos = np.unique(np.array([_para_double(r) for r in raizes], dtype=np.float64))
        self.representantes = np.array([p / q for p, q in zip(meios_num, meios_den, strict=True)], dtype=np.float64)

    def p(self, deltas: Any) -> np.ndarray:
        """O p de cada δ: a contagem exata de arranjos no próprio valor (o racional exato do double dado)."""
        d = np.asarray(deltas, dtype=np.float64).reshape(-1)
        return self._exato.contar_em_doubles(d) / float(self.total)

    def aceitos(self, alfa: float) -> tuple[np.ndarray, np.ndarray]:
        """As raízes e os trechos abertos entre elas que o teste não rejeita: `(n,)` e `(n + 1,)` booleanos."""
        return self.p_raizes >= float(alfa), self.p_trechos >= float(alfa)

    def componentes(self, alfa: float) -> list[tuple[float, float]]:
        """Os trechos de valores representáveis consecutivos não rejeitados, com os extremos no lado aceito.

        Cada elemento da reta (trecho aberto, raiz, trecho aberto, ...) aceito dá a faixa de doubles que ele contém: um
        trecho aberto entre as raízes ra e rb, de `_double_acima(ra)` a `_double_abaixo(rb)` (ilimitado nas pontas);
        uma raiz, só o próprio valor, e só se ela é um double. As faixas que se tocam na reta dos representáveis (o
        seguinte do último valor de uma é o primeiro da outra, como quando uma raiz que não é double separa dois
        trechos) são um trecho só. O primeiro e o último elemento ilimitados dão -inf e +inf.
        """
        pt, tr = self.aceitos(alfa)
        n = len(self.raizes)
        faixas: list[tuple[float, float]] = []
        for k in range(n + 1):
            if tr[k]:
                inferior = -math.inf if k == 0 else _double_acima(self.raizes[k - 1])
                superior = math.inf if k == n else _double_abaixo(self.raizes[k])
                if inferior <= superior:
                    faixas.append((inferior, superior))
            if k < n and pt[k]:
                f = _para_double(self.raizes[k])
                if Fraction(f) == self.raizes[k]:
                    faixas.append((f, f))
        componentes: list[tuple[float, float]] = []
        for inferior, superior in faixas:
            if componentes and math.nextafter(componentes[-1][1], math.inf) >= inferior:
                componentes[-1] = (componentes[-1][0], max(componentes[-1][1], superior))
            else:
                componentes.append((inferior, superior))
        return componentes


_ATRIBUTO_CACHE = "_p_canonico_por_tolerancia"


def canonico_do_esquema(esq: Esquema, tolerancia: float = TOLERANCIA) -> PCanonico:
    """O `PCanonico` do esquema, guardado nele (o esquema é imutável: os efeitos não mudam) por tolerância."""
    cache: dict[float, PCanonico] | None = getattr(esq, _ATRIBUTO_CACHE, None)
    if cache is None:
        cache = {}
        object.__setattr__(esq, _ATRIBUTO_CACHE, cache)
    chave = float(tolerancia)
    if chave not in cache:
        cache[chave] = PCanonico(esq, chave)
    return cache[chave]


def p_canonico_em_deltas(esq: Esquema, deltas: Any, *, tolerancia: float = TOLERANCIA) -> np.ndarray:
    """O p do esquema em cada δ dado: a contagem exata de arranjos no próprio valor representável.

    É a função única do p (o teste, a inversão e a leitura da margem): para cada δ, o racional exato do double dado,
    nunca o p de uma raiz que arredonda para ele (quinta rodada, item 5 do Sol). Acima de `MAX_UNIDADES_CANONICO`
    unidades, a conta em ponto flutuante, um limite declarado.
    """
    d = np.asarray(deltas, dtype=np.float64).reshape(-1)
    contagem, total = contagens_em_deltas(esq, d, tolerancia)
    return contagem / total


def _contagem(esq: Esquema, delta: float, tolerancia: float) -> tuple[int, int, float]:
    """Arranjos com |T(s)| ≥ |T(1)| − tolerância, o total e a estatística observada T(1).

    A contagem é a exata no próprio δ (`contagens_em_deltas`) quando o esquema cabe nela (`MAX_UNIDADES_CANONICO`);
    acima disso, a de ponto flutuante.
    """
    total = 1 << esq.n_unidades
    contagem = int(contagens_em_deltas(esq, np.array([float(delta)]), tolerancia)[0][0])
    if esq.n_unidades <= MAX_UNIDADES_CANONICO:
        nuc = _exato_do_esquema(esq, tolerancia)
        observada = float(nuc.af[0]) - float(delta) * float(nuc.zf[0])
    else:
        observada = float((esq.w * (esq.d - float(delta))).sum())
    return contagem, total, observada


def p_bruto_do_esquema(esq: Esquema, delta: float = 0.0, *, tolerancia: float = TOLERANCIA) -> float:
    """O p do esquema pela conta direta em δ (sem as quebras), a mesma contagem de `p_do_esquema`.

    Desde a quinta rodada o p de um δ é sempre a contagem exata nele, então esta função e `p_do_esquema` coincidem; a
    conferência independente que os testes usam é o oráculo em frações exatas, sem esta biblioteca.
    """
    contagem, total = contagens_em_deltas(esq, np.array([float(delta)]), tolerancia)
    return int(contagem[0]) / total


def p_do_esquema(esq: Esquema, delta: float = 0.0, *, tolerancia: float = TOLERANCIA) -> float:
    """O p bicaudal do esquema com os efeitos deslocados por `delta` (δ = 0 é o teste do registro)."""
    n_ge, total, _ = _contagem(esq, delta, tolerancia)
    return n_ge / total


@dataclass(frozen=True)
class ResultadoPermutacao:
    """O p de permutação, com o número de unidades, de arranjos e de arranjos ao menos tão extremos, e o piso."""

    p: float
    k: int
    n_arranjos: int
    n_extremos: int
    estatistica: float
    piso: float


def _resultado(esq: Esquema, tolerancia: float) -> ResultadoPermutacao:
    n_ge, total, obs = _contagem(esq, 0.0, tolerancia)
    return ResultadoPermutacao(
        p=n_ge / total, k=esq.n_unidades, n_arranjos=total, n_extremos=n_ge, estatistica=obs, piso=esq.piso
    )


def p_permutacao(efeitos: Mapping[int, float], *, tolerancia: float = TOLERANCIA) -> ResultadoPermutacao:
    """O p de superioridade de uma bacia: permutação exata de sinal dos efeitos dos anos (registro 7.3)."""
    return _resultado(esquema_da_bacia(efeitos), tolerancia)


def p_permutacao_sintese(
    por_bacia: Mapping[str, Mapping[int, float]], *, forma: str = "principal", tolerancia: float = TOLERANCIA
) -> ResultadoPermutacao:
    """O p da síntese: o ano civil como unidade de sinal, comum às bacias (registro 7.3)."""
    return _resultado(esquema_da_sintese(por_bacia, forma=forma), tolerancia)
