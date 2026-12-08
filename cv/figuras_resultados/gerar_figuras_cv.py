#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Figuras de resultado da nova versão do Paper 1 (CV anual, Preto e Jacaré-Guaçu).

Fonte única dos números: o numeros_artigo.json do consolida_cv.py (e as CSV gravadas junto). Nenhum número é digitado
aqui. As séries (curva de permanência, hidrograma do evento) vêm dos predictions.npz das rodadas que o JSON declara
válidas, conferidos pelo SHA-256 que o consolida gravou.

Figuras (nome do arquivo; PNG a 300 dpi e PDF vetorial):
  fig_cadeia_cv        Fig. 4  ΔNSE contra a LSTM ao longo da cadeia, por bacia (pontos por ano, média e IC90 da Tab. 3)
  fig_parametros_cv    Fig. 7  parâmetros físicos aprendidos, por bacia, com o intervalo admissível e a fração no limite
  fig_fdc_cv           Fig. 5  curva de permanência por bacia (observada e algumas configurações)
  fig_serie_cv         Fig. 6  hidrograma de um evento por bacia (escolha automática, ver escolher_evento)
  fig_painel_ano_cv    SI      NSE por configuração e ano de teste (painel_por_ano.csv)
  fig_abc_cv           SI      as 5 redes do ABC (modo B) por bacia e ano, com a LSTM_Lumped e a LSTM da grade
  fig_fisica_cv        SI      física pura e Baseflow, só no Preto (série completa e curva de permanência)

Uso (de qualquer pasta; --json e --runs são obrigatórios de propósito, para nunca cair na pasta viva por omissão):
  uv run --no-project --with matplotlib --with numpy --with pandas --with h5py python gerar_figuras_cv.py ^
      --json <numeros_artigo.json> --runs <pasta das rodadas> --saida <pasta de saída>

JSON provisório (campo provisorio = true) leva a marca d'água PROVISIONAL em toda figura; JSON de teste do desenho
(campo sintetico = true, escrito só por gerar_dados_sinteticos.py) leva SYNTHETIC DATA. Configuração, ano ou dado que
falta não derruba a figura: entra na lista de pendências (impressa e gravada em pendencias_figuras.txt).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullFormatter  # noqa: E402

# ------------------------------------------------------------------------------------------------ constantes

BACIAS = ("preto", "jg")
ANOS = {"preto": (2021, 2022, 2023, 2024, 2025), "jg": (2017, 2018, 2019, 2020, 2021, 2022, 2023)}
SEMENTES_BASE = (42, 43, 44)
SEMENTES_REPOSICAO = (45, 46)
FISICA_PURA = frozenset({"Phys_DUH_SCS", "Phys_DUH_Topmodel"})
REFERENCIA = "LSTM"
MARGEM_NSE_PADRAO = 0.047           # P0, seção 7; o valor do JSON (constantes.margens.nse) prevalece
TOL_LIMITE = 0.01                   # "no limite": a 1% da largura do intervalo admissível, de qualquer borda
COBERTURA_MIN_EVENTO = 0.90         # fração mínima de horas pontuadas na janela do evento escolhido
MEIA_JANELA_PICO_H = 72             # o pico é o máximo da série pontuada em +-3 dias

TITULO_BACIA = {"preto": "Preto, Manuel Duarte (58585000)", "jg": "Jacaré-Guaçu, Gavião Peixoto (62776800)"}
CURTO_BACIA = {"preto": "Preto", "jg": "Jacaré-Guaçu"}
COR_BACIA = {"preto": "#2c7fb8", "jg": "#e08214"}

# Ordem da cadeia (a do consolida_cv.CONFIGS e da Tab. 3 do texto) e os grupos que o eixo mostra.
GRUPOS_CADEIA = (
    ("Information", ("LSTM_Lumped_CalOnly", "LSTM_Lumped_RainOnly", "LSTM_Lumped")),
    ("", ("LSTM",)),
    ("PET input", ("LSTM_PET", "LSTM_PETdist")),
    ("Routing", ("LSTM_DUH", "LSTM_DUH_Fixed")),
    ("SCS-CN", ("LSTM_DUH_SCS", "LSTM_DUH_SCS_PeOnly")),
    ("TOPMODEL", ("LSTM_DUH_Topmodel", "LSTM_DUH_Topmodel_PeOnly", "LSTM_DUH_Topmodel_PeDist",
                  "LSTM_DUH_Topmodel_Baseflow")),
    ("Physics only", ("Phys_DUH_SCS", "Phys_DUH_Topmodel")),
)
ORDEM_CADEIA = tuple(c for _, cs in GRUPOS_CADEIA for c in cs)
# Fora da escala por natureza (degraus de informação mínima e física pura): não definem os limites do eixo y da Fig. 4.
FORA_DE_ESCALA_OK = frozenset({"LSTM_Lumped_CalOnly", "LSTM_Lumped_RainOnly"}) | FISICA_PURA

# Configurações da curva de permanência e do hidrograma (a decisão de conteúdo está no LEIA-ME).
FDC_PADRAO = ("LSTM", "LSTM_DUH_SCS", "LSTM_DUH_Topmodel", "LSTM_DUH_Topmodel_PeOnly")
COR_LINHA = {
    "LSTM": "#5f5f5f",
    "LSTM_PET": "#a6761d",
    "LSTM_PETdist": "#e6ab02",
    "LSTM_DUH": "#9e9e9e",
    "LSTM_DUH_SCS": "#2e75b6",
    "LSTM_DUH_SCS_PeOnly": "#7fb3de",
    "LSTM_DUH_Topmodel": "#1b9e77",
    "LSTM_DUH_Topmodel_PeOnly": "#7b3294",
    "LSTM_DUH_Topmodel_PeDist": "#d95f02",
    "LSTM_DUH_Topmodel_Baseflow": "#66a61e",
    "Phys_DUH_SCS": "#e67e22",
    "Phys_DUH_Topmodel": "#b03a2e",
}
EST_LINHA = {"LSTM_DUH_SCS_PeOnly": (0, (4, 1.5)), "LSTM_PETdist": (0, (4, 1.5)), "LSTM_DUH_Topmodel_PeDist": (0, (4, 1.5)),
             "LSTM_DUH_Topmodel_Baseflow": (0, (4, 1.5))}

# Parâmetros físicos aprendidos: intervalo admissível e valor inicial (código do vendor, conferido em 02/12/2026):
#   lambda_scs  0,01 + 0,39 sigmoid(logit), logit inicial 0 (0,205)           models.py l. 68 e 76
#   tc_scale    0,1 + 4,9 sigmoid(.), inicial 1,0                             models.py l. 183 e 195
#   sigma       0,5 + 14,5 sigmoid(.), inicial 3,0 h                          models.py l. 184 e 203
#   topmodel_m  m_range (5, 200), m_init 30                                   topmodel_diff.py l. 52 e 55
#   topmodel_T_0  T_0_range (0,001, 0,5), T_0_init 0,02                       topmodel_diff.py l. 53 e 56
#   topmodel_sigmoid_temp  range (0,5, 50), init 5,0                          topmodel_diff.py l. 59 e 60
# O config.json das rodadas não sobrescreve nenhum desses valores.
PARAMETROS = (
    ("lambda_scs", r"$\lambda$ (SCS-CN)", 0.01, 0.40, 0.205, (0.01, 0.02, 0.05, 0.1, 0.2, 0.4),
     ("LSTM_DUH_SCS", "LSTM_DUH_SCS_PeOnly", "Phys_DUH_SCS")),
    ("tc_scale", r"$s_{tc}$ (concentration-time scale)", 0.1, 5.0, 1.0, (0.1, 0.2, 0.5, 1, 2, 5),
     ("LSTM_DUH_SCS", "LSTM_DUH_SCS_PeOnly", "LSTM_DUH_Topmodel", "LSTM_DUH_Topmodel_PeOnly", "Phys_DUH_SCS",
      "Phys_DUH_Topmodel")),
    ("sigma", r"$\sigma$ (unit-hydrograph dispersion, h)", 0.5, 15.0, 3.0, (0.5, 1, 2, 5, 10, 15),
     ("LSTM_DUH_SCS", "LSTM_DUH_SCS_PeOnly", "LSTM_DUH_Topmodel", "LSTM_DUH_Topmodel_PeOnly", "Phys_DUH_SCS",
      "Phys_DUH_Topmodel")),
    ("topmodel_m", r"TOPMODEL $m$ (mm)", 5.0, 200.0, 30.0, (5, 10, 20, 50, 100, 200),
     ("LSTM_DUH_Topmodel", "LSTM_DUH_Topmodel_PeOnly", "Phys_DUH_Topmodel")),
    ("topmodel_T_0", r"TOPMODEL $T_0$ (mm h$^{-1}$)", 0.001, 0.5, 0.02, (0.001, 0.003, 0.01, 0.03, 0.1, 0.5),
     ("LSTM_DUH_Topmodel", "LSTM_DUH_Topmodel_PeOnly", "Phys_DUH_Topmodel")),
    ("topmodel_sigmoid_temp", r"TOPMODEL $\tau$ (mm)", 0.5, 50.0, 5.0, (0.5, 1, 2, 5, 10, 20, 50),
     ("LSTM_DUH_Topmodel", "LSTM_DUH_Topmodel_PeOnly", "Phys_DUH_Topmodel")),
)

# Painel por ano e ABC
ORDEM_PAINEL = ORDEM_CADEIA + ("LSTM_L720", "LSTM_PETdist_L720", "GR4H", "ABC_lstm", "ABC_gru", "ABC_transformer",
                               "ABC_dlinear", "ABC_mlp")
ABC_REDES = (("ABC_lstm", "LSTM"), ("ABC_gru", "GRU"), ("ABC_transformer", "Transformer"), ("ABC_dlinear", "DLinear"),
             ("ABC_mlp", "MLP"))
ABC_REFERENCIAS = (("LSTM_Lumped", "LSTM_Lumped"), ("LSTM", "LSTM"))

ANO_MIN, ANO_MAX = 2017, 2025

# Figuras do texto principal desenhadas na largura de 6,0 polegadas e incluídas com \linewidth (4,79 pol. no elsarticle
# review): escala de 0,8, e nenhum texto abaixo de 7,5 pt nominais (6 pt impressos). Revisão do Astra de 07/12/2026,
# item 8 (antes: 7,2 pol. com 0,9\linewidth, escala de 0,6, e textos de 4 a 4,4 pt impressos).
LARGURA_FIG = 6.0
FS_MIN = 7.5     # anotações, frações, rótulos de categoria
FS_LEG = 8.0     # legendas e rótulos de grupo
FS_TIT = 9.0     # títulos dos painéis


def cor_ano(ano: int):
    """Cor de cada ano civil (a mesma em todas as figuras e nas duas bacias)."""
    return plt.get_cmap("viridis")(0.88 * (ano - ANO_MIN) / (ANO_MAX - ANO_MIN))


# ------------------------------------------------------------------------------------------------ utilidades


def aplicar_estilo(dpi: int) -> None:
    """Estilo Elsevier do artigo (padrao-figuras-elsevier): matplotlib, serifa, sem negrito, 300 dpi, PDF vetorial."""
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 9.5, "font.weight": "normal", "axes.labelweight": "normal", "axes.titleweight": "normal",
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "0.85", "grid.linewidth": 0.4, "axes.axisbelow": True,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5, "legend.frameon": False, "lines.linewidth": 1.0,
        "savefig.dpi": dpi, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def sha256_arquivo(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def sinal(v: float, casas: int = 2) -> str:
    if abs(v) < 0.5 * 10 ** (-casas):
        return "0"
    return f"{v:+.{casas}f}".replace("-", "\u2212")


def menos(v: float, casas: int = 2) -> str:
    if round(v, casas) == 0:
        v = 0.0
    return f"{v:.{casas}f}".replace("-", "\u2212")


def lista_curta(itens, n: int = 3) -> str:
    itens = list(itens)
    return ", ".join(itens) if len(itens) <= n else f"{len(itens)} configurações"


def faixa_de_anos(anos) -> str:
    anos = sorted(anos)
    if len(anos) > 2 and anos[-1] - anos[0] == len(anos) - 1:
        return f"{anos[0]}\u2013{anos[-1]}"
    return ", ".join(map(str, anos))


class Pend:
    """Lista de pendências (o que faltou ou é sintético), sem repetição, na ordem em que aparece."""

    def __init__(self) -> None:
        self.itens: list[tuple[str, str]] = []

    def add(self, fig: str, msg: str) -> None:
        if (fig, msg) not in self.itens:
            self.itens.append((fig, msg))


class Ctx:
    def __init__(self, saida: Path, provisorio: bool, sintetico: bool, pend: Pend, dpi: int) -> None:
        self.saida, self.provisorio, self.sintetico, self.pend, self.dpi = saida, provisorio, sintetico, pend, dpi
        self.gravadas: list[str] = []

    def salvar(self, fig, nome: str) -> None:
        """Marca d'água (dado sintético ou JSON provisório), grava PNG e PDF e fecha a figura."""
        w = fig.get_figwidth() * 72
        if self.sintetico:
            texto, cor, alfa, tam = "SYNTHETIC DATA", "#1f4e79", 0.16, 0.062 * w
        elif self.provisorio:
            texto, cor, alfa, tam = "PROVISIONAL", "#b03a2e", 0.13, 0.085 * w
        else:
            texto = None
        if texto:
            tx = fig.text(0.5, 0.5, texto, fontsize=tam, color=cor, alpha=alfa, rotation=24, ha="center", va="center",
                          fontweight="bold", zorder=1000)
            tx.set_in_layout(False)
        for ext in ("png", "pdf"):
            fig.savefig(self.saida / f"{nome}.{ext}")
        plt.close(fig)
        self.gravadas.append(nome)
        print(f"[OK] {nome}.png/.pdf")


# ------------------------------------------------------------------------------------------------ dados


class Dados:
    """O numeros_artigo.json e os índices que as figuras usam."""

    def __init__(self, json_path: Path, runs: Path, folds: dict[str, Path], pend: Pend) -> None:
        self.json_path, self.runs, self.folds, self.pend = json_path, runs, folds, pend
        self.d = json.loads(json_path.read_text(encoding="utf-8"))
        self.provisorio = bool(self.d.get("provisorio"))
        self.sintetico = bool(self.d.get("sintetico"))
        self.margem = num(self.d.get("constantes", {}).get("margens", {}).get("nse", MARGEM_NSE_PADRAO))
        if not math.isfinite(self.margem):
            self.margem = MARGEM_NSE_PADRAO
        self.rodadas = self.d.get("rodadas", [])
        self.extras = self.d.get("extras_rodadas", [])
        self.idx = {(r["bacia"], int(r["ano"]), r["nome"], r["semente"]): r for r in self.rodadas + self.extras}
        self.tab3 = {b: {lin["config"]: lin for lin in self.d.get("tab3", {}).get(b, [])} for b in BACIAS}
        self.pca = self.d.get("por_config_ano", {})
        self.grade = self.d.get("cobertura", {}).get("grade", {})
        self.bacias = [b for b in BACIAS if any(r["bacia"] == b for r in self.rodadas)]
        if not self.bacias:
            raise SystemExit("o JSON não tem rodada de nenhuma bacia")

    def ent(self, b: str, cfg: str, ano: int) -> dict | None:
        """Entrada de por_config_ano (média das sementes usadas) para a bacia, a configuração e o ano."""
        e = self.pca.get(b, {}).get(cfg, {}).get(str(ano))
        return e if e and e.get("sementes") else None

    def faltam(self, b: str, cfg: str, ano: int) -> int:
        """Sementes esperadas pela grade e sem rodada usável nesse ano (campo faltando do consolida)."""
        e = self.pca.get(b, {}).get(cfg, {}).get(str(ano))
        return len(e.get("faltando", [])) if e else 0

    def nse_ano(self, b: str, cfg: str, ano: int) -> float:
        e = self.ent(b, cfg, ano)
        if not e or not e.get("metricas"):
            return float("nan")
        return num(e["metricas"].get("nse"))

    def na_grade(self, b: str, cfg: str) -> bool:
        """A configuração faz parte da grade da bacia (JG não tem Baseflow nem física pura, por desenho)."""
        return cfg in self.grade.get(b, {}) or cfg in self.tab3.get(b, {}) or cfg in self.pca.get(b, {})


def conferir_integridade(D: Dados, painel_csv: Path | None) -> None:
    """Confere o JSON e a CSV contra o SHA-256 que o consolida gravou (numeros_artigo.sha256)."""
    arq = D.json_path.parent / "numeros_artigo.sha256"
    if not arq.exists():
        D.pend.add("geral", "numeros_artigo.sha256 não encontrado: integridade do JSON e das CSV não conferida")
        return
    reg = {}
    for lin in arq.read_text(encoding="utf-8").splitlines():
        p = lin.split()
        if len(p) >= 2:
            reg[p[-1]] = p[0]
    for p in (D.json_path, painel_csv):
        if p is None or not p.exists():
            continue
        if p.name not in reg:
            D.pend.add("geral", f"{p.name} não consta em numeros_artigo.sha256")
        elif sha256_arquivo(p) != reg[p.name]:
            D.pend.add("geral", f"{p.name} diferente do SHA-256 gravado pelo consolida (arquivo alterado depois dele)")
        else:
            print(f"[OK] SHA-256 de {p.name} igual ao do numeros_artigo.sha256")


# ------------------------------------------------------------------------------------------------ pareamento (réplica)


def _estado(r: dict | None) -> str:
    return "faltando" if r is None else r["estado"]


def _compativel(ra: dict, rb: dict) -> bool:
    ga, gb = ra.get("gpu_name"), rb.get("gpu_name")
    if ga is not None and gb is not None and ga != gb:
        return False
    return ra.get("n_horas") == rb.get("n_horas") and ra.get("n_pontuadas") == rb.get("n_pontuadas")


def parear(D: Dados, b: str, a: int, A: str, B: str) -> list[tuple[int, dict, dict]]:
    """Pares (semente, rodada A, rodada B) do ano, como o consolida_cv.Base.parear (mesma semente; troca pela 45 e a 46)."""
    ea = [s for s in SEMENTES_BASE if (b, a, A, s) in D.idx]
    eb = [s for s in SEMENTES_BASE if (b, a, B, s) in D.idx]
    usados: list[tuple[int, dict, dict]] = []
    usados_s: set[int] = set()
    for s in sorted(set(ea) & set(eb)):
        ra, rb = D.idx.get((b, a, A, s)), D.idx.get((b, a, B, s))
        sa, sb = _estado(ra), _estado(rb)
        if sa == "ok" and sb == "ok":
            if _compativel(ra, rb):
                usados.append((s, ra, rb))
                usados_s.add(s)
            continue
        if "falhou" in (sa, sb) and A not in FISICA_PURA and B not in FISICA_PURA:
            for r in SEMENTES_REPOSICAO:
                if r in usados_s:
                    continue
                ra2, rb2 = D.idx.get((b, a, A, r)), D.idx.get((b, a, B, r))
                if _estado(ra2) == "ok" and _estado(rb2) == "ok" and _compativel(ra2, rb2):
                    usados.append((r, ra2, rb2))
                    usados_s.add(r)
                    break
    usados.sort(key=lambda x: x[0])
    return usados


def efeitos_por_ano(D: Dados, b: str, cfg: str, ref: str = REFERENCIA) -> dict[int, tuple[float, list[int]]]:
    """Efeito do ano (média, nas sementes pareadas, da diferença de NSE cfg menos ref), como a Tab. 3."""
    out: dict[int, tuple[float, list[int]]] = {}
    for a in ANOS[b]:
        par = parear(D, b, a, cfg, ref)
        if not par:
            continue
        difs = np.array([ra["metricas"]["nse"] - rb["metricas"]["nse"] for _, ra, rb in par], dtype=np.float64)
        ef = float(np.mean(difs))
        if math.isfinite(ef):
            out[a] = (ef, [s for s, _, _ in par])
    return out


# ------------------------------------------------------------------------------------------------ séries (predictions.npz)


class Series:
    """Leitura dos predictions.npz das rodadas válidas do JSON, com a conferência do SHA-256 gravado pelo consolida."""

    def __init__(self, D: Dados) -> None:
        self.D = D
        self.cache: dict[str, dict | None] = {}

    def npz(self, rod: dict, fig: str) -> dict | None:
        rid = rod["id"]
        if rid in self.cache:
            return self.cache[rid]
        p = self.D.runs / rid / "predictions.npz"
        out = None
        if not p.exists():
            self.D.pend.add(fig, f"{rid}: predictions.npz não encontrado em --runs")
        elif rod.get("sha256_npz") and sha256_arquivo(p) != rod["sha256_npz"]:
            self.D.pend.add(fig, f"{rid}: predictions.npz com SHA-256 diferente do gravado no JSON (série não usada)")
        else:
            with np.load(p) as z:
                pred = np.asarray(z["pred"], dtype=np.float64).reshape(-1)
                alvo = np.asarray(z["target"], dtype=np.float64).reshape(-1)
                ts = np.asarray(z["target_ts"]).astype(np.int64).reshape(-1)
                pul = np.asarray(z["pulse_mask"]).astype(bool).reshape(-1) if "pulse_mask" in z.files else np.zeros(ts.size, bool)
            n_pont = int(((~pul) & np.isfinite(alvo)).sum())
            if rod.get("n_pontuadas") is not None and n_pont != rod["n_pontuadas"]:
                self.D.pend.add(fig, f"{rid}: {n_pont} horas pontuadas no npz contra {rod['n_pontuadas']} no JSON (série não usada)")
            else:
                out = {"pred": pred, "alvo": alvo, "ts": ts, "pulso": pul}
        self.cache[rid] = out
        return out

    def _uma_rodada_do_ano(self, b: str, a: int, fig: str) -> dict | None:
        """Qualquer rodada válida do ano (a vazão observada e a máscara são as mesmas em todas)."""
        for cfg in ("LSTM",) + ORDEM_CADEIA:
            for s in SEMENTES_BASE + SEMENTES_REPOSICAO:
                r = self.D.idx.get((b, a, cfg, s))
                if r is not None and r["estado"] == "ok":
                    z = self.npz(r, fig)
                    if z is not None:
                        return z
        return None

    def observada(self, b: str, fig: str) -> dict:
        """Série observada concatenada dos anos de teste: horas, vazão, máscara de pulsos e ano."""
        ts, q, pul, ano = [], [], [], []
        for a in ANOS[b]:
            z = self._uma_rodada_do_ano(b, a, fig)
            if z is None:
                continue
            ts.append(z["ts"]); q.append(z["alvo"]); pul.append(z["pulso"]); ano.append(np.full(z["ts"].size, a))
        if not ts:
            return {"ts": np.array([], np.int64), "q": np.array([]), "pulso": np.array([], bool), "ano": np.array([], int)}
        return {"ts": np.concatenate(ts), "q": np.concatenate(q), "pulso": np.concatenate(pul), "ano": np.concatenate(ano)}

    def conjunto(self, b: str, cfg: str, fig: str) -> dict | None:
        """Média das sementes usadas (por_config_ano) em cada ano, concatenada; hora pontuada = vazão finita e fora da máscara."""
        ts, q, sim, pul, ano, anos_ok = [], [], [], [], [], []
        for a in ANOS[b]:
            e = self.D.ent(b, cfg, a)
            if not e:
                continue
            ref, preds = None, []
            for s in e["sementes"]:
                r = self.D.idx.get((b, a, cfg, s))
                if r is None or r["estado"] != "ok":
                    continue
                z = self.npz(r, fig)
                if z is None:
                    continue
                if ref is None:
                    ref = z
                elif not (np.array_equal(z["ts"], ref["ts"]) and np.array_equal(z["pulso"], ref["pulso"])):
                    self.D.pend.add(fig, f"{b}/{a}/{cfg}: sementes com horas diferentes, semente {s} fora da média")
                    continue
                preds.append(z["pred"])
            if not preds:
                continue
            ts.append(ref["ts"]); q.append(ref["alvo"]); pul.append(ref["pulso"]); ano.append(np.full(ref["ts"].size, a))
            sim.append(np.mean(np.stack(preds), axis=0))
            anos_ok.append(a)
        if not ts:
            return None
        out = {"ts": np.concatenate(ts), "q": np.concatenate(q), "sim": np.concatenate(sim),
               "pulso": np.concatenate(pul), "ano": np.concatenate(ano), "anos": anos_ok}
        out["pont"] = (~out["pulso"]) & np.isfinite(out["q"]) & np.isfinite(out["sim"])
        return out


def anos_faltando(D: Dados, fig: str, configs: tuple[str, ...], bacias: tuple[str, ...] | None = None) -> None:
    """Pendências por bacia, agrupadas: anos de teste sem dado e sementes faltando nas configurações pedidas."""
    for b in (bacias or D.bacias):
        sem_ano: dict[tuple, list[str]] = {}
        sem_semente: dict[str, int] = {}
        for cfg in configs:
            if not D.na_grade(b, cfg):
                continue
            falta = tuple(a for a in ANOS[b] if D.ent(b, cfg, a) is None)
            if falta:
                sem_ano.setdefault(falta, []).append(cfg)
            # semente faltando só conta onde o ano tem alguma semente; ano sem nenhuma já saiu em "sem dado nos anos"
            n_cel = sum(D.faltam(b, cfg, a) > 0 and D.ent(b, cfg, a) is not None for a in ANOS[b])
            if n_cel:
                sem_semente[cfg] = n_cel
        for falta, cfgs in sem_ano.items():
            D.pend.add(fig, f"{CURTO_BACIA[b]}: sem dado nos anos {faixa_de_anos(falta)} em {lista_curta(cfgs)}")
        if sem_semente:
            D.pend.add(fig, f"{CURTO_BACIA[b]}: semente faltando em {sum(sem_semente.values())} célula(s) configuração x ano "
                            f"({lista_curta(sem_semente)})")


# ------------------------------------------------------------------------------------------------ Fig. 4: cadeia


def info_cadeia(D: Dados, b: str, fig: str) -> dict[str, dict]:
    """Por configuração: pontos por ano (média das sementes), média dos anos e IC90 da Tab. 3 (do JSON)."""
    info: dict[str, dict] = {}
    ilimitado: list[str] = []
    menos_pares: list[str] = []
    reposicao: list[str] = []
    sem_linha: list[str] = []
    for cfg in ORDEM_CADEIA:
        if cfg == REFERENCIA:
            continue
        lin = D.tab3[b].get(cfg)
        esperada = D.na_grade(b, cfg)
        if lin is None or "delta_nse_lstm" not in lin:
            info[cfg] = {"estado": "pendente" if esperada else "fora_da_grade", "anos": {}}
            if esperada:
                sem_linha.append(cfg)
            continue
        ef = efeitos_por_ano(D, b, cfg)
        delta = num(lin["delta_nse_lstm"])
        if ef and math.isfinite(delta):
            media_mia = float(np.mean([v for v, _ in ef.values()]))
            if abs(media_mia - delta) > 1e-9:
                D.pend.add(fig, f"{CURTO_BACIA[b]}: {cfg}: média dos efeitos por ano ({media_mia:.6f}) difere do delta da "
                                f"Tab. 3 ({delta:.6f}); verificar o pareamento")
            if lin.get("anos") and sorted(ef) != sorted(int(a) for a in lin["anos"]):
                D.pend.add(fig, f"{CURTO_BACIA[b]}: {cfg}: anos com efeito ({faixa_de_anos(ef)}) diferem dos anos da Tab. 3")
            for a, (_, ss) in ef.items():
                e = D.ent(b, cfg, a)
                if any(s in SEMENTES_REPOSICAO for s in ss):
                    reposicao.append(f"{cfg} {a} (sementes {', '.join(map(str, ss))})")
                elif e and set(ss) != set(e["sementes"]):
                    menos_pares.append(f"{cfg} {a} (par {', '.join(map(str, ss))}; configuração {', '.join(map(str, e['sementes']))})")
        lo, hi = num(lin.get("ic90_inferior")), num(lin.get("ic90_superior"))
        if "erro_ic90" in lin:
            D.pend.add(fig, f"{CURTO_BACIA[b]}: {cfg}: IC90 não calculado pelo consolida ({lin['erro_ic90']})")
        if not (math.isfinite(lo) and math.isfinite(hi)):
            ilimitado.append(cfg)
        info[cfg] = {"estado": "ok", "anos": ef, "delta": delta, "lo": lo, "hi": hi, "k": lin.get("k_delta"),
                     "fav": lin.get("anos_favoraveis")}
    if sem_linha:
        D.pend.add(fig, f"{CURTO_BACIA[b]}: sem linha com delta na Tab. 3 do JSON em {lista_curta(sem_linha)}")
    if ilimitado:
        D.pend.add(fig, f"{CURTO_BACIA[b]}: IC90 ilimitado (poucos anos de teste para a permutação) em {lista_curta(ilimitado)}; "
                        "desenhado com seta no limite do eixo")
    if menos_pares:
        D.pend.add(fig, f"{CURTO_BACIA[b]}: ponto com menos sementes pareadas que as da configuração (par recusado ou semente "
                        f"sem par): {lista_curta(menos_pares)}")
    if reposicao:
        D.pend.add(fig, f"{CURTO_BACIA[b]}: semente de reposição (45 ou 46) nos dois braços do par: {lista_curta(reposicao)}")
    return info


def limites_y(vals: list[float], margem: float) -> tuple[float, float]:
    """Limites do eixo y da Fig. 4: cabem os valores relevantes (cortados em +-0,45) e as linhas da margem, em passos de 0,05."""
    v = [x for x in vals if math.isfinite(x)]
    lo = min(v + [-2.4 * margem]) if v else -0.2
    hi = max(v + [2.4 * margem]) if v else 0.2
    lo, hi = max(lo, -0.45), min(hi, 0.45)
    pad = 0.06 * (hi - lo)
    lo, hi = math.floor((lo - pad) / 0.05) * 0.05, math.ceil((hi + pad) / 0.05) * 0.05
    return round(lo, 2), round(hi, 2)


def _ponto_no_eixo(y: float, lo: float, hi: float) -> tuple[float, int]:
    """Posição desenhável e flag de fora da escala (-1 abaixo, +1 acima, 0 dentro)."""
    span = hi - lo
    if y < lo:
        return lo + 0.018 * span, -1
    if y > hi:
        return hi - 0.018 * span, 1
    return y, 0


def desenhar_config(ax, x0: float, i: dict, lo: float, hi: float) -> None:
    anos = sorted(i["anos"])
    k = len(anos)
    offs = np.linspace(-0.43, 0.06, k) if k > 1 else np.array([-0.18])
    for a, dx in zip(anos, offs):
        y, fl = _ponto_no_eixo(i["anos"][a][0], lo, hi)
        ax.scatter([x0 + dx], [y], s=7, color=cor_ano(a), edgecolor="0.2", linewidth=0.2, zorder=3,
                   marker="v" if fl < 0 else "^" if fl > 0 else "o", clip_on=False)
    xs = x0 + 0.31
    m = i["delta"]
    if not math.isfinite(m):
        return
    ym, fm = _ponto_no_eixo(m, lo, hi)
    il, ih = i["lo"], i["hi"]
    span = hi - lo
    # intervalo: linha com travessões nas pontas; ponta ilimitada ou fora do eixo termina em seta no limite do eixo
    for ext, sgn in ((il, -1), (ih, 1)):
        ilim = not math.isfinite(ext)                 # ponta ilimitada: traço cinza com seta (nenhum limite calculável)
        cortado = ilim or (ext < lo if sgn < 0 else ext > hi)
        cor = "0.55" if ilim else "k"
        if cortado:
            yy = lo + 0.018 * span if sgn < 0 else hi - 0.018 * span
            ax.plot([xs], [yy], marker="v" if sgn < 0 else "^", color=cor, ms=3.2, zorder=4, clip_on=False, ls="")
        else:
            yy = ext
            ax.plot([xs - 0.07, xs + 0.07], [yy, yy], color="k", lw=0.9, zorder=4, solid_capstyle="butt")
        ax.plot([xs, xs], [ym, yy], color=cor, lw=0.9, zorder=4, solid_capstyle="butt")
    if fm == 0:
        ax.plot([xs], [ym], marker="D", color="k", ms=4.0, zorder=5, ls="", clip_on=False)
    else:
        ax.plot([xs], [ym], marker="v" if fm < 0 else "^", color="k", ms=5, zorder=5, ls="", clip_on=False)
        ax.annotate(menos(m), (xs, ym), xytext=(0, 5 if fm < 0 else -5), textcoords="offset points", ha="center",
                    va="bottom" if fm < 0 else "top", fontsize=FS_MIN, color="0.1", zorder=6,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))


def fig_cadeia(D: Dados, ctx: Ctx) -> None:
    fig_id = "fig_cadeia_cv"
    bs = D.bacias
    info = {b: info_cadeia(D, b, fig_id) for b in bs}
    anos_faltando(D, fig_id, tuple(c for c in ORDEM_CADEIA if c != REFERENCIA))
    for b in bs:
        if all(v["estado"] != "ok" for v in info[b].values()):
            D.pend.add(fig_id, f"{CURTO_BACIA[b]}: nenhuma configuração com delta na Tab. 3; painel vazio")
    vals: list[float] = []
    for b in bs:
        for cfg, i in info[b].items():
            if i["estado"] != "ok" or cfg in FORA_DE_ESCALA_OK:
                continue
            vals += [v for v, _ in i["anos"].values()]
            vals += [x for x in (i["delta"], i["lo"], i["hi"]) if math.isfinite(x)]
    lo, hi = limites_y(vals, D.margem)
    n = len(bs)
    topo = 1.35                                   # polegadas acima do primeiro painel: duas legendas, título e rótulos dos grupos
    base = 1.55                                   # polegadas abaixo do último painel: rótulos de 45 graus
    alt = 2.45 * n + base + topo
    fig, axes = plt.subplots(n, 1, sharex=True, sharey=True, figsize=(LARGURA_FIG, alt))
    axes = np.atleast_1d(axes)
    slot = {c: j for j, c in enumerate(ORDEM_CADEIA)}
    for p, (ax, b, letra) in enumerate(zip(axes, bs, "ab")):
        j0 = 0
        for g, (nome, cs) in enumerate(GRUPOS_CADEIA):
            if g % 2 == 1:
                ax.axvspan(j0 - 0.5, j0 + len(cs) - 0.5, color="0.955", lw=0, zorder=0)
            if p == 0 and nome:
                xm = j0 + (len(cs) - 1) / 2
                ax.plot([j0 - 0.42, j0 + len(cs) - 0.58], [1.012, 1.012], transform=ax.get_xaxis_transform(),
                        color="0.45", lw=0.7, clip_on=False)
                ax.text(xm, 1.03, nome, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=FS_LEG,
                        color="0.25", style="italic")
            j0 += len(cs)
        m = D.margem
        ax.axhspan(-m, m, color="#cfe5d3", alpha=0.65, lw=0, zorder=0.5)
        for yy in (-m, m):
            ax.axhline(yy, color="0.35", lw=0.7, ls=(0, (4, 2)), zorder=1.2)
        ax.axhline(0, color="0.15", lw=0.8, zorder=1.3)
        for cfg in ORDEM_CADEIA:
            x0 = slot[cfg]
            if cfg == REFERENCIA:
                ax.plot([x0 - 0.38, x0 + 0.38], [0, 0], color="k", lw=2.2, solid_capstyle="butt", zorder=4)
                continue
            i = info[b][cfg]
            if i["estado"] == "ok" and i["anos"]:
                desenhar_config(ax, x0, i, lo, hi)
            elif i["estado"] == "fora_da_grade":
                ax.text(x0, 0.0, "not run", rotation=90, ha="center", va="center", fontsize=FS_MIN, color="0.5")
            else:
                ax.text(x0, 0.0, "pending", rotation=90, ha="center", va="center", fontsize=FS_MIN, color="#b03a2e",
                        alpha=0.8)
        ax.set_xlim(-0.6, len(ORDEM_CADEIA) - 0.4)
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(MultipleLocator(0.05 if hi - lo <= 0.6 else 0.1))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: sinal(v, 2)))
        ax.set_ylabel(r"$\Delta$NSE against LSTM")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"({letra}) {TITULO_BACIA[b]}", loc="left", fontsize=FS_TIT, pad=21 if p == 0 else 4)
    axes[-1].set_xticks(range(len(ORDEM_CADEIA)))
    axes[-1].set_xticklabels(ORDEM_CADEIA, rotation=45, ha="right", rotation_mode="anchor", fontsize=FS_LEG)
    for lab in axes[-1].get_xticklabels():
        if lab.get_text() == REFERENCIA:
            lab.set_fontweight("bold")
    anos_leg = sorted({a for b in bs for a in ANOS[b]})
    h_anos = [Line2D([], [], marker="o", ls="", ms=3.6, color=cor_ano(a), markeredgecolor="0.2", markeredgewidth=0.2,
                     label=str(a)) for a in anos_leg]
    h_marcas = [Line2D([0], [0], color="k", lw=0.9, marker="D", ms=4, label="mean of the test years and 90% interval"),
                Patch(facecolor="#cfe5d3", edgecolor="0.35", linestyle=(0, (4, 2)),
                      label=f"equivalence margin (\u00b1{D.margem:g})")]
    fig.subplots_adjust(left=0.105, right=0.99, top=1 - topo / alt, bottom=base / alt, hspace=0.32)
    fig.legend(handles=h_anos, loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=len(h_anos), fontsize=FS_LEG,
               columnspacing=0.9, handletextpad=0.15, title="Test year of each point", title_fontsize=FS_LEG)
    fig.legend(handles=h_marcas, loc="upper center", bbox_to_anchor=(0.55, 1 - 0.53 / alt), ncol=2, fontsize=FS_LEG,
               columnspacing=1.4, handletextpad=0.5)
    ctx.salvar(fig, fig_id)


# ------------------------------------------------------------------------------------------------ Fig. 7: parâmetros


def valores_parametro(D: Dados, b: str, cfg: str, chave: str) -> list[float]:
    """Valor aprendido em cada rodada ok da configuração na bacia (o mesmo conjunto do resumo do consolida)."""
    out = []
    for r in D.rodadas:
        if r["bacia"] != b or r["nome"] != cfg or r["estado"] != "ok" or not isinstance(r.get("learned_params"), dict):
            continue
        v = num(r["learned_params"].get(chave))
        if math.isfinite(v):
            out.append(v)
    return out


def fig_parametros(D: Dados, ctx: Ctx) -> None:
    fig_id = "fig_parametros_cv"
    linhas = []
    sem_param: dict[tuple[str, str], list[str]] = {}
    fig, axes = plt.subplots(2, 3, figsize=(LARGURA_FIG, 6.3))
    res = D.d.get("parametros_aprendidos", {}).get("resumo_por_bacia_e_config", {})
    for ip, (ax, (chave, rot, lo, hi, ini, ticks, cfgs)) in enumerate(zip(axes.flat, PARAMETROS)):
        cats = []
        for cfg in cfgs:
            tem = {b: valores_parametro(D, b, cfg, chave) for b in D.bacias}
            if any(tem.values()):
                cats.append((cfg, tem))
            else:
                for b in D.bacias:
                    if D.na_grade(b, cfg):
                        sem_param.setdefault((b, chave), []).append(cfg)
        rot_topo: list[tuple[float, str]] = []   # frações no limite superior, postas depois (vizinhas se afastam)
        for ic, (cfg, tem) in enumerate(cats):
            so_uma = sum(bool(tem[b]) for b in D.bacias) == 1   # física pura: só o Preto; fica no centro da categoria
            for ib, b in enumerate(D.bacias):
                v = np.array(tem[b], dtype=np.float64)
                if not v.size:
                    continue
                xc = ic if so_uma else ic + (-0.18 if ib == 0 else 0.18)
                rank = np.argsort(np.argsort(v))
                jit = (((rank * 0.6180339887) % 1.0) - 0.5) * 0.20 if v.size > 1 else np.zeros(1)
                ax.scatter(xc + jit, v, s=6, color=COR_BACIA[b], alpha=0.75, edgecolor="none", zorder=3)
                ax.plot([xc - 0.13, xc + 0.13], [np.median(v)] * 2, color="k", lw=1.2, zorder=4, solid_capstyle="butt")
                if v.size > 1:
                    ax.plot([xc, xc], [v.min(), v.max()], color="0.25", lw=0.6, zorder=2)
                u = (v - lo) / (hi - lo)
                n_inf, n_sup = int((u <= TOL_LIMITE).sum()), int((u >= 1 - TOL_LIMITE).sum())
                linhas.append({"bacia": b, "config": cfg, "parametro": chave, "n": int(v.size),
                               "mediana": float(np.median(v)), "minimo": float(v.min()), "maximo": float(v.max()),
                               "n_limite_inferior": n_inf, "n_limite_superior": n_sup,
                               "fracao_no_limite": (n_inf + n_sup) / v.size, "limite_inferior": lo, "limite_superior": hi,
                               "valor_inicial": ini, "tolerancia": TOL_LIMITE})
                # fração no limite: na faixa de folga acima do limite superior e abaixo do inferior (dentro do eixo)
                # rótulo de baixo: o do Preto logo acima do limite inferior (dentro do eixo, onde não há dado) e o da JG
                # logo abaixo dele (na folga), para os grupos vizinhos não se tocarem
                if n_sup:
                    rot_topo.append((xc, f"{n_sup}/{v.size}"))
                if n_inf:
                    ax.annotate(f"{n_inf}/{v.size}", (xc, lo), xytext=(0, 1.5 if ib == 0 else -1.5), textcoords="offset points",
                                ha="center", va="bottom" if ib == 0 else "top", fontsize=FS_MIN, color="#b03a2e")
                ent = res.get(b, {}).get(cfg, {}).get(chave)
                if ent is not None and (ent.get("n") != v.size or not np.isclose(ent.get("mediana", np.nan), np.median(v), rtol=1e-9)):
                    D.pend.add(fig_id, f"{CURTO_BACIA[b]}: {cfg} {chave}: {v.size} rodadas e mediana {np.median(v):.6g} aqui contra "
                                       f"{ent.get('n')} e {ent.get('mediana')} no resumo do JSON")
        rot_topo.sort()
        for k, (xc, txt) in enumerate(rot_topo):
            viz_esq = k > 0 and xc - rot_topo[k - 1][0] <= 1.0
            viz_dir = k + 1 < len(rot_topo) and rot_topo[k + 1][0] - xc <= 1.0
            ha, dx = ("right", 0.12) if viz_dir and not viz_esq else ("left", -0.12) if viz_esq else ("center", 0.0)
            ax.annotate(txt, (xc + dx, hi), xytext=(0, 1.5), textcoords="offset points", ha=ha, va="bottom",
                        fontsize=FS_MIN, color="#b03a2e")
        ax.axhline(ini, color="#b03a2e", lw=0.8, ls=(0, (4, 2)), zorder=2)
        ax.text(1.02, ini, f"{ini:g}", transform=ax.get_yaxis_transform(), color="#b03a2e", fontsize=FS_MIN, va="center",
                ha="left", clip_on=False)
        ax.set_yscale("log")
        folga = (hi / lo) ** 0.09                  # faixa de folga fora do intervalo admissível (cabe o k/n de quem está no limite)
        ax.set_ylim(lo / folga, hi * folga)
        for yl in (lo, hi):
            ax.axhline(yl, color="0.55", lw=0.5, ls=(0, (1, 2)), zorder=1.5)
        ax.yaxis.set_major_locator(FixedLocator(list(ticks)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(-0.6, max(len(cats), 1) - 0.4)
        ax.set_xticks(range(len(cats)))
        # nomes sem o prefixo LSTM_DUH_ dos híbridos roteados, como na Tab. 4 (a legenda do texto avisa)
        ax.set_xticklabels([c.removeprefix("LSTM_DUH_") for c, _ in cats], rotation=45, ha="right",
                           rotation_mode="anchor", fontsize=FS_MIN)
        ax.grid(axis="x", visible=False)
        tit = rot.replace(" (", "\n(", 1) if chave in ("tc_scale", "sigma") else rot   # títulos longos em duas linhas
        ax.set_title(f"({'abcdef'[ip]}) {tit}", loc="left", fontsize=FS_LEG, pad=3)
    h = [Line2D([], [], marker="o", ls="", ms=3.5, color=COR_BACIA[b], alpha=0.85, label=CURTO_BACIA[b]) for b in D.bacias]
    h += [Line2D([0], [0], color="k", lw=1.2, label="median"), Line2D([0], [0], color="0.25", lw=0.6, label="range"),
          Line2D([0], [0], color="0.55", lw=0.6, ls=(0, (1, 2)), label="interval limits"),
          Line2D([0], [0], color="#b03a2e", lw=0.8, ls=(0, (4, 2)), label="initial value (red, right)")]
    fig.subplots_adjust(left=0.10, right=0.95, top=0.885, bottom=0.14, hspace=0.80, wspace=0.50)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.52, 1.0), ncol=3, fontsize=FS_LEG, columnspacing=1.3,
               handletextpad=0.4)
    for (b, chave), cs in sem_param.items():
        D.pend.add(fig_id, f"{CURTO_BACIA[b]}: sem {chave} aprendido no JSON em {lista_curta(cs)}")
    if linhas:
        pd.DataFrame(linhas).to_csv(ctx.saida / "fig_parametros_cv_limites.csv", index=False, encoding="utf-8")
    n_lim = sum(x["n_limite_inferior"] + x["n_limite_superior"] for x in linhas)
    n_tot = sum(x["n"] for x in linhas)
    print(f"[parametros] {n_lim} de {n_tot} valores a menos de {TOL_LIMITE:.0%} da largura do intervalo de uma borda")
    com_parametro = {c for *_, cs in PARAMETROS for c in cs}
    anos_faltando(D, fig_id, tuple(c for c in ORDEM_CADEIA if c in com_parametro))
    ctx.salvar(fig, fig_id)


# ------------------------------------------------------------------------------------------------ Fig. 5: curva de permanência


def _fdc(x: np.ndarray, n_max: int = 3000) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(x[np.isfinite(x)])[::-1]
    p = np.arange(1, x.size + 1) / (x.size + 1) * 100.0
    if x.size > n_max:
        ii = np.unique(np.concatenate([np.linspace(0, x.size - 1, n_max).astype(int), [0, x.size - 1]]))
        return p[ii], x[ii]
    return p, x


def _ticks_log(ax, lo: float, hi: float) -> None:
    t = [m * 10.0 ** e for e in range(-2, 5) for m in (1, 2, 3, 5, 7) if lo <= m * 10.0 ** e <= hi]
    ax.set_yscale("log", nonpositive="clip")
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(FixedLocator(t))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _legenda_linhas(configs, extra=()):
    h = [Line2D([0], [0], color="k", lw=1.6, label="Observed")]
    for c in configs:
        h.append(Line2D([0], [0], color=COR_LINHA.get(c, "0.4"), lw=1.2, ls=EST_LINHA.get(c, "-"), label=c))
    h += list(extra)
    return h


def _legenda_topo(fig, handles, y: float = 1.0, ncol: int | None = None) -> None:
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, y), ncol=ncol or min(len(handles), 3),
               fontsize=FS_LEG, columnspacing=1.2, handletextpad=0.5)


def fig_fdc(D: Dados, S: Series, ctx: Ctx, configs: tuple[str, ...]) -> None:
    fig_id = "fig_fdc_cv"
    bs = D.bacias
    fig, axes = plt.subplots(1, len(bs), figsize=(LARGURA_FIG, 3.6))
    axes = np.atleast_1d(axes)
    for ax, b, letra in zip(axes, bs, "ab"):
        obs = S.observada(b, fig_id)
        pont = (~obs["pulso"]) & np.isfinite(obs["q"])
        series = {c: S.conjunto(b, c, fig_id) for c in configs}
        if not pont.any():
            D.pend.add(fig_id, f"{CURTO_BACIA[b]}: sem série observada; painel vazio")
            continue
        for c in configs:
            if series[c] is None:
                D.pend.add(fig_id, f"{CURTO_BACIA[b]}: {c} sem série; fora da curva")
        anos_ref = [a for a in ANOS[b] if (obs["ano"] == a).any()]
        for c in configs:
            s = series[c]
            if s is None:
                continue
            faltam = [a for a in anos_ref if a not in s["anos"]]
            if faltam:
                D.pend.add(fig_id, f"{CURTO_BACIA[b]}: {c} sem os anos {faixa_de_anos(faltam)}; curva só com {faixa_de_anos(s['anos'])}")
        base = next((series[c] for c in configs if series[c] is not None), None)
        qo = base["q"][base["pont"]] if base is not None else obs["q"][pont]
        p, x = _fdc(qo)
        ax.plot(p, x, color="k", lw=1.7, zorder=6)
        lo_q, hi_q = float(np.nanmin(qo)), float(np.nanmax(qo))
        for c in configs:
            s = series[c]
            if s is None:
                continue
            p, x = _fdc(s["sim"][s["pont"]])
            ax.plot(p, x, color=COR_LINHA.get(c, "0.4"), lw=1.15, ls=EST_LINHA.get(c, "-"), zorder=4)
        ax.axvspan(70, 100, color="0.93", zorder=0)
        # faixa das 30% menores vazões da série reunida (o FLV tabelado é calculado por semente e ano; Astra, 07/12, item 10)
        ax.text(85, 0.0, "lowest 30%", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=FS_MIN,
                color="0.4")
        _ticks_log(ax, 0.75 * lo_q, 1.35 * hi_q)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Exceedance probability (%)")
        ax.set_ylabel(r"Discharge (m$^3$ s$^{-1}$)")
        ax.grid(axis="both", which="both", color="0.9", lw=0.3)
        ax.set_title(f"({letra}) {TITULO_BACIA[b]}", loc="left", fontsize=FS_TIT, pad=3)
    anos_faltando(D, fig_id, configs)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.80, bottom=0.15, wspace=0.32)
    _legenda_topo(fig, _legenda_linhas(configs))
    ctx.salvar(fig, fig_id)


# ------------------------------------------------------------------------------------------------ Fig. 6: hidrograma do evento


def escolher_evento(obs: dict, janela_dias: int, cob_min: float = COBERTURA_MIN_EVENTO) -> dict | None:
    """Regra automática do evento (documentada no LEIA-ME): o maior pico observado da série de teste concatenada.

    Pico = hora pontuada cuja vazão é o máximo da série pontuada em +-3 dias, dentro do ano civil do teste. Entre os picos,
    em ordem decrescente de vazão, vale o primeiro cuja janela de +-janela_dias (cortada no ano) tem pelo menos cob_min das
    horas pontuadas (evita centrar o gráfico num buraco de dados). Se nenhum cumprir, vale o maior pico, com aviso."""
    pont = (~obs["pulso"]) & np.isfinite(obs["q"])
    if not pont.any():
        return None
    cands = []
    for ano in sorted(set(int(a) for a in np.unique(obs["ano"]))):
        m = obs["ano"] == ano
        ini_a = int(np.datetime64(f"{ano:04d}-01-01T00", "s").astype(np.int64))
        fim_a = int(np.datetime64(f"{ano + 1:04d}-01-01T00", "s").astype(np.int64)) - 3600
        n = (fim_a - ini_a) // 3600 + 1
        idx = ((obs["ts"][m] - ini_a) // 3600).astype(np.int64)
        dentro = (idx >= 0) & (idx < n)
        dens = np.full(n, np.nan)
        dens[idx[dentro]] = np.where(pont[m][dentro], obs["q"][m][dentro], np.nan)
        score = np.isfinite(dens)
        rm = pd.Series(dens).rolling(2 * MEIA_JANELA_PICO_H + 1, center=True, min_periods=1).max().to_numpy()
        cs = np.concatenate([[0], np.cumsum(score)])
        w = janela_dias * 24
        for i in (int(k) for k in np.flatnonzero(score & (dens >= rm))):
            a0, a1 = max(0, i - w), min(n - 1, i + w)
            cands.append({"q_pico": float(dens[i]), "ano": ano, "t_pico": ini_a + i * 3600, "ini": ini_a + a0 * 3600,
                          "fim": ini_a + a1 * 3600, "cobertura": float((cs[a1 + 1] - cs[a0]) / (a1 - a0 + 1))})
    if not cands:
        return None
    cands.sort(key=lambda c: -c["q_pico"])
    for k, c in enumerate(cands):
        if c["cobertura"] >= cob_min:
            return {**c, "janela_dias": janela_dias, "pulado": k}
    return {**cands[0], "janela_dias": janela_dias, "pulado": 0, "sem_janela_completa": True}


def _densa(ts: np.ndarray, v: np.ndarray, ini: int, fim: int) -> np.ndarray:
    """Série na grade horária contínua [ini, fim]; hora sem dado vira NaN (a linha abre um vazio)."""
    n = (fim - ini) // 3600 + 1
    out = np.full(n, np.nan)
    ok = (ts >= ini) & (ts <= fim)
    out[((ts[ok] - ini) // 3600).astype(int)] = v[ok]
    return out


def chuva_horaria(D: Dados, b: str, ano: int, ini: int, fim: int, fig: str) -> np.ndarray | None:
    """Chuva média areal horária (mm/h, média ponderada pela área das unidades) do h5 do fold do ano do pico."""
    pasta = D.folds.get(b)
    arq = None if pasta is None else Path(pasta) / f"fold_{ano}.h5"
    if arq is None or not arq.exists():
        D.pend.add(fig, f"{CURTO_BACIA[b]}: h5 do fold {ano} não encontrado; hietograma omitido")
        return None
    import h5py
    with h5py.File(arq, "r") as f:
        ts = np.asarray(f["test/timestamps"][:]).astype(np.int64)
        area = np.asarray(f["ottobacia/area_km2"][:], dtype=np.float64)
        i0, i1 = int(np.searchsorted(ts, ini)), int(np.searchsorted(ts, fim, side="right"))
        P = np.asarray(f["test/precipitation"][i0:i1], dtype=np.float64)
    w = area / area.sum()
    fin = np.isfinite(P)
    soma = np.where(fin, P, 0.0) @ w
    den = fin.astype(np.float64) @ w
    ch = np.where(den > 0, soma / np.where(den > 0, den, 1.0), np.nan)
    return _densa(ts[i0:i1], ch, ini, fim)


def fig_serie(D: Dados, S: Series, ctx: Ctx, configs: tuple[str, ...], janela_dias: int) -> None:
    fig_id = "fig_serie_cv"
    bs = D.bacias
    fig = plt.figure(figsize=(LARGURA_FIG, 4.1))
    gs = fig.add_gridspec(2, len(bs), height_ratios=[1.0, 3.2], hspace=0.07, wspace=0.36, left=0.10, right=0.99,
                          top=0.835, bottom=0.16)
    selecao = {}
    for ib, (b, letra) in enumerate(zip(bs, "ab")):
        axr, axq = fig.add_subplot(gs[0, ib]), fig.add_subplot(gs[1, ib])
        obs = S.observada(b, fig_id)
        ev = escolher_evento(obs, janela_dias)
        if ev is None:
            D.pend.add(fig_id, f"{CURTO_BACIA[b]}: sem série observada; painel vazio")
            axr.set_visible(False)
            axq.set_visible(False)
            continue
        if ev.get("sem_janela_completa"):
            D.pend.add(fig_id, f"{CURTO_BACIA[b]}: nenhum pico com janela de {COBERTURA_MIN_EVENTO:.0%} de horas pontuadas; "
                               f"vale o maior pico (cobertura {ev['cobertura']:.0%})")
        ini, fim = ev["ini"], ev["fim"]
        grade_t = np.arange(ini, fim + 1, 3600).astype("datetime64[s]")
        pulso = _densa(obs["ts"], obs["pulso"].astype(float), ini, fim) > 0
        q = _densa(obs["ts"], np.where(obs["pulso"], np.nan, obs["q"]), ini, fim)
        axq.plot(grade_t, q, color="k", lw=1.5, zorder=6)
        qmax = float(np.nanmax(q))
        for c in configs:
            s = S.conjunto(b, c, fig_id)
            if s is None or ev["ano"] not in s["anos"]:
                D.pend.add(fig_id, f"{CURTO_BACIA[b]}: {c} sem série em {ev['ano']} (ano do pico); fora do hidrograma")
                continue
            m = s["ano"] == ev["ano"]
            sim = _densa(s["ts"][m], np.where(s["pont"][m], s["sim"][m], np.nan), ini, fim)
            if np.isfinite(sim).any():
                qmax = max(qmax, float(np.nanmax(sim)))
            axq.plot(grade_t, sim, color=COR_LINHA.get(c, "0.4"), lw=1.0, ls=EST_LINHA.get(c, "-"), zorder=4)
        if pulso.any():
            axq.vlines(grade_t[pulso], 0, 0.05 * qmax, color="#e08214", lw=0.9, zorder=3)
        axq.set_ylim(0, 1.13 * qmax)                  # folga em cima para o rótulo do pico, acima da curva
        axq.set_ylabel(r"Discharge (m$^3$ s$^{-1}$)")
        axq.set_xlim(grade_t[0], grade_t[-1])
        axq.xaxis.set_major_locator(mdates.DayLocator(interval=5))
        axq.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        axq.set_xlabel(f"Date in {ev['ano']} (UTC)")
        axq.grid(axis="both", color="0.9", lw=0.3)
        ch = chuva_horaria(D, b, ev["ano"], ini, fim, fig_id)
        if ch is not None and np.isfinite(ch).any():
            axr.bar(grade_t, np.nan_to_num(ch), width=1 / 24, color="#3A6EA5", lw=0, align="edge")
            axr.set_ylim(1.15 * float(np.nanmax(ch)), 0)
            axr.set_ylabel(r"Rain (mm h$^{-1}$)", fontsize=FS_LEG)
        else:
            axr.set_ylim(1, 0)
            axr.set_yticks([])
            axr.text(0.5, 0.5, "rain not available", transform=axr.transAxes, ha="center", va="center", fontsize=FS_MIN,
                     color="0.5")
        axr.set_xlim(grade_t[0], grade_t[-1])
        axr.tick_params(labelbottom=False)
        axr.grid(axis="y", color="0.9", lw=0.3)
        axr.set_title(f"({letra}) {TITULO_BACIA[b]}", loc="left", fontsize=FS_TIT, pad=3)
        t_pico = np.datetime64(ev["t_pico"], "s")
        no_inicio = (t_pico - grade_t[0]) < 0.2 * (grade_t[-1] - grade_t[0])
        axq.annotate(f"peak {ev['q_pico']:.0f}", (t_pico, ev["q_pico"]), xytext=(-1 if no_inicio else 0, 5),
                     textcoords="offset points", fontsize=FS_MIN, color="0.2", va="bottom",
                     ha="left" if no_inicio else "center")
        selecao[b] = {"t_pico_utc": str(t_pico), "ano": ev["ano"], "q_pico_m3s": ev["q_pico"],
                      "janela_utc": [str(np.datetime64(ini, "s")), str(np.datetime64(fim, "s"))],
                      "cobertura_da_janela": ev["cobertura"], "picos_maiores_pulados_por_buraco": ev["pulado"],
                      "regra": f"maior vazao horaria observada, entre as horas pontuadas da serie de teste concatenada, que e o "
                               f"maximo em +-{MEIA_JANELA_PICO_H // 24} dias e cuja janela de +-{janela_dias} dias (cortada no ano) "
                               f"tem pelo menos {COBERTURA_MIN_EVENTO:.0%} de horas pontuadas",
                      "horas_de_pulso_na_janela": int(pulso.sum())}
        print(f"[serie] {b}: pico {ev['q_pico']:.1f} m3/s em {t_pico} (ano {ev['ano']}); janela {np.datetime64(ini, 's')} a "
              f"{np.datetime64(fim, 's')}; cobertura {ev['cobertura']:.0%}; picos maiores pulados: {ev['pulado']}")
    anos_faltando(D, fig_id, configs)
    extra = [Line2D([0], [0], color="#e08214", lw=0.9, label="pulse hours (not scored)")] \
        if any(v["horas_de_pulso_na_janela"] for v in selecao.values()) else []
    _legenda_topo(fig, _legenda_linhas(configs, extra), ncol=3)
    if selecao:
        (ctx.saida / "selecao_eventos.json").write_text(json.dumps(selecao, ensure_ascii=False, indent=1), encoding="utf-8")
    ctx.salvar(fig, fig_id)


# ------------------------------------------------------------------------------------------------ SI: painel por ano


def fig_painel_ano(D: Dados, ctx: Ctx, csv: Path | None) -> None:
    fig_id = "fig_painel_ano_cv"
    valor: dict[tuple, tuple[float, int]] = {}
    if csv is not None and csv.exists():
        df = pd.read_csv(csv)
        df = df[df["semente"].astype(str) == "media"]
        for r in df.itertuples():
            valor[(r.bacia, int(r.ano), r.config)] = (float(r.nse), int(r.n_sementes))
        # a CSV e o JSON saem do mesmo consolida: confere o NSE de cada célula contra o por_config_ano
        for (b, a, c), (v, _) in valor.items():
            vj = D.nse_ano(b, c, a)
            if math.isfinite(vj) and math.isfinite(v) and abs(vj - v) > 1e-9:
                D.pend.add(fig_id, f"{CURTO_BACIA.get(b, b)} {a} {c}: NSE {v:.6f} na painel_por_ano.csv contra {vj:.6f} no JSON")
    else:
        D.pend.add(fig_id, "painel_por_ano.csv não encontrado; usado o por_config_ano do JSON")
        for b in D.bacias:
            for cfg, anos in D.pca.get(b, {}).items():
                for a, e in anos.items():
                    if e.get("sementes"):
                        valor[(b, int(a), cfg)] = (num(e["metricas"].get("nse")), len(e["sementes"]))
    cfgs = [c for c in ORDEM_PAINEL if any((b, a, c) in valor for b in D.bacias for a in ANOS[b])]
    cfgs += sorted({c for (_, _, c) in valor} - set(cfgs))
    if not cfgs:
        D.pend.add(fig_id, "sem NSE por ano; figura não gerada")
        return
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_under("#d0d0d0")
    cmap.set_bad("white")
    n = len(D.bacias)
    razoes = [len(ANOS[b]) for b in D.bacias]
    alt = 0.19 * len(cfgs) + 1.2
    fig, axes = plt.subplots(1, n, figsize=(7.2, alt), gridspec_kw={"width_ratios": razoes, "wspace": 0.06}, sharey=True)
    axes = np.atleast_1d(axes)
    im = None
    cortes = [i for i, c in enumerate(cfgs) if c in ("LSTM_L720", "GR4H", "ABC_lstm")]
    for ax, b, letra in zip(axes, D.bacias, "ab"):
        anos = ANOS[b]
        M = np.full((len(cfgs), len(anos)), np.nan)
        incompleta = np.zeros_like(M, dtype=bool)
        na_grade = np.zeros_like(M, dtype=bool)
        for i, c in enumerate(cfgs):
            tem_alguma = any((b, a, c) in valor for a in anos)
            for j, a in enumerate(anos):
                if (b, a, c) in valor:
                    M[i, j] = valor[(b, a, c)][0]
                    incompleta[i, j] = D.faltam(b, c, a) > 0
                na_grade[i, j] = tem_alguma or D.na_grade(b, c)
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")
        for i in range(len(cfgs)):
            for j in range(len(anos)):
                v = M[i, j]
                if math.isfinite(v):
                    ax.text(j, i, menos(v) + ("*" if incompleta[i, j] else ""), ha="center", va="center", fontsize=6.2,
                            color="white" if v >= 0.62 else "black")
                elif na_grade[i, j]:
                    ax.text(j, i, "\u2013", ha="center", va="center", fontsize=6.2, color="0.6")
        ax.set_xticks(range(len(anos)))
        ax.set_xticklabels(anos, fontsize=7.5)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(cfgs)))
        ax.set_yticklabels(cfgs, fontsize=6.8)
        ax.set_xticks(np.arange(-0.5, len(anos), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(cfgs), 1), minor=True)
        ax.grid(which="minor", color="white", lw=0.8)
        ax.grid(which="major", visible=False)
        ax.tick_params(which="both", length=0)
        for i in cortes:
            ax.axhline(i - 0.5, color="0.35", lw=0.8)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"({letra}) {CURTO_BACIA[b]}", loc="left", fontsize=8.5, pad=14)
    cax = fig.add_axes([0.30, 0.016, 0.40, 0.011])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="min")
    cb.set_label("NSE, mean of the seeds, scored hours of the test year (grey: NSE < 0; *: a seed missing)", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_linewidth(0.4)
    fig.subplots_adjust(left=0.27, right=0.99, top=0.925, bottom=0.085)
    anos_faltando(D, fig_id, tuple(cfgs))
    ctx.salvar(fig, fig_id)


# ------------------------------------------------------------------------------------------------ SI: ABC


def fig_abc(D: Dados, ctx: Ctx) -> None:
    """As cinco redes do ABC (modo B: chuva média areal e calendário) por bacia e ano, com a LSTM_Lumped e a LSTM da grade."""
    fig_id = "fig_abc_cv"
    val: dict[str, dict[str, dict[int, float]]] = {b: {} for b in D.bacias}
    for b in D.bacias:
        for nome, _ in ABC_REDES + ABC_REFERENCIAS:
            for a in ANOS[b]:
                v = D.nse_ano(b, nome, a)
                if math.isfinite(v):
                    val[b].setdefault(nome, {})[a] = v
    if not any(val[b].get(n) for b in D.bacias for n, _ in ABC_REDES):
        D.pend.add(fig_id, "nenhuma rede do ABC (ABC_lstm, ABC_gru, ABC_transformer, ABC_dlinear, ABC_mlp) no JSON; figura não gerada")
        return
    cats = list(ABC_REDES) + list(ABC_REFERENCIAS)
    pos = {nome: (i if i < len(ABC_REDES) else i + 0.9) for i, (nome, _) in enumerate(cats)}
    n = len(D.bacias)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.5), sharey=True)
    axes = np.atleast_1d(axes)
    todos = [v for b in val for nome in val[b] for v in val[b][nome].values()]
    lo = min(0.0, math.floor((min(todos) - 0.03) / 0.1) * 0.1) if todos else 0.0
    for ax, b, letra in zip(axes, D.bacias, "ab"):
        for nome, _ in cats:
            d = val[b].get(nome, {})
            x0 = pos[nome]
            if not d:
                if nome in dict(ABC_REDES):
                    D.pend.add(fig_id, f"{CURTO_BACIA[b]}: {nome} sem NSE por ano no JSON")
                continue
            anos = sorted(d)
            offs = np.linspace(-0.27, 0.27, len(anos)) if len(anos) > 1 else np.array([0.0])
            for a, dx in zip(anos, offs):
                ax.scatter([x0 + dx], [d[a]], s=9, color=cor_ano(a), edgecolor="0.2", linewidth=0.2, zorder=3)
            m = float(np.mean([d[a] for a in anos]))
            ax.plot([x0 - 0.36, x0 + 0.36], [m, m], color="k", lw=1.3, zorder=4, solid_capstyle="butt")
            ax.annotate(menos(m), (x0, max(d[a] for a in anos)), xytext=(0, 4), textcoords="offset points", ha="center",
                        fontsize=FS_MIN, color="0.15")
            falt = [a for a in ANOS[b] if a not in d]
            if falt:
                D.pend.add(fig_id, f"{CURTO_BACIA[b]}: {nome} sem os anos {faixa_de_anos(falt)}")
        ax.axvline((len(ABC_REDES) - 1 + pos[ABC_REFERENCIAS[0][0]]) / 2, color="0.6", lw=0.6, ls=":", zorder=1)
        ax.set_xticks([pos[nome] for nome, _ in cats])
        ax.set_xticklabels([r for _, r in cats], rotation=35, ha="right", rotation_mode="anchor", fontsize=FS_LEG)
        ax.set_xlim(-0.6, max(pos.values()) + 0.6)
        ax.set_ylim(lo, 1.0)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("NSE")
        ax.set_title(f"({letra}) {TITULO_BACIA[b]}", loc="left", fontsize=8, pad=17)
        ax.text((len(ABC_REDES) - 1) / 2, 1.015, "ABC, rainfall + calendar", transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=FS_MIN, color="0.3", style="italic")
        ax.text((pos[ABC_REFERENCIAS[0][0]] + pos[ABC_REFERENCIAS[1][0]]) / 2, 1.015, "grid", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=FS_MIN, color="0.3", style="italic")
    anos_leg = sorted({a for b in D.bacias for a in ANOS[b]})
    h = [Line2D([], [], marker="o", ls="", ms=3.6, color=cor_ano(a), markeredgecolor="0.2", markeredgewidth=0.2, label=str(a))
         for a in anos_leg] + [Line2D([0], [0], color="k", lw=1.3, label="mean of the test years")]
    fig.subplots_adjust(left=0.085, right=0.99, top=0.80, bottom=0.20, wspace=0.08)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=len(h), fontsize=FS_LEG, columnspacing=1.0,
               handletextpad=0.3, handlelength=1.0)
    ctx.salvar(fig, fig_id)


# ------------------------------------------------------------------------------------------------ SI: física pura e Baseflow (Preto)


def _com_buracos(v: np.ndarray, s: dict) -> tuple[np.ndarray, np.ndarray]:
    """Série no tempo com NaN onde falta hora pontuada ou há salto maior que 1 h (a linha abre um vazio)."""
    tt, vv = s["ts"].astype("datetime64[s]"), np.where(s["pont"], v, np.nan)
    quebra = np.concatenate([[False], np.diff(s["ts"]) > 3600])
    if quebra.any():
        ii = np.flatnonzero(quebra)
        return np.insert(tt, ii, tt[ii - 1] + np.timedelta64(1, "s")), np.insert(vv, ii, np.nan)
    return tt, vv


def fig_fisica(D: Dados, S: Series, ctx: Ctx) -> None:
    fig_id = "fig_fisica_cv"
    b = "preto"
    if b not in D.bacias:
        D.pend.add(fig_id, "Preto ausente do JSON; figura não gerada")
        return
    refs = ("LSTM_DUH_Topmodel", "LSTM_DUH_Topmodel_Baseflow", "Phys_DUH_SCS", "Phys_DUH_Topmodel")
    series = {c: S.conjunto(b, c, fig_id) for c in refs}
    for c in refs:
        if series[c] is None:
            D.pend.add(fig_id, f"Preto: {c} sem série; fora da figura")
    base = next((series[c] for c in refs if series[c] is not None), None)
    if base is None:
        D.pend.add(fig_id, "nenhuma das séries; figura não gerada")
        return
    anos_faltando(D, fig_id, refs, bacias=(b,))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.0), gridspec_kw={"height_ratios": [1.0, 1.25], "hspace": 0.42})
    ax1.plot(*_com_buracos(base["q"], base), color="k", lw=0.5, zorder=5)
    for c in ("Phys_DUH_SCS", "Phys_DUH_Topmodel"):
        s = series[c]
        if s is not None:
            ax1.plot(*_com_buracos(s["sim"], s), color=COR_LINHA[c], lw=0.5, zorder=3)
    ax1.set_ylabel(r"Discharge (m$^3$ s$^{-1}$)")
    loc = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax1.xaxis.set_major_locator(loc)
    ax1.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax1.set_xlabel("Date (UTC)")
    ax1.grid(axis="both", color="0.9", lw=0.3)
    ax1.set_title("(a) Preto, pure-physics models against observed", loc="left", fontsize=8, pad=3)
    qo = base["q"][base["pont"]]
    p, x = _fdc(qo)
    ax2.plot(p, x, color="k", lw=1.7, zorder=6)
    q_min = float(np.nanmin(qo))
    for c in refs:
        s = series[c]
        if s is None:
            continue
        p, x = _fdc(s["sim"][s["pont"]])
        ax2.plot(p, x, color=COR_LINHA[c], lw=1.15, ls=EST_LINHA.get(c, "-"), zorder=4)
        pos = x[np.isfinite(x) & (x > 0)]
        if pos.size:   # o eixo cobre todas as curvas (a do Phys_DUH_SCS saía pelo limite inferior; Astra, 07/12, item 10)
            q_min = min(q_min, float(pos.min()))
    ax2.axvspan(70, 100, color="0.93", zorder=0)
    ax2.text(85, 0.985, "lowest 30%", transform=ax2.get_xaxis_transform(), ha="center", va="top", fontsize=FS_MIN,
             color="0.4")   # no alto da faixa: embaixo, a curva do Phys_DUH_SCS passa rente ao rótulo
    _ticks_log(ax2, 0.75 * q_min, 1.35 * float(np.nanmax(qo)))
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Exceedance probability (%)")
    ax2.set_ylabel(r"Discharge (m$^3$ s$^{-1}$)")
    ax2.grid(axis="both", which="both", color="0.9", lw=0.3)
    ax2.set_title("(b) Preto, flow-duration curves", loc="left", fontsize=8, pad=3)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.885, bottom=0.075)
    _legenda_topo(fig, _legenda_linhas(refs), ncol=3)
    ctx.salvar(fig, fig_id)


# ------------------------------------------------------------------------------------------------ principal

FIGURAS = ("cadeia", "parametros", "fdc", "serie", "painel", "abc", "fisica")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Figuras de resultado da nova versão do Paper 1 a partir do numeros_artigo.json.")
    ap.add_argument("--json", required=True, help="numeros_artigo.json do consolida_cv.py")
    ap.add_argument("--runs", required=True, help="pasta das rodadas ({bacia}/fold_{ano}/{config}/seed{s}/predictions.npz)")
    ap.add_argument("--saida", required=True, help="pasta de saída (PNG e PDF)")
    ap.add_argument("--figuras", default=",".join(FIGURAS), help=f"lista separada por vírgula de {FIGURAS}")
    ap.add_argument("--fdc-configs", default=",".join(FDC_PADRAO), help="configurações da curva de permanência e do hidrograma")
    ap.add_argument("--janela-dias", type=int, default=10, help="meia janela do hidrograma do evento (dias)")
    ap.add_argument("--folds-preto", default=str(Path(__file__).resolve().parents[1] / "preto_dados" / "dataset_v2c" / "folds"),
                    help="pasta dos h5 do Preto (só para o hietograma, leitura)")
    ap.add_argument("--folds-jg", default=str(Path(__file__).resolve().parents[1] / "jg_dados" / "dataset_v2c3" / "folds"),
                    help="pasta dos h5 da JG (só para o hietograma, leitura)")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    aplicar_estilo(a.dpi)
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    pend = Pend()
    json_path = Path(a.json)
    D = Dados(json_path, Path(a.runs), {"preto": Path(a.folds_preto), "jg": Path(a.folds_jg)}, pend)
    csv = json_path.parent / "painel_por_ano.csv"
    conferir_integridade(D, csv if csv.exists() else None)
    ctx = Ctx(saida, D.provisorio, D.sintetico, pend, a.dpi)
    S = Series(D)
    querem = [x.strip() for x in a.figuras.split(",") if x.strip()]
    for x in querem:
        if x not in FIGURAS:
            raise SystemExit(f"figura desconhecida: {x} (válidas: {FIGURAS})")
    fdc_cfgs = tuple(x.strip() for x in a.fdc_configs.split(",") if x.strip())
    print(f"JSON: {json_path} (provisório: {D.provisorio}; sintético: {D.sintetico}); rodadas: {len(D.rodadas)}; bacias: {D.bacias}")
    if D.sintetico:
        pend.add("geral", "JSON SINTÉTICO (sintetico = true): dados inventados só para testar o desenho; nenhuma figura vale como resultado")
    elif D.provisorio:
        pend.add("geral", "JSON provisório (provisorio = true): todas as figuras levam a marca PROVISIONAL")
    ordem_json = [x["config"] for x in D.d.get("tab3", {}).get("preto", []) if x["config"] in ORDEM_CADEIA]
    if ordem_json != [c for c in ORDEM_CADEIA if c in ordem_json]:
        pend.add("fig_cadeia_cv", "a ordem da Tab. 3 do JSON difere da ordem da cadeia deste script; conferir ORDEM_CADEIA")
    if "cadeia" in querem:
        fig_cadeia(D, ctx)
    if "parametros" in querem:
        fig_parametros(D, ctx)
    if "fdc" in querem:
        fig_fdc(D, S, ctx, fdc_cfgs)
    if "serie" in querem:
        fig_serie(D, S, ctx, fdc_cfgs, a.janela_dias)
    if "painel" in querem:
        fig_painel_ano(D, ctx, csv if csv.exists() else None)
    if "abc" in querem:
        fig_abc(D, ctx)
    if "fisica" in querem:
        fig_fisica(D, S, ctx)
    linhas = [f"[{f}] {m}" for f, m in pend.itens]
    (saida / "pendencias_figuras.txt").write_text(
        "Pendências das figuras (gerado por gerar_figuras_cv.py)\n"
        f"JSON: {json_path}\nprovisório: {D.provisorio}\nsintético: {D.sintetico}\n"
        f"figuras gravadas: {', '.join(ctx.gravadas) or 'nenhuma'}\n\n"
        + ("\n".join(linhas) if linhas else "nenhuma") + "\n", encoding="utf-8")
    print(f"\nPendências ({len(linhas)}):")
    for lin in linhas:
        print("  " + lin)
    return 0


if __name__ == "__main__":
    sys.exit(main())
