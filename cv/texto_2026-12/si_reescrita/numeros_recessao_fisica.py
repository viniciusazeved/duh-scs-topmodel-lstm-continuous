"""Números descritivos para as leituras das Figs. S3 (recessão) e S4 (geradores puros) do SI.

Mesmas séries das figuras: média das sementes de por_config_ano em cada ano (G.Series.conjunto), horas pontuadas (vazão
finita e fora da máscara de pulsos), janelas de selecao_recessao.json. Nada digitado à mão.
Uso: uv run --no-project --with matplotlib --with numpy --with pandas --with h5py python -B numeros_recessao_fisica.py
Saída: numeros_recessao_fisica.md nesta pasta.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, r"D:\Artigo_JOH\artigo_simulacao\nova_versao\figuras_resultados")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gerar_figuras_cv as G  # noqa: E402
import numpy as np  # noqa: E402

from gerar_figuras_si import FOLDS, REC_CONFIGS  # noqa: E402
from si_comum import JSON_PATH, PASTA_SI, RUNS  # noqa: E402

MD: list[str] = []


def w(s: str = "") -> None:
    MD.append(s)


def ts_de(iso: str) -> int:
    return int(np.datetime64(iso, "s").astype(np.int64))


def recessao(S: G.Series, sel: dict) -> None:
    w("## Fig. S3: recessão (janelas de selecao_recessao.json)")
    w()
    w("Valores em m3/s. Início e fim = média das primeiras e das últimas 24 horas pontuadas da janela (tira a oscilação "
      "diária). Viés = 100 (média sim − média obs) / média obs nas horas pontuadas da janela. Queda = fim / início.")
    w()
    w("| Bacia | Série | Início | Fim | Fim/início | Viés na janela (%) | Mínimo na janela |")
    w("|---|---|---|---|---|---|---|")
    for b in ("preto", "jg"):
        ev = sel[b]
        ini, fim = ts_de(ev["janela_utc"][0]), ts_de(ev["janela_utc"][1])
        series = {}
        base = None
        for c in REC_CONFIGS:
            s = S.conjunto(b, c, "numeros")
            mk = (s["ts"] >= ini) & (s["ts"] <= fim) & s["pont"]
            series[c] = s["sim"][mk]
            if base is None:
                base = s["q"][mk]
        linhas = [("Observada", base)] + [(c, v) for c, v in series.items()]
        for nome, v in linhas:
            i0, i1 = float(np.mean(v[:24])), float(np.mean(v[-24:]))
            vies = 100 * (float(np.mean(v)) - float(np.mean(base))) / float(np.mean(base)) if nome != "Observada" else 0.0
            w(f"| {b} {ev['ano']} | {nome} | {i0:.1f} | {i1:.1f} | {i1 / i0:.2f} | {vies:+.1f} | {float(np.min(v)):.1f} |")
    w()


def fisica(S: G.Series) -> None:
    w("## Fig. S4: geradores puros no Preto, por ano de teste")
    w()
    w("Piso = mínimo da série simulada no ano (horas pontuadas); horas no piso = fração das horas pontuadas com a simulação "
      "até 2% acima do piso. Pico = máximo simulado e observado no ano.")
    w()
    w("| Configuração | Ano | Piso | Horas no piso (%) | Pico simulado | Pico observado | Mínimo observado |")
    w("|---|---|---|---|---|---|---|")
    for c in ("Phys_DUH_SCS", "Phys_DUH_Topmodel"):
        s = S.conjunto("preto", c, "numeros")
        for a in sorted(set(int(x) for x in s["ano"])):
            mk = (s["ano"] == a) & s["pont"]
            v, q = s["sim"][mk], s["q"][mk]
            piso = float(np.min(v))
            frac = 100 * float(np.mean(v <= piso * 1.02 + 1e-9))
            w(f"| {c} | {a} | {piso:.2f} | {frac:.0f} | {float(np.max(v)):.0f} | {float(np.max(q)):.0f} | {float(np.min(q)):.1f} |")
    w()


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    pend = G.Pend()
    D = G.Dados(JSON_PATH, RUNS, FOLDS, pend)
    S = G.Series(D)
    sel = json.loads((PASTA_SI / "selecao_recessao.json").read_text(encoding="utf-8"))
    w("# Números das Figs. S3 e S4 (reescrita)")
    w()
    w("Gerado por `numeros_recessao_fisica.py` com os leitores de `gerar_figuras_cv.py` (SHA-256 dos npz conferido contra o JSON).")
    w()
    recessao(S, sel)
    fisica(S)
    if pend.itens:
        w("Pendências: " + "; ".join(f"[{f}] {m}" for f, m in pend.itens))
    (PASTA_SI / "numeros_recessao_fisica.md").write_text("\n".join(MD) + "\n", encoding="utf-8")
    print("\n".join(MD))
    return 0


if __name__ == "__main__":
    sys.exit(main())
