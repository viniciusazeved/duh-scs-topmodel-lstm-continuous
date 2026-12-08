"""Figuras novas do SI: S2 (fig_dispersao_cv), S3 (fig_recessao_cv) e S5 (fig_i0_cv).

Reaproveita o estilo, os leitores de npz, a máscara de pulsos e a chuva horária de gerar_figuras_cv.py (importado, não copiado).
Uso (de qualquer pasta):
  uv run --no-project --with matplotlib --with numpy --with pandas --with h5py python gerar_figuras_si.py
Saída: figuras_finais\\ (PNG a 300 dpi e PDF vetorial), selecao_recessao.json e pendencias_figuras_si.txt nesta pasta.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, r"D:\Artigo_JOH\artigo_simulacao\nova_versao\figuras_resultados")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gerar_figuras_cv as G  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from si_comum import FIGURAS_FINAIS, GRADE, JSON_PATH, ORDEM, PASTA_SI, RUNS  # noqa: E402

BACIAS = G.BACIAS
FOLDS = {"preto": Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao\preto_dados\dataset_v2c\folds"),
         "jg": Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\dataset_v2c3\folds")}
REC_CONFIGS = ("LSTM", "LSTM_DUH_SCS_PeOnly", "LSTM_DUH_Topmodel_PeOnly")
JANELA_DIAS = 90


# ------------------------------------------------------------------------------------------------ S2: dispersão


def fig_dispersao(ctx: G.Ctx) -> None:
    df = pd.read_csv(PASTA_SI / "dispersao_nse_por_ano.csv")     # gerada por numeros_si_reescrita.py (ddof = 1)
    cfgs = [c for c in ORDEM if (df["config"] == c).any()]
    slot = {c: j for j, c in enumerate(cfgs)}
    ymax = float(df["sd_nse"].max())
    topo = 0.55
    alt = 2.55 * 2 + 1.55 + topo
    fig, axes = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(7.2, alt))
    for ax, b, letra in zip(axes, BACIAS, "ab"):
        sub = df[df["bacia"] == b]
        for c in cfgs:
            x0 = slot[c]
            d = sub[sub["config"] == c]
            if d.empty:
                # "one seed" (escuro, itálico) e "not run" (cinza) bem distintos (revisão do Astra de 07/12, item 8)
                uma = b == "jg" and c == "LSTM_DUH_Topmodel_PeDist"
                ax.text(x0, 0.5 * ymax, "one seed" if uma else "not run", rotation=90, ha="center", va="center",
                        fontsize=G.FS_MIN, color="0.2" if uma else "0.55", style="italic" if uma else "normal")
                continue
            anos = sorted(d["ano"])
            offs = np.linspace(-0.3, 0.3, len(anos)) if len(anos) > 1 else np.array([0.0])
            for a, dx in zip(anos, offs):
                v = float(d[d["ano"] == a]["sd_nse"].iloc[0])
                ax.scatter([x0 + dx], [v], s=9, color=G.cor_ano(int(a)), edgecolor="0.2", linewidth=0.2, zorder=3)
            m = float(d["sd_nse"].mean())
            ax.plot([x0 - 0.38, x0 + 0.38], [m, m], color="k", lw=1.4, zorder=4, solid_capstyle="butt")
        for j in range(1, len(cfgs), 2):
            ax.axvspan(j - 0.5, j + 0.5, color="0.965", lw=0, zorder=0)
        ax.set_xlim(-0.6, len(cfgs) - 0.4)
        ax.set_ylim(0, 1.06 * ymax)
        ax.set_ylabel("SD of test NSE across seeds")
        ax.grid(axis="x", visible=False)
        ax.set_title(f"({letra}) {G.TITULO_BACIA[b]}", loc="left", fontsize=G.FS_TIT, pad=4)
    axes[-1].set_xticks(range(len(cfgs)))
    axes[-1].set_xticklabels(cfgs, rotation=45, ha="right", rotation_mode="anchor", fontsize=G.FS_LEG)
    anos_leg = sorted({int(a) for a in df["ano"]})
    h = [Line2D([], [], marker="o", ls="", ms=3.6, color=G.cor_ano(a), markeredgecolor="0.2", markeredgewidth=0.2, label=str(a))
         for a in anos_leg] + [Line2D([0], [0], color="k", lw=1.4, label="mean of the test years")]
    fig.subplots_adjust(left=0.085, right=0.99, top=1 - topo / alt, bottom=1.55 / alt, hspace=0.24)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=len(h), fontsize=G.FS_LEG, columnspacing=1.0,
               handletextpad=0.25, handlelength=1.0)
    ctx.salvar(fig, "fig_dispersao_cv")


# ------------------------------------------------------------------------------------------------ S3: recessão


def escolher_recessao(obs: dict) -> dict | None:
    """Ano de teste com a menor vazão mínima observada (horas pontuadas); janela de 90 dias terminando nessa hora."""
    pont = (~obs["pulso"]) & np.isfinite(obs["q"])
    if not pont.any():
        return None
    q = np.where(pont, obs["q"], np.inf)
    i = int(np.argmin(q))
    ano = int(obs["ano"][i])
    t_min = int(obs["ts"][i])
    ini_ano = int(np.datetime64(f"{ano:04d}-01-01T00", "s").astype(np.int64))
    ini = max(ini_ano, t_min - (JANELA_DIAS * 24 - 1) * 3600)
    por_ano = {int(a): float(np.min(np.where(pont & (obs["ano"] == a), obs["q"], np.inf))) for a in np.unique(obs["ano"])}
    return {"ano": ano, "t_min": t_min, "ini": ini, "fim": t_min, "q_min": float(q[i]), "cortada_no_ano": ini == ini_ano,
            "q_min_por_ano": por_ano}


def fig_recessao(D: G.Dados, S: G.Series, ctx: G.Ctx) -> None:
    fig_id = "fig_recessao_cv"
    fig = plt.figure(figsize=(7.2, 4.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 3.2], hspace=0.07, wspace=0.30, left=0.085, right=0.99, top=0.865, bottom=0.17)
    selecao: dict = {}
    for ib, (b, letra) in enumerate(zip(BACIAS, "ab")):
        axr, axq = fig.add_subplot(gs[0, ib]), fig.add_subplot(gs[1, ib])
        obs = S.observada(b, fig_id)
        ev = escolher_recessao(obs)
        if ev is None:
            D.pend.add(fig_id, f"{b}: sem série observada")
            continue
        ini, fim = ev["ini"], ev["fim"]
        grade_t = np.arange(ini, fim + 1, 3600).astype("datetime64[s]")
        pulso = G._densa(obs["ts"], obs["pulso"].astype(float), ini, fim) > 0
        q = G._densa(obs["ts"], np.where(obs["pulso"], np.nan, obs["q"]), ini, fim)
        sims = {}
        for c in REC_CONFIGS:
            s = S.conjunto(b, c, fig_id)
            if s is None or ev["ano"] not in s["anos"]:
                D.pend.add(fig_id, f"{b}: {c} sem série em {ev['ano']}")
                continue
            mk = s["ano"] == ev["ano"]
            sims[c] = G._densa(s["ts"][mk], np.where(s["pont"][mk], s["sim"][mk], np.nan), ini, fim)
        todos = np.concatenate([q[np.isfinite(q)]] + [v[np.isfinite(v)] for v in sims.values()])
        todos = todos[todos > 0]
        lo, hi = 0.8 * float(todos.min()), 1.25 * float(todos.max())
        axq.plot(grade_t, q, color="k", lw=1.5, zorder=6)
        for c, v in sims.items():
            axq.plot(grade_t, v, color=G.COR_LINHA.get(c, "0.4"), lw=1.0, ls=G.EST_LINHA.get(c, "-"), zorder=4)
        G._ticks_log(axq, lo, hi)
        if pulso.any():
            axq.vlines(grade_t[pulso], lo, lo * 1.08, color="#e08214", lw=0.9, zorder=3)
        axq.set_ylabel(r"Discharge (m$^3$ s$^{-1}$)")
        axq.set_xlim(grade_t[0], grade_t[-1])
        loc = mdates.AutoDateLocator(minticks=4, maxticks=6)
        axq.xaxis.set_major_locator(loc)
        axq.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        axq.set_xlabel(f"Date in {ev['ano']} (UTC)")
        axq.grid(axis="both", which="major", color="0.9", lw=0.3)
        ch = G.chuva_horaria(D, b, ev["ano"], ini, fim, fig_id)
        if ch is not None and np.isfinite(ch).any():
            n = ch.size
            dia = np.arange(n) // 24
            tot = np.bincount(dia, weights=np.nan_to_num(ch))
            t_dia = grade_t[::24][: tot.size]
            axr.bar(t_dia, tot, width=1.0, color="#3A6EA5", lw=0, align="edge")
            axr.set_ylim(1.15 * float(tot.max()), 0)
            axr.set_ylabel(r"Rain (mm d$^{-1}$)", fontsize=8)
        else:
            axr.set_ylim(1, 0)
            axr.set_yticks([])
            axr.text(0.5, 0.5, "rain not available", transform=axr.transAxes, ha="center", va="center", fontsize=G.FS_MIN,
                     color="0.5")
        axr.set_xlim(grade_t[0], grade_t[-1])
        axr.tick_params(labelbottom=False)
        axr.grid(axis="y", color="0.9", lw=0.3)
        axr.set_title(f"({letra}) {G.TITULO_BACIA[b]}", loc="left", fontsize=8, pad=3)
        selecao[b] = {"ano": ev["ano"], "hora_da_minima_utc": str(np.datetime64(ev["t_min"], "s")),
                      "vazao_minima_observada_m3s": ev["q_min"],
                      "janela_utc": [str(np.datetime64(ini, "s")), str(np.datetime64(fim, "s"))],
                      "dias_da_janela": (fim - ini) / 86400 + 1 / 24, "cortada_no_inicio_do_ano": ev["cortada_no_ano"],
                      "vazao_minima_observada_por_ano_m3s": ev["q_min_por_ano"],
                      "horas_de_pulso_na_janela": int(pulso.sum()),
                      "configuracoes": list(REC_CONFIGS)}
        print(f"[recessao] {b}: minima {ev['q_min']:.2f} m3/s em {np.datetime64(ev['t_min'], 's')} (ano {ev['ano']}); janela "
              f"{np.datetime64(ini, 's')} a {np.datetime64(fim, 's')}; cortada no ano: {ev['cortada_no_ano']}")
    regra = (f"Em cada bacia, o ano de teste com a menor vazao minima observada entre as horas pontuadas (vazao finita e fora da "
             f"mascara de pulsos); janela de {JANELA_DIAS} dias (ate {JANELA_DIAS * 24} horas) que termina na hora dessa minima, "
             f"cortada no inicio do ano civil se necessario. Curvas: media das previsoes passo a passo das sementes de cada "
             f"configuracao no ano. Chuva: media areal horaria somada por dia.")
    (PASTA_SI / "selecao_recessao.json").write_text(json.dumps({"regra": regra, **selecao}, ensure_ascii=False, indent=1), encoding="utf-8")
    extra = [Line2D([0], [0], color="#e08214", lw=0.9, label="pulse hours (not scored)")] \
        if any(v["horas_de_pulso_na_janela"] for v in selecao.values()) else []
    G._legenda_topo(fig, G._legenda_linhas(REC_CONFIGS, extra), ncol=3 if len(REC_CONFIGS) + 1 + len(extra) > 4 else None)
    ctx.salvar(fig, fig_id)


# ------------------------------------------------------------------------------------------------ S5: I0

ARMS = (("I0_padrao", "standard", "#4d4d4d", "o"), ("I0_nivel", "level", "#2e75b6", "s"), ("I0_transportado", "transported", "#d95f02", "^"))


def fig_i0(D: G.Dados, ctx: G.Ctx) -> None:
    fig_id = "fig_i0_cv"
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), gridspec_kw={"hspace": 0.28, "wspace": 0.30})
    for ib, b in enumerate(BACIAS):
        anos = G.ANOS[b]
        for ir, (met, rot) in enumerate((("nse", "NSE"), ("lognse", "logNSE"))):
            ax = axes[ir, ib]
            ymin, ymax = np.inf, -np.inf
            for ia, (arm, _, cor, mk) in enumerate(ARMS):
                dx = (ia - 1) * 0.24
                for j, a in enumerate(anos):
                    rs = [D.idx[(b, a, arm, s)] for s in (42, 43, 44, 45, 46) if (b, a, arm, s) in D.idx and D.idx[(b, a, arm, s)]["estado"] == "ok"]
                    if not rs:
                        D.pend.add(fig_id, f"{G.CURTO_BACIA[b]} {a}: {arm} sem rodada")
                        continue
                    vals = np.array([r["metricas"][met] for r in rs], dtype=float)
                    mean = float(vals.mean())
                    ymin, ymax = min(ymin, vals.min()), max(ymax, vals.max())
                    ax.scatter(np.full(vals.size, j + dx) + np.linspace(-0.04, 0.04, vals.size) * (vals.size > 1), vals, s=5, color=cor,
                               alpha=0.35, edgecolor="none", zorder=2)
                    incompleta = len(rs) < 3
                    ax.scatter([j + dx], [mean], s=26, marker=mk, facecolor="white" if incompleta else cor, edgecolor=cor,
                               linewidth=1.0 if incompleta else 0.4, zorder=4)
                    if incompleta:
                        D.pend.add(fig_id, f"{G.CURTO_BACIA[b]} {a}: {arm} com {len(rs)} sementes ({','.join(str(r['semente']) for r in rs)})")
            span = ymax - ymin
            ax.set_ylim(ymin - 0.12 * span, ymax + 0.16 * span)
            ax.axhline(0, color="0.5", lw=0.5, zorder=1)
            ax.set_xticks(range(len(anos)))
            ax.set_xticklabels(anos, fontsize=7.5)
            ax.set_xlim(-0.6, len(anos) - 0.4)
            ax.grid(axis="x", visible=False)
            ax.set_ylabel(rot)
            if ir == 1:
                ax.set_xlabel("Test year")
            if ir == 0:
                ax.set_title(f"({'ab'[ib]}) {G.TITULO_BACIA[b]}", loc="left", fontsize=8, pad=4)
            if b == "jg":
                j = list(anos).index(2019)
                ax.text(j, 0.985, "2 seeds", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=G.FS_MIN,
                        color="0.25")
    h = [Line2D([], [], marker=mk, ls="", ms=5, color=cor, markeredgecolor=cor, label=f"I0 {nome}") for _, nome, cor, mk in ARMS]
    h += [Line2D([], [], marker="o", ls="", ms=5, markerfacecolor="white", markeredgecolor="0.3", label="cell with two seeds"),
          Line2D([], [], marker="o", ls="", ms=2.5, color="0.4", alpha=0.5, label="single seed")]
    fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.08)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.54, 1.0), ncol=5, fontsize=G.FS_LEG, columnspacing=1.1,
               handletextpad=0.3)
    ctx.salvar(fig, fig_id)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    G.aplicar_estilo(300)
    # --saida <pasta>: grava noutra pasta (teste); sem ela, em FIGURAS_FINAIS
    saida = Path(sys.argv[sys.argv.index("--saida") + 1]) if "--saida" in sys.argv else FIGURAS_FINAIS
    saida.mkdir(parents=True, exist_ok=True)
    pend = G.Pend()
    D = G.Dados(JSON_PATH, RUNS, FOLDS, pend)
    ctx = G.Ctx(saida, D.provisorio, D.sintetico, pend, 300)
    S = G.Series(D)
    fig_dispersao(ctx)
    fig_recessao(D, S, ctx)
    fig_i0(D, ctx)
    linhas = [f"[{f}] {m}" for f, m in pend.itens]
    (PASTA_SI / "pendencias_figuras_si.txt").write_text("\n".join(linhas) + "\n" if linhas else "nenhuma\n", encoding="utf-8")
    print(f"Pendências ({len(linhas)}):")
    for l in linhas:
        print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
