"""Fig. 2 (fig_serie_vazao) da nova versao do Paper 1: chuva e vazao nas duas bacias.

Adaptado de D:/Artigo_JOH/scripts_revisao/figuras_rodada7/fig_serie_vazao_rodada7.py (congelado,
nao editado). Mesmo padrao: hietograma invertido (mm/dia, media ponderada pela area das unidades)
sobre o hidrograma horario, falhas de vazao em vermelho, grade pontilhada, anos no eixo.
Mudancas (LEIA-ME.md): duas bacias empilhadas (Preto 2021-2025, JG 2017-2023), faixas
alternadas por ano civil (cada ano e o teste de um fold, em vez dos splits train/val/test),
horas da mascara de pulsos de manobra (JG) em laranja, eixo em UTC, largura de 345 pt.

Le (so leitura): um fold de cada bacia, ja com a forcante V2c_P (Preto) e V2c3 (JG), a vazao
horaria em UTC e pulse_mask. A forcante e a mesma nos tres splits; a vazao de cada ano esta no
split em que o ano e teste, validacao ou treino (juntamos os tres).

Rodar: uv run --no-project --with matplotlib --with numpy --with pandas --with h5py python fig2_serie_vazao.py
"""
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NV = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
SAIDA = NV / "figuras" / "saida"
SAIDA.mkdir(parents=True, exist_ok=True)
FONTES = {
    "preto": dict(h5=NV / "preto_dados/dataset_v2c/folds/fold_2021.h5", ano0=2021, ano1=2025, rotulo="(a) Preto, Manuel Duarte (58585000)"),
    "jg": dict(h5=NV / "jg_dados/dataset_v2c3/folds/fold_2017.h5", ano0=2017, ano1=2023, rotulo="(b) Jacaré-Guaçu, Gavião Peixoto (62776800)"),
}
FIG_W_IN = 345.0 / 72.0
FS = 7.5
mpl.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans", "axes.labelsize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})
C_Q, C_RAIN, C_GAP, C_PULSO, C_ANO = "#23404F", "#3A6EA5", "#C44E52", "#E08214", "#4C72B0"


def carregar(cfg):
    with h5py.File(cfg["h5"], "r") as f:
        area = f["ottobacia/area_km2"][:].astype("float64")
        ts = f["test/timestamps"][:].astype("int64")
        P = f["test/precipitation"][:].astype("float64")
        Q = np.full(len(ts), np.nan)
        for s in ("test", "val", "train"):
            q = f[f"{s}/streamflow"][:].astype("float64")
            Q = np.where(np.isfinite(Q), Q, q)
        pm = f["test/pulse_mask"][:].astype(bool)
        # a mascara e igual nos tres splits (conferencia)
        assert all((f[f"{s}/pulse_mask"][:].astype(bool) == pm).all() for s in ("val", "train"))
        assert (f["val/precipitation"][:100] == f["test/precipitation"][:100]).all()
    t = pd.to_datetime(ts, unit="s")
    w = area / area.sum()
    chuva_h = pd.Series(P @ w, index=t)
    d = chuva_h.resample("D").sum(min_count=1)
    q = pd.Series(Q, index=t)
    pm = pd.Series(pm, index=t)
    ini, fim = pd.Timestamp(f"{cfg['ano0']}-01-01"), pd.Timestamp(f"{cfg['ano1']}-12-31 23:00")
    d = d[ini:fim]
    q, pm = q[ini:fim], pm[ini:fim]
    fin = np.where(q.notna())[0]
    gap = q.isna().values.copy()
    gap[: fin[0]] = False
    gap[fin[-1] + 1:] = False  # depois da ultima leitura nao e falha, e fim da serie
    return d, q, pm, gap


def main():
    dados = {k: carregar(c) for k, c in FONTES.items()}
    fig, axs = plt.subplots(4, 1, figsize=(FIG_W_IN, 6.4),
                            gridspec_kw={"height_ratios": [0.85, 1.8, 0.85, 1.8], "hspace": 0.10})
    # espaco extra entre as duas bacias
    pos = [a.get_position() for a in axs]
    for i, dy in ((2, -0.05), (3, -0.05)):
        p = axs[i].get_position()
        axs[i].set_position([p.x0, p.y0 + dy, p.width, p.height])
    for (k, cfg), (axr, axq) in zip(FONTES.items(), ((axs[0], axs[1]), (axs[2], axs[3]))):
        d, q, pm, gap = dados[k]
        t = q.index
        # faixas por ano civil (cada ano e o teste de um fold)
        for a in range(cfg["ano0"], cfg["ano1"] + 1):
            ini, fim = pd.Timestamp(f"{a}-01-01"), pd.Timestamp(f"{a + 1}-01-01")
            if (a - cfg["ano0"]) % 2 == 0:
                for ax in (axr, axq):
                    ax.axvspan(ini, fim, color=C_ANO, alpha=0.08, lw=0, zorder=0)
            if a > cfg["ano0"]:
                for ax in (axr, axq):
                    ax.axvline(ini, color="0.45", ls=":", lw=0.8, zorder=1)
        axr.bar(d.index, d.values, width=1.0, color=C_RAIN, lw=0, zorder=2)
        axr.set_ylim(np.nanmax(d.values) * 1.12, 0)
        axr.set_ylabel("Rainfall\n(mm d$^{-1}$)")
        axr.grid(axis="y", ls=":", lw=0.5, alpha=0.5)
        axr.tick_params(labelbottom=False)
        axr.set_title(cfg["rotulo"], loc="left", fontsize=8.5, fontweight="bold", pad=3)

        ymax = np.nanmax(q.values) * 1.05
        axq.plot(t, q.values, color=C_Q, lw=0.5, zorder=3)
        axq.fill_between(t, 0, ymax, where=gap, color=C_GAP, alpha=0.30, lw=0, zorder=2, step="mid",
                         label="Missing discharge")
        if pm.any():
            # horas em evento de manobra: pontos sobre o hidrograma + traco no pe do painel
            hp = pm.values & q.notna().values
            axq.scatter(t[hp], q.values[hp], s=3.0, color=C_PULSO, lw=0, zorder=4, label="Hours in a pulse event")
            axq.vlines(t[pm.values], 0, ymax * 0.06, color=C_PULSO, lw=0.5, zorder=4)
        axq.set_ylim(0, ymax)
        axq.set_ylabel("Observed discharge\n(m$^3$ s$^{-1}$)")
        axq.grid(ls=":", lw=0.5, alpha=0.5)
        axq.set_xlim(pd.Timestamp(f"{cfg['ano0']}-01-01"), pd.Timestamp(f"{cfg['ano1'] + 1}-01-01"))
        axq.xaxis.set_major_locator(mdates.YearLocator())
        axq.xaxis.set_major_formatter(plt.NullFormatter())
        axq.xaxis.set_minor_locator(mdates.MonthLocator(7, bymonthday=2))  # rotulo no meio do ano
        axq.xaxis.set_minor_formatter(mdates.DateFormatter("%Y"))
        axq.tick_params(axis="x", which="minor", length=0, labelsize=FS)
        if k == "jg":
            axq.set_xlabel("Calendar year (UTC); each year is the test year of one fold", labelpad=2)
        h, l = axq.get_legend_handles_labels()
        axq.legend(h, l, loc="upper right", fontsize=7, frameon=True, framealpha=0.9, handlelength=1.4,
                   borderpad=0.4, labelspacing=0.3, markerscale=2.5)
        axr.set_xlim(axq.get_xlim())
        print(k, f"anos {cfg['ano0']}-{cfg['ano1']}, Qmax {np.nanmax(q.values):.0f}, Qmed {np.nanmean(q.values):.1f}, "
                 f"horas falha {int(gap.sum())}, horas pulso {int(pm.sum())}, chuva max dia {np.nanmax(d.values):.1f} mm")
    for ext in ("png", "pdf"):
        kw = dict(dpi=600) if ext == "png" else {}
        fig.savefig(SAIDA / f"fig_serie_vazao.{ext}", bbox_inches="tight", pad_inches=0.02, facecolor="white", **kw)
    print("Salvo em", SAIDA)


if __name__ == "__main__":
    main()
