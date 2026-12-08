"""Gera as tabelas S7, S8, S11 e S12 do SI (somente ambiente table/tabular, sem \\caption) e o registro das conferências.

Uso (de qualquer pasta):
  uv run --no-project --with pandas --with numpy python gerar_tabelas_si.py
Fontes (só leitura): numeros_artigo.json (SHA-256 conferido) e painel_por_ano.csv da grade_cv_p1.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd

from si_comum import (ANOS, BACIAS, CONFIGS, DEGRAU, NOME_BACIA, ORDEM, PASTA_SI, SEM_VAZAO_UMA_SEMENTE, carregar, escapa,
                      media_painel, num_tex)

LOG: list[str] = []
SAIDA = PASTA_SI   # --saida <pasta> grava noutra pasta (teste de layout)
# A linha %LEGENDA fica logo depois do primeiro \begin{table}[H] de cada tabela: as trocas do SI (tab_si) a trocam pela
# legenda, que assim fica no mesmo float que a tabela e não se separa dela na quebra de página (Astra, 07/12, item 6).
LEGENDA = "%LEGENDA"


def reg(msg: str) -> None:
    LOG.append(msg)
    print(msg)


def tab_cfgs(df: pd.DataFrame, b: str, incluir_gr4h: bool = False) -> list[str]:
    tem = set(df[df["bacia"] == b]["config"])
    return [c for c in ORDEM if c in tem] + (["GR4H"] if incluir_gr4h and "GR4H" in tem else [])


def medias_anos(m: pd.DataFrame, b: str, c: str, col: str) -> tuple[dict[int, float], float]:
    s = m[(m["bacia"] == b) & (m["config"] == c)].set_index("ano")[col]
    por_ano = {int(a): float(v) for a, v in s.items()}
    vals = [v for v in por_ano.values() if math.isfinite(v)]
    return por_ano, (float(np.mean(vals)) if vals else float("nan"))


# ---------------------------------------------------------------------------------------------- S7


def tabela_s7(d: dict, m: pd.DataFrame) -> None:
    linhas = [r"\begin{table}[H]", LEGENDA, r"\centering", r"\small", r"\begin{tabular}{rlcccc}", r"\toprule",
              r"\# & Configuration & KGE & \(r\) & \(\alpha\) & \(\beta\) \\", r"\midrule"]
    maior = 0.0
    n_conf = 0
    for ib, b in enumerate(BACIAS):
        if ib:
            linhas.append(r"\midrule")
        linhas.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{NOME_BACIA[b]}}}}} \\")
        t3 = {x["config"]: x for x in d["tab3"][b]}
        for c in tab_cfgs(m, b):
            v = {col: medias_anos(m, b, c, col)[1] for col in ("kge", "r", "alpha", "beta")}
            if c in t3 and "kge" in t3[c]:
                dif = abs(v["kge"] - float(t3[c]["kge"]))
                maior = max(maior, dif)
                n_conf += 1
                if dif >= 1e-9:
                    reg(f"ATENCAO S7: {b} {c}: KGE {v['kge']!r} contra tab3 {t3[c]['kge']!r} (dif {dif:.2e})")
            else:
                reg(f"ATENCAO S7: {b} {c} sem kge na tab3 do JSON")
            linhas.append(f"{DEGRAU[c]} & {escapa(c)} & {num_tex(v['kge'], 2)} & {num_tex(v['r'], 2)} & "
                          f"{num_tex(v['alpha'], 2)} & {num_tex(v['beta'], 2)} \\\\")
    linhas += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (SAIDA / "tab_s7_kge.tex").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    reg(f"S7: KGE (media das sementes por ano, depois media dos anos) contra tab3[bacia][config]['kge']: {n_conf} configuracoes "
        f"conferidas, maior diferenca absoluta {maior:.3e} (limite 1e-9): {'OK' if maior < 1e-9 else 'FALHOU'}")


# ---------------------------------------------------------------------------------------------- S8

METRICAS_S8 = (("nse", "NSE", 2), ("lognse", "logNSE", 2), ("kge", "KGE", 2), ("pbias", "PBIAS (\\%)", 1),
               ("fhv", "FHV (\\%)", 1), ("flv", "FLV (\\%)", 1))


def tabela_s8(d: dict, m: pd.DataFrame) -> None:
    pca = d["por_config_ano"]
    out: list[str] = []
    letra = iter("abcdefghijkl")
    n_ast = n_dag = 0
    for b in BACIAS:
        anos = ANOS[b]
        cfgs = tab_cfgs(m, b, incluir_gr4h=True)
        rep = []   # células com semente reposta
        for c in cfgs:
            for a in anos:
                e = pca.get(b, {}).get(c, {}).get(str(a), {})
                for r in e.get("reposicoes", []) or []:
                    rep.append((c, a, r["semente"], r["reposta_por"]))
        for ik, (col, rot, nd) in enumerate(METRICAS_S8):
            nc = 2 + len(anos) + 1
            cab = rf"\textit{{({next(letra)}) {NOME_BACIA[b]}: {rot}}}"
            primeiro = not out   # painel (a): leva a legenda; os demais, "Table S8 (continued)" à direita do título
            L = [r"\begin{table}[H]"] + ([LEGENDA] if primeiro else []) + [
                 r"\centering", r"\small", r"\setlength{\tabcolsep}{4.5pt}",
                 r"\begin{tabular}{rl" + "r" * (len(anos) + 1) + "}", r"\toprule",
                 (rf"\multicolumn{{{nc}}}{{l}}{{{cab}}} \\" if primeiro else
                  rf"\multicolumn{{2}}{{l}}{{{cab}}} & \multicolumn{{{nc - 2}}}{{r}}{{\footnotesize Table S8 (continued)}} \\"),
                 r"\midrule",
                 r"\# & Configuration & " + " & ".join(str(a) for a in anos) + r" & Mean \\", r"\midrule"]
            for c in cfgs:
                if c == "GR4H":
                    L.append(r"\midrule")
                por_ano, media = medias_anos(m, b, c, col)
                cel = []
                for a in anos:
                    s = num_tex(por_ano.get(a, float("nan")), nd)
                    if c != "GR4H":
                        nsem = m[(m["bacia"] == b) & (m["config"] == c) & (m["ano"] == a)]["n_sementes"]
                        e = pca.get(b, {}).get(c, {}).get(str(a), {})
                        if len(nsem) and int(nsem.iloc[0]) < 3:
                            s += r"\(^{*}\)"
                            n_ast += 1
                        if e.get("reposicoes"):
                            s += r"\(^{\dagger}\)"
                            n_dag += 1
                    cel.append(s)
                rot_c = "ref." if c == "GR4H" else DEGRAU[c]
                L.append(f"{rot_c} & {escapa(c)} & " + " & ".join(cel) + f" & {num_tex(media, nd)} \\\\")
            L += [r"\bottomrule", r"\end{tabular}"]
            if ik == 0:
                uma = ", ".join(escapa(c) for c in sorted(SEM_VAZAO_UMA_SEMENTE[b]))
                nota = (rf"{{\footnotesize Mean over the seeds in each test year, then over the test years (column Mean). "
                        rf"\(^{{*}}\) One seed (42) per test year by design: {uma}. "
                        r"GR4H is deterministic, with a single calibration per fold. ")
                if rep:
                    partes = "; ".join(f"{escapa(c)} in {a}" for c, a, _, _ in rep)
                    sem = sorted({(s, p) for _, _, s, p in rep})
                    nota += (rf"\(^{{\dagger}}\) Seed {sem[0][0]} did not complete training and was replaced by seed {sem[0][1]} "
                             rf"({partes}); the cell is the mean over seeds 42, 44 and {sem[0][1]}. ")
                nota += r"The notes apply to the six tables of the catchment.}"
                # linha em branco: a nota abre parágrafo próprio, abaixo da tabela (antes ficava ao lado; Astra, item 5)
                L += ["", r"\smallskip", nota]
            L.append(r"\end{table}")
            out.append("\n".join(L))
    (SAIDA / "tab_s8_painel.tex").write_text("\n\n".join(out) + "\n", encoding="utf-8")
    reg(f"S8: 12 blocos gerados; celulas com asterisco (uma semente por desenho): {n_ast}; celulas com sinal de semente reposta: {n_dag} "
        f"(6 metricas x 3 celulas = 18 esperadas)")
    reg("S8: GR4H vem da propria painel_por_ano.csv (linhas config == GR4H, semente == media), nao foi preciso calcular do JSON")


# ---------------------------------------------------------------------------------------------- S11

CFG_S11 = ("LSTM", "LSTM_PETdist", "LSTM_DUH", "LSTM_DUH_SCS", "LSTM_DUH_SCS_PeOnly", "LSTM_DUH_Topmodel",
           "LSTM_DUH_Topmodel_PeOnly", "LSTM_DUH_Topmodel_PeDist", "LSTM_DUH_Topmodel_Baseflow", "Phys_DUH_SCS",
           "Phys_DUH_Topmodel", "GR4H")


def tabela_s11(d: dict, m: pd.DataFrame) -> None:
    rod = d["rodadas"] + d["extras_rodadas"]
    L = [r"\begin{table}[H]", LEGENDA, r"\centering", r"\small", r"\begin{tabular}{llrrc}", r"\toprule",
         r"Catchment & Configuration & FLV, Eq. S1 (\%) & FLV\(_{Y}\), Eq. S2 (\%) & Years \\", r"\midrule"]
    maior = 0.0
    for ib, b in enumerate(BACIAS):
        if ib:
            L.append(r"\midrule")
        t3 = {x["config"]: x for x in d["tab3"][b]}
        primeira = True
        for c in CFG_S11:
            if not ((m["bacia"] == b) & (m["config"] == c)).any():
                continue
            _, fm = medias_anos(m, b, c, "flv")
            py, fy = medias_anos(m, b, c, "flv_y")
            n_def = sum(math.isfinite(v) for v in py.values())
            n_anos = len(ANOS[b])
            if c in t3 and "flv" in t3[c]:
                maior = max(maior, abs(fm - float(t3[c]["flv"])))
            # sementes com flv_y indefinido nas rodadas (para o registro)
            nulos = [r for r in rod if r["bacia"] == b and r["nome"] == c and r["estado"] == "ok"
                     and r["metricas"].get("flv_y") is None]
            if nulos:
                reg(f"S11: {b} {c}: {len(nulos)} rodadas com flv_y indefinido")
            if n_def < n_anos:
                reg(f"S11: {b} {c}: FLV_Y definido em {n_def} de {n_anos} anos")
            rot = NOME_BACIA[b] if primeira else ""
            primeira = False
            L.append(f"{rot} & {escapa(c)} & {num_tex(fm, 1)} & {num_tex(fy, 1)} & {n_def}/{n_anos} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (SAIDA / "tab_s11_flv.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    reg(f"S11: FLV modificado conferido contra tab3[bacia][config]['flv']: maior diferenca absoluta {maior:.3e}")
    reg("S11: FLV_Y e a media dos anos de painel_por_ano (media das sementes em cada ano, sobre as sementes com valor definido)")


# ---------------------------------------------------------------------------------------------- S12

MARGENS = ("0.03", "0.035", "0.04", "0.047", "0.05", "0.055", "0.06")
ROTULOS = {"diff": "D", "eq": "E", "dm": "DM", "inc": "I"}
PT2EN = {"inconclusivo": "inc", "equivalência": "eq", "equivalencia": "eq", "diferença": "diff", "diferenca": "diff",
         "diferença dentro da margem": "dm", "diferenca dentro da margem": "dm"}


def leitura(d: dict, c: str, margem: str) -> str:
    lf = d["leituras_familia"][c]
    p = float(d["holm_familia_nse"]["p_ajustado_por_contraste"][c])
    medias = lf["medias_bacias"]
    mesmo = bool(lf["mesmo_sinal_nas_bacias"])
    dif = (p < 0.05) and mesmo
    sint = d["contrastes"][c]["por_metrica"]["nse"]["sintese"]["sensibilidade_inversao"][margem]
    mg = float(margem)
    eq = bool(sint) and all(abs(float(v)) <= mg for v in medias.values())
    if dif and eq:
        return "dm"
    if dif:
        return "diff"
    if eq:
        return "eq"
    return "inc"


def tost_bacia(d: dict, c: str, b: str, margem: str) -> str:
    """Equivalência por bacia pelo TOST (como a adaga da Tab. 4): 'E' se equivalente na margem, '--' se não."""
    pb = d["contrastes"][c]["por_metrica"]["nse"]["por_bacia"].get(b) or {}
    t = (pb.get("tost_sensibilidade") or {}).get(margem) or {}
    if margem == "0.047":
        assert bool(t.get("equivalente")) == bool((pb.get("tost") or {}).get("equivalente")), (c, b)
    return "E" if t.get("equivalente") else "--"


def curto(nome: str) -> str:
    """Nome sem os prefixos LSTM_DUH_ (híbridos roteados) e LSTM_ (controles), como na Tab. 4 do texto principal."""
    for pre in ("LSTM_DUH_", "LSTM_"):
        if nome.startswith(pre):
            return nome[len(pre):]
    return nome


def tabela_s12(d: dict) -> None:
    # F1 a F5 = C1 a C5 do JSON, como na Tab. 4 do texto principal (C1 a C3 da Tab. 1 são os controles)
    n = len(MARGENS)
    L = [r"\begin{table}[H]", LEGENDA, r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lll" + "c" * n + "}",
         r"\toprule",
         r"Contrast & A \(-\) B & Reading & \multicolumn{" + str(n) + r"}{c}{NSE margin (\(\pm\))} \\",
         r"\cmidrule(lr){4-" + str(3 + n) + "}",
         r" & & & " + " & ".join(f"{float(x):.3f}" for x in MARGENS) + r" \\", r"\midrule"]
    ok = True
    for i, c in enumerate(("C1", "C2", "C3", "C4", "C5")):
        f = "F" + c[1:]
        ct = d["contrastes"][c]
        comp = escapa(curto(ct["A"])) + r" \(-\) " + escapa(curto(ct["B"]))
        cel = [ROTULOS[leitura(d, c, mg)] for mg in MARGENS]
        ref = PT2EN.get(d["leituras_familia"][c]["categoria"])
        mine = leitura(d, c, "0.047")
        igual = ref == mine
        ok &= igual
        reg(f"S12: {f} ({c}) a 0.047: reproduzido '{mine}', leituras_familia '{d['leituras_familia'][c]['categoria']}' -> "
            f"{'OK' if igual else 'DIVERGE'}; leituras por margem: {dict(zip(MARGENS, cel))}")
        por_b = {b: [tost_bacia(d, c, b, mg) for mg in MARGENS] for b in BACIAS}
        reg(f"S12: {f} TOST por bacia: {por_b}")
        if i:
            L.append(r"\addlinespace")
        L.append(rf"{f} & {comp} & Preto & " + " & ".join(por_b["preto"]) + r" \\")
        L.append(r" & & Jacar\'e-Gua\c{c}u & " + " & ".join(por_b["jg"]) + r" \\")
        L.append(r" & & Synthesis & " + " & ".join(cel) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"", r"\smallskip",
          r"{\footnotesize Configuration names omit the prefix LSTM\_DUH\_ of the routed hybrids and LSTM\_ of the "
          r"controls. In each catchment: E, equivalent by the TOST within the margin; --, equivalence not established. In the "
          r"synthesis, the reading of the main text: D, difference; E, equivalence; DM, difference within the margin; "
          r"I, inconclusive.}",
          r"\end{table}"]
    (SAIDA / "tab_s12_margem.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    reg(f"S12: categoria a 0.047 reproduz leituras_familia nos 5 contrastes: {'OK' if ok else 'FALHOU'}")


def main() -> int:
    global SAIDA
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--saida" in sys.argv:
        from pathlib import Path
        SAIDA = Path(sys.argv[sys.argv.index("--saida") + 1])
        SAIDA.mkdir(parents=True, exist_ok=True)
    d, df, h = carregar()
    reg(f"SHA-256 do numeros_artigo.json: {h} (igual ao esperado)")
    m = media_painel(df)
    tabela_s7(d, m)
    tabela_s8(d, m)
    tabela_s11(d, m)
    tabela_s12(d)
    (SAIDA / "conferencias_tabelas.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
