"""Tabelas 3 e 4 do artigo (reescrita de 07/12/2026), geradas do numeros_artigo.json do consolida_cv.py.

Escrito pelo Claude Code (Opus 5.5) em 07/12/2026. Nenhum número digitado à mão: tudo sai do JSON, com o SHA-256
conferido contra o numeros_artigo.sha256 (o mesmo conferido pelo Fable e pelo Astra na revisão do P4).

Saída em texto_2026-12/tabelas_artigo/:
- tab3_cadeia.tex: Tab. 3, desempenho por bacia (degraus 1 a 13, controles C1 a C3, janela de 720 h e GR4H), com o
  ΔNSE pareado contra a LSTM e o IC90 em todas as linhas;
- tab4_contrastes.tex: Tab. 4, contrastes pareados: (a) NSE da família principal (F1 a F5, Holm na síntese), dos
  descritivos (D1 a D4) e do PeDist (PD1 e PD2); (b) logNSE e (c) |PBIAS| de julho a outubro da família;
- resumo_numeros_texto.md: os números que o texto cita, por contraste, métrica e bacia (para a revisão do Fable).
Os ids F1 a F5, D1 a D4 e PD1 e PD2 da Tab. 4 evitam a colisão com os controles C1 a C3 da Tab. 1 dos Métodos.

Uso (de texto_2026-12): python -B scripts/gera_tabelas_artigo.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

TEXTO = Path(__file__).resolve().parents[1]
RES = TEXTO.parent / "grade_cv_p1" / "resultados"
JSON = RES / "numeros_artigo.json"
SAIDA = TEXTO / "tabelas_artigo"
SHA_ESPERADO = "8338db0d4c2d4845f3ae52f01c9b2517680010d860b0d2917e7a273257738bb8"

BACIAS = (("preto", r"(a) Preto, Manuel Duarte (58585000)"),
          ("jg", r"(b) Jacar\'e-Gua\c{c}u, Gavi\~ao Peixoto (62776800)"))
# ordem e número dos degraus (Tab. 1 dos Métodos); os controles e a janela de 720 h depois
LINHAS = [
    ("1", "LSTM_Lumped_CalOnly"), ("2", "LSTM_Lumped_RainOnly"), ("3", "LSTM_Lumped"), ("4", "LSTM"),
    ("5", "LSTM_DUH"), ("6", "LSTM_DUH_Fixed"), ("7", "LSTM_DUH_SCS"), ("8", "LSTM_DUH_SCS_PeOnly"),
    ("9", "LSTM_DUH_Topmodel"), ("10", "LSTM_DUH_Topmodel_PeOnly"), ("11", "LSTM_DUH_Topmodel_Baseflow"),
    ("12", "Phys_DUH_SCS"), ("13", "Phys_DUH_Topmodel"),
    ("C1", "LSTM_PET"), ("C2", "LSTM_PETdist"), ("C3", "LSTM_DUH_Topmodel_PeDist"),
    ("720~h", "LSTM_L720"), ("720~h", "LSTM_PETdist_L720"),
    ("--", "GR4H"),
]
SEPARA_ANTES = {"C1", "GR4H"}  # \midrule antes destas linhas (controles; benchmark); a janela fica com os controles
CONTRASTES = [  # (id no artigo, id no JSON)
    ("F1", "C1"), ("F2", "C2"), ("F3", "C3"), ("F4", "C4"), ("F5", "C5"),
    ("D1", "D1"), ("D2", "D2"), ("D3", "D3"), ("D4", "D4"),
    ("PD1", "PD1"), ("PD2", "PD2"),
]
FAMILIA = ("C1", "C2", "C3", "C4", "C5")
LEITURA_EN = {"inconclusivo": "inconclusive", "equivalência": "equivalence", "diferença": "difference",
              "diferença dentro da margem": "difference within the margin"}


def tex(nome: str) -> str:
    return nome.replace("_", r"\_")


def num(x: float | None, casas: int = 2, sinal: bool = False) -> str:
    if x is None:
        return "--"
    s = f"{x:+.{casas}f}" if sinal else f"{x:.{casas}f}"
    if s.startswith("-"):
        s = "$-$" + s[1:]
    if s in ("+0." + "0" * casas, "$-$0." + "0" * casas):
        s = "0." + "0" * casas
    return s


def ic(inf: float | None, sup: float | None, casas: int = 3) -> str:
    def lim(v):
        if v is None:
            return "--"
        if v == float("inf"):
            return r"$+\infty$"
        if v == float("-inf"):
            return r"$-\infty$"
        return num(v, casas, sinal=True)
    return f"[{lim(inf)}, {lim(sup)}]"


def carrega() -> dict:
    bruto = JSON.read_bytes()
    sha = hashlib.sha256(bruto).hexdigest()
    sha_arq = (RES / "numeros_artigo.sha256").read_text(encoding="utf-8").split()[0]
    if sha != SHA_ESPERADO or sha_arq != SHA_ESPERADO:
        raise SystemExit(f"SHA-256 do JSON diferente do conferido: {sha} (arquivo .sha256: {sha_arq})")
    return json.loads(bruto.decode("utf-8"))


# Layout (revisão do Astra de 07/12, bloqueante 1): cada tabela em duas páginas paisagem, para caber na altura útil
# (o \textwidth, 345 pt) sem redução global; a 2ª página abre com "Table N (continued)" e repete o cabeçalho
CONTINUA = r"{\small Table~\ref{%s} (continued)\par}\vspace{4pt}"


def abre_pagina(legenda: str | None, rotulo: str, fonte: str, sep: str, colunas: str, cabecalho: list[str]) -> list[str]:
    """Abertura de uma página paisagem da tabela: legenda e rótulo (1ª página) ou "(continued)" (as seguintes)."""
    topo = ([r"\caption{" + legenda + "}", r"\label{" + rotulo + r"}\vspace{4pt}"] if legenda
            else [CONTINUA % rotulo])
    return ([r"\begin{landscape}", r"\begin{table}[H]", r"\centering",
             r"\renewcommand{\baselinestretch}{1}\selectfont"] + topo
            + [fonte, r"\setlength{\tabcolsep}{" + sep + "}", r"\renewcommand{\arraystretch}{1.0}",
               r"\begin{tabular}{" + colunas + "}", r"\toprule"] + cabecalho)


FECHA_TABULAR = [r"\bottomrule", r"\end{tabular}"]
FECHA_PAGINA = [r"\end{table}", r"\end{landscape}"]


def pilha(*linhas: str) -> str:
    """Cabeçalho em mais de uma linha, centrado e alinhado pela base."""
    return r"\begin{tabular}[b]{@{}c@{}}" + r"\\".join(linhas) + r"\end{tabular}"


def tab3(d: dict) -> tuple[str, list[str]]:
    por = {b: {e["config"]: e for e in d["tab3"][b]} for b, _ in BACIAS}
    difere, uma_semente = [], []
    legenda = (r"Test-year performance of the attribution chain, the information controls (C1 to C3), the 720~h "
               r"window and the GR4H benchmark, by catchment. Entries are means over the test years of the seed means "
               r"of each year; \(\Delta\)NSE is the mean of the seed-paired yearly effects against the LSTM (rung 4), "
               r"with its 90\% interval by inversion of the exact sign-permutation test and the number of test years "
               r"with a positive effect.")
    cab = [r"\# & Configuration & NSE & " + pilha("NSE", "(ens.)") + r" & logNSE & KGE & PBIAS & FHV & FLV & "
           + pilha(r"\(|\)PBIAS\(|\)", "Jul--Oct") + r" & \(\Delta\)NSE [90\% CI] & " + pilha("Years", r"\(>0\)") + r" \\"]
    linhas = []
    for n_b, (b, rotulo) in enumerate(BACIAS):
        if n_b:
            linhas += FECHA_TABULAR + FECHA_PAGINA
        linhas += abre_pagina(legenda if n_b == 0 else None, "tab:chain_perf", r"\fontsize{8}{9.6}\selectfont", "3pt",
                              "rlrrrrrrrrlc", cab)
        linhas.append(r"\midrule")
        anos = sorted({a for e in d["tab3"][b] for a in e.get("anos", [])})
        linhas.append(r"\multicolumn{12}{l}{\textit{" + rotulo + f", {len(anos)} test years, {anos[0]} to {anos[-1]}"
                      + r"}} \\")
        nse_lstm = por[b]["LSTM"]["nse"]
        for rung, cfg in LINHAS:
            e = por[b].get(cfg)
            if e is None:
                continue
            if rung in SEPARA_ANTES or cfg in SEPARA_ANTES:
                linhas.append(r"\cmidrule(l){1-12}")
            sem = e.get("sementes_por_ano") or []
            uma = cfg != "GR4H" and sem and max(len(s) if isinstance(s, list) else int(s) for s in sem) == 1
            ens = "--" if (cfg == "GR4H" or uma) else num(e.get("nse_conjunto"))
            if uma:
                uma_semente.append(f"{b}:{cfg}")
            if cfg == "LSTM":
                delta, anos_f = "reference", "--"
            else:
                delta = (num(e["delta_nse_lstm"], 3, sinal=True) + " "
                         + ic(e.get("ic90_inferior"), e.get("ic90_superior")))
                anos_f = f"{e['anos_favoraveis']}/{e['k_delta']}"
                dif_col = e["nse"] - nse_lstm
                if abs(e["delta_nse_lstm"] - dif_col) > 0.0005:
                    difere.append(f"{b}:{rung}:{cfg}: delta {e['delta_nse_lstm']:+.4f} contra diferença das colunas "
                                  f"{dif_col:+.4f}")
            nome = tex(cfg) + (" (benchmark)" if cfg == "GR4H" else "")
            linhas.append(" & ".join([
                rung, nome, num(e["nse"]), ens, num(e["lognse"]), num(e["kge"]),
                num(e["pbias"], 1, sinal=True), num(e["fhv"], 1, sinal=True), num(e["flv"], 1, sinal=True),
                num(e["abs_pbias_jul_out"], 1), delta, anos_f]) + r" \\")
    linhas += FECHA_TABULAR + [
        "",
        r"\smallskip",
        r"\begin{minipage}{0.95\linewidth}\scriptsize",
        r"\emph{NSE (ens.): NSE of the seed ensemble, the mean of the seeds' step-by-step estimates in each test year, "
        r"averaged over the years; a dash marks the rows with one seed per test year (rung 13 and, in the "
        r"Jacar\'e-Gua\c{c}u, C3), which have no ensemble, and the deterministic GR4H. PBIAS (negative for "
        r"underestimation), FHV (2\% highest flows), FLV (30\% lowest flows, in log) and the absolute PBIAS of July to "
        r"October (daily means) in percent. Because \(\Delta\)NSE pairs the seeds within each test year, it can "
        r"differ from the difference between NSE entries. Where a seed-43 run failed twice (Jacar\'e-Gua\c{c}u: rung 9 "
        r"in 2018, rungs 7 and 10 in 2019), seed 45 replaced it in both arms of every pair that used it and in the "
        r"mean of that year; seed 43 is kept wherever both arms completed with it. Rungs 11 to 13 are run in the Preto "
        r"only. The intervals of the rows outside the main family of contrasts are estimates, not tests.}",
        r"\end{minipage}",
    ] + FECHA_PAGINA
    return "\n".join(linhas) + "\n", difere + [f"uma semente: {u}" for u in uma_semente]


def celula_bacia(cm: dict, b: str, casas: int = 3) -> tuple[str, str, str, str]:
    """(média com a adaga, intervalo, anos favoráveis a A, p) de uma bacia; a média e o intervalo vão em duas linhas
    da tabela (revisão do Astra de 07/12: sem a redução global, a tabela não cabia na largura)."""
    pb = cm["por_bacia"].get(b)
    if not pb:
        return "--", "", "--", "--"
    i = pb["ic90"]
    marca = r"\(^{\dagger}\)" if (pb.get("tost") or {}).get("equivalente") else ""
    return (num(pb["media"], casas, sinal=True) + marca, ic(i.get("inferior"), i.get("superior"), casas),
            f"{pb['anos_favoraveis']}/{pb['k']}", num(pb["p"], 3))


def valores_efeitos(pb: dict) -> list[float]:
    """Efeitos anuais de uma bacia (lista de números, lista de dicts com 'efeito' ou dict ano -> efeito)."""
    ef = pb.get("efeitos_por_ano") or pb.get("efeitos")
    if isinstance(ef, dict):
        return [float(x) for x in ef.values()]
    return [float(e["efeito"] if isinstance(e, dict) else e) for e in ef]


def e_lista(itens: list[str]) -> str:
    """'A', 'A and B', 'A, B and C'."""
    return itens[0] if len(itens) == 1 else ", ".join(itens[:-1]) + " and " + itens[-1]


def curto(nome: str) -> str:
    """Nome sem os prefixos LSTM_DUH_ (híbridos roteados) e LSTM_ (controles), para caber na Tab. 4."""
    for pre in ("LSTM_DUH_", "LSTM_"):
        if nome.startswith(pre):
            return nome[len(pre):]
    return nome


def tab4(d: dict) -> tuple[str, list[str]]:
    c = d["contrastes"]
    holm = d["holm_familia_nse"]["p_ajustado_por_contraste"]
    leit = d["leituras_familia"]
    notas = []
    legenda = (r"Paired contrasts by catchment and in their synthesis: mean of the yearly effects (A minus B) above its "
               r"90\% permutation interval, years favoring A and unadjusted two-sided \(p\). Holm's procedure applies to "
               r"F1 to F5 in the NSE synthesis only; D1 to D4, PD1 and PD2 are descriptive.")
    anos_a = pilha("Years", "favoring A")
    cab = [r" & & \multicolumn{3}{c}{Preto} & \multicolumn{3}{c}{Jacar\'e-Gua\c{c}u} & \multicolumn{4}{c}{Synthesis} \\",
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-12}",
           r"Id & Contrast (A $-$ B) & Mean [90\% CI] & " + anos_a + r" & \(p\) & Mean [90\% CI] & " + anos_a
           + r" & \(p\) & Mean [90\% CI] & \(p\) & " + pilha(r"\(p\)", "Holm") + r" & Reading \\"]
    fonte, sep, colunas = r"\fontsize{7}{8.5}\selectfont", "3pt", "llccrccrcrrl"  # 7 pt: o 7,5 não existe na fonte (vira 7)
    linhas = abre_pagina(legenda, "tab:contrastes", fonte, sep, colunas, cab)

    def bloco(titulo: str, metrica: str, ids: list[tuple[str, str]], casas: int):
        linhas.append(r"\midrule")
        linhas.append(r"\multicolumn{12}{l}{\textit{" + titulo + r"}} \\")
        for idx, (art, cid) in enumerate(ids):
            if metrica == "nse" and art in ("D1", "PD1"):
                linhas.append(r"\cmidrule(l){1-12}")
            x = c[cid]
            cm = x["por_metrica"][metrica]
            pr, pr_i, pr_a, pr_p = celula_bacia(cm, "preto", casas)
            jg, jg_i, jg_a, jg_p = celula_bacia(cm, "jg", casas)
            s = cm["sintese"]
            si = s["ic90"]
            if s.get("uma_bacia_so"):
                sint, sint_i, sp = "--", "", "--"
            else:
                sint = num(s["estimativa_principal"], casas, sinal=True)
                sint_i = ic(si.get("inferior"), si.get("superior"), casas)
                sp = num(s["p_principal"], 3)
            if cid in FAMILIA and metrica == "nse":
                ph = num(holm[cid], 2)
                r = LEITURA_EN.get(leit[cid]["categoria"], leit[cid]["categoria"])
            elif cid in FAMILIA:
                ph = "--"
                cat = leit[cid]["equivalencia_outras_metricas"][metrica]["categoria"]
                r = LEITURA_EN.get(cat, cat)
            else:
                ph, r = "--", "--"
            # o contraste também em duas linhas: A na da média, "- B" na do intervalo
            linhas.append(" & ".join([art, tex(curto(x["A"])), pr, pr_a, pr_p, jg, jg_a, jg_p, sint, sp, ph, r]) + r" \\")
            linhas.append(" & ".join(["", r"$-$ " + tex(curto(x["B"])), pr_i, "", "", jg_i, "", "", sint_i, "", "", ""])
                          + r" \\[1pt]")

    bloco(r"(a) NSE (margin \(\pm\)0.047)", "nse", CONTRASTES, 3)
    fam = [(a, cid) for a, cid in CONTRASTES if cid in FAMILIA]
    # 2ª página: (b) e (c), com o cabeçalho repetido
    linhas.extend(FECHA_TABULAR + FECHA_PAGINA + abre_pagina(None, "tab:contrastes", fonte, sep, colunas, cab))
    bloco(r"(b) logNSE, main family (margin \(\pm\)0.035)", "lognse", fam, 3)
    bloco(r"(c) Absolute PBIAS of July to October, percentage points, main family (margin \(\pm\)8; negative favors "
          r"A)", "abs_pbias_jul_out", fam, 1)
    # Linhas com adaga (TOST t) cujo intervalo de permutação cruza a margem: só no Preto, onde, com cinco anos, o
    # intervalo de 90% é a amplitude dos efeitos anuais (piso do p 0,0625 < 0,10). Conferido aqui, não digitado.
    discord = {}
    for metrica, rot, ids in (("nse", "NSE", CONTRASTES), ("lognse", "logNSE", fam), ("abs_pbias_jul_out", "PBIAS", fam)):
        for art, cid in ids:
            for b in ("preto", "jg"):
                pb = c[cid]["por_metrica"][metrica]["por_bacia"].get(b)
                if not pb:
                    continue
                t = bool((pb.get("tost") or {}).get("equivalente"))
                v = bool((pb.get("equivalencia_inversao") or {}).get("equivalente"))
                if b == "preto":
                    ef = valores_efeitos(pb)
                    assert len(ef) == 5 and abs(pb["ic90"]["inferior"] - min(ef)) < 1e-9 \
                        and abs(pb["ic90"]["superior"] - max(ef)) < 1e-9, (art, metrica, "intervalo != amplitude")
                if t != v:
                    assert b == "preto" and t and not v, (art, metrica, b, t, v)
                    discord.setdefault(rot, []).append(art)
    frase_disc = ""
    if discord:
        partes = [e_lista(v) + " in " + k for k, v in discord.items()]
        frase_disc = (r" In the Preto, with five test years, the permutation interval is the range of the yearly "
                      r"effects, whereas the dagger rests on the t interval; " + e_lista(partes) + r" therefore carry the "
                      r"dagger although their permutation interval crosses the margin.")
    linhas += FECHA_TABULAR + [
        "",
        r"\smallskip",
        r"\begin{minipage}{0.95\linewidth}\scriptsize",
        r"\emph{Configuration names omit the prefix LSTM\_DUH\_ of the routed hybrids and LSTM\_ of the "
        r"controls. \(^{\dagger}\)Equivalent within the catchment by two one-sided t tests at the 0.05 level against the "
        r"margin of the panel, read as descriptive. In the synthesis, equivalence is read from the inverted "
        r"permutation interval (Section~\ref{sec:evaluation})." + frase_disc + r" Years favoring A counts the years in "
        r"which A is better than B: a higher NSE or logNSE, a lower absolute PBIAS. The smallest attainable \(p\) is "
        r"0.0625 in the Preto, "
        r"0.0156 in the Jacar\'e-Gua\c{c}u and 0.0039 in the synthesis. D3 exists in the Preto only. In the "
        r"Jacar\'e-Gua\c{c}u, PeDist has one seed (42) per test year, and the 2019 effects of F1, F3 to F5, D1 and D2 "
        r"and the 2018 effects of F2 and D2 use seed 45 in place of seed 43.}",
        r"\end{minipage}",
    ] + FECHA_PAGINA
    # conferências: anos favoráveis com a direção da métrica; TOST e inversão por bacia
    for art, cid in CONTRASTES:
        for metrica in ("nse", "lognse", "abs_pbias_jul_out"):
            cm = c[cid]["por_metrica"].get(metrica)
            if not cm:
                continue
            for b in ("preto", "jg"):
                pb = cm["por_bacia"].get(b)
                if not pb:
                    continue
                t = (pb.get("tost") or {}).get("equivalente")
                v = (pb.get("equivalencia_inversao") or {}).get("equivalente")
                if t != v:
                    notas.append(f"{art} {metrica} {b}: TOST {t} e inversão {v} discordam")
                if metrica == "abs_pbias_jul_out" and pb.get("direcao") != "menor_melhor":
                    notas.append(f"{art} {metrica} {b}: direção {pb.get('direcao')}")
    return "\n".join(linhas) + "\n", notas


def resumo(d: dict) -> str:
    c = d["contrastes"]
    out = ["# Números que o texto da reescrita cita (gerado por gera_tabelas_artigo.py; JSON conferido)\n",
           f"JSON: `{JSON}`, SHA-256 {SHA_ESPERADO}.\n"]
    for cid, x in c.items():
        out.append(f"## {cid}: {x['A']} menos {x['B']} ({x.get('tipo')})")
        for metrica in ("nse", "lognse", "abs_pbias_jul_out", "flv", "abs_flv_y", "fhv", "kge"):
            cm = x["por_metrica"].get(metrica)
            if not cm:
                continue
            partes = []
            for b in ("preto", "jg"):
                pb = cm["por_bacia"].get(b)
                if not pb:
                    continue
                i = pb.get("ic90") or {}
                t = (pb.get("tost") or {}).get("equivalente")
                partes.append(f"{b} {pb['media']:+.4f} [{(i.get('inferior') or float('nan')):+.4f}; "
                              f"{(i.get('superior') or float('nan')):+.4f}] {pb.get('anos_favoraveis')}/{pb.get('k')} "
                              f"p {pb.get('p')} TOST {t}")
            s = cm.get("sintese") or {}
            if s and not s.get("uma_bacia_so"):
                si = s.get("ic90") or {}
                partes.append(f"síntese {s['estimativa_principal']:+.4f} [{(si.get('inferior') or float('nan')):+.4f}; "
                              f"{(si.get('superior') or float('nan')):+.4f}] p {s.get('p_principal')}")
            out.append(f"- {metrica}: " + "; ".join(partes))
        out.append("")
    return "\n".join(out)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    d = carrega()
    SAIDA.mkdir(parents=True, exist_ok=True)
    t3, n3 = tab3(d)
    t4, n4 = tab4(d)
    (SAIDA / "tab3_cadeia.tex").write_text(t3, encoding="utf-8", newline="\n")
    (SAIDA / "tab4_contrastes.tex").write_text(t4, encoding="utf-8", newline="\n")
    (SAIDA / "resumo_numeros_texto.md").write_text(resumo(d), encoding="utf-8", newline="\n")
    print("Tab. 3: linhas em que o delta pareado difere da diferença das colunas e linhas de uma semente:")
    for n in n3:
        print("  " + n)
    print("Tab. 4: discordâncias entre TOST e inversão por bacia e direção do |PBIAS|:")
    for n in n4:
        print("  " + n)
    print(f"gravado em {SAIDA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
