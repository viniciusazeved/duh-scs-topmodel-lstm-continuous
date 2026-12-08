"""Gera numeros_si_reescrita.md (números para as leituras do SI) e dispersao_nse_por_ano.csv (insumo da Fig. S2).

Uso: uv run --no-project --with pandas --with numpy python numeros_si_reescrita.py
Fontes (só leitura): numeros_artigo.json (SHA-256 conferido) e painel_por_ano.csv. Nada digitado à mão.
"""
from __future__ import annotations

import collections
import math
import sys

import numpy as np
import pandas as pd

from si_comum import ANOS, BACIAS, NOME_BACIA_TXT, ORDEM, PASTA_SI, carregar, media_painel, num_md

MD: list[str] = []


def w(s: str = "") -> None:
    MD.append(s)


def tabela_md(cab: list[str], linhas: list[list[str]]) -> None:
    w("| " + " | ".join(cab) + " |")
    w("|" + "|".join(["---"] * len(cab)) + "|")
    for l in linhas:
        w("| " + " | ".join(str(x) for x in l) + " |")
    w()


def idx_rodadas(d: dict) -> dict:
    return {(r["bacia"], int(r["ano"]), r["nome"], r["semente"]): r for r in d["rodadas"] + d["extras_rodadas"]}


# ------------------------------------------------------------------------------------------------ S8


def s8(d: dict) -> None:
    w("## S8. Lotes pulados, rodadas repetidas e sementes repostas")
    w()
    lp = d["lotes_pulados"]
    w(f"Chave `lotes_pulados`: rodadas com lote pulado acima do limite de {lp['limite']:.0%} da época = {len(lp['rodadas_com_lote_pulado'])} "
      f"({lp['rodadas_com_lote_pulado'] or 'nenhuma'}).")
    w()
    linhas = []
    falhas_det = []
    for b in BACIAS:
        for grupo in ("grade (cadeia)", "ABC", "I0", "GR4H"):
            rs = []
            for r in d["rodadas"] + d["extras_rodadas"]:
                if r["bacia"] != b:
                    continue
                nome = r["nome"]
                g = ("ABC" if nome.startswith("ABC_") else "I0" if nome.startswith("I0_") else "GR4H" if nome == "GR4H"
                     else "grade (cadeia)")
                if g == grupo:
                    rs.append(r)
            if not rs:
                continue
            pul = sum(sum(r.get("lotes_pulados_por_epoca") or []) for r in rs)
            tot = sum(sum(r.get("lotes_total_por_epoca") or []) for r in rs)
            com_pulo = sum(1 for r in rs if sum(r.get("lotes_pulados_por_epoca") or []) > 0)
            fmax = max((r.get("fracao_pulada_max") or 0.0) for r in rs)
            rep_ok = sum(1 for r in rs if r["estado"] == "ok" and (r.get("n_falhas") or 0) > 0)
            falhou = [r for r in rs if r["estado"] != "ok"]
            nf = collections.Counter(r.get("n_falhas") or 0 for r in rs)
            linhas.append([NOME_BACIA_TXT[b], grupo, len(rs), pul, tot, com_pulo, f"{fmax:.4f}", rep_ok, len(falhou), dict(sorted(nf.items()))])
            falhas_det += [(b, grupo, r["id"], r["estado"], r.get("n_falhas"), r.get("motivos")) for r in falhou]
    tabela_md(["Bacia", "Grupo", "Rodadas", "Lotes pulados (soma)", "Lotes totais (soma)", "Rodadas com algum lote pulado",
               "Maior fração pulada numa época", "Rodadas ok com falha anterior (repetidas)", "Falhas definitivas",
               "Distribuição de n_falhas"], linhas)
    w("Falhas definitivas (estado diferente de ok):")
    for x in falhas_det:
        w(f"- {NOME_BACIA_TXT[x[0]]}, {x[1]}: `{x[2]}`, estado {x[3]}, n_falhas {x[4]}, motivos {x[5]}")
    w()
    w("Sementes repostas (chave `reposicoes`): na grade e nos contrastes da família, a semente 43 foi trocada pela 45 nos dois braços do par.")
    rep_cfg = [r for r in d["reposicoes"] if "config" in r]
    rep_con = [r for r in d["reposicoes"] if "contraste" in r]
    w(f"- Por configuração e célula ({len(rep_cfg)}): " + "; ".join(f"{r['config']} {NOME_BACIA_TXT[r['bacia']]} {r['ano']} (semente {r['semente']} por {r['reposta_por']})" for r in rep_cfg))
    w(f"- Por contraste ({len(rep_con)} linhas): " + "; ".join(f"{r['contraste']} {NOME_BACIA_TXT[r['bacia']]} {r['ano']} ({', '.join(r.get('falhou', []))})" for r in rep_con))
    w("- Extras (ABC, I0): nenhuma semente reposta na chave `reposicoes`; o I0 da JG em 2019 tem duas sementes (ver seção I0).")
    w()
    cob = d["cobertura"]
    w("Cobertura (chave `cobertura`): rodadas na grade = " + str(cob["rodadas_na_grade"]) + "; extras: "
      + "; ".join(f"{k} " + ", ".join(f"{NOME_BACIA_TXT[b]} {v}" for b, v in sorted(x.items())) for k, x in sorted(cob["extras"].items())))
    w()


# ------------------------------------------------------------------------------------------------ S2

SEM_ANOS = (2019, 2022)


def s2(d: dict) -> None:
    w("## S2. Sensibilidade descritiva sem os anos de teste 2019 e 2022 da JG (NSE, contrastes C1 a C5)")
    w()
    w("Média da JG sem esses dois anos (5 anos restantes), anos favoráveis (efeito de NSE maior que zero) e síntese descritiva = média entre "
      "a média do Preto (inalterada, 5 anos) e a média da JG reduzida. Os efeitos por ano vêm de `contrastes[C].por_metrica.nse.por_bacia`.")
    w()
    linhas = []
    for c in ("C1", "C2", "C3", "C4", "C5"):
        ct = d["contrastes"][c]
        pb = ct["por_metrica"]["nse"]["por_bacia"]
        ef_jg = {int(a): v for a, v in pb["jg"]["efeitos"].items()}
        ef_pr = {int(a): v for a, v in pb["preto"]["efeitos"].items()}
        m_pr = float(np.mean(list(ef_pr.values())))
        m_jg_full = float(np.mean(list(ef_jg.values())))
        rest = {a: v for a, v in ef_jg.items() if a not in SEM_ANOS}
        m_jg = float(np.mean(list(rest.values())))
        fav = sum(v > 0 for v in rest.values())
        fav_full = sum(v > 0 for v in ef_jg.values())
        sint_full = (m_pr + m_jg_full) / 2
        sint = (m_pr + m_jg) / 2
        linhas.append([f"{c} ({ct['A']} contra {ct['B']})", num_md(m_pr), num_md(m_jg_full), f"{fav_full} de {len(ef_jg)}", num_md(m_jg),
                       f"{fav} de {len(rest)}", num_md(sint_full), num_md(sint),
                       "; ".join(f"{a}: {num_md(v)}" for a, v in sorted(rest.items()))])
        # conferência da síntese completa contra o JSON
        est = ct["por_metrica"]["nse"]["sintese"]["estimativa_principal"]
        if abs(est - sint_full) > 1e-9:
            w(f"ATENCAO: {c}: média de médias {sint_full} difere de estimativa_principal {est}")
    tabela_md(["Contraste", "Média Preto", "Média JG (7 anos)", "Anos favoráveis JG (7)", "Média JG sem 2019 e 2022", "Anos favoráveis JG sem 2019 e 2022",
               "Síntese descritiva com os 7 anos", "Síntese descritiva sem 2019 e 2022", "Efeitos da JG nos 5 anos restantes"], linhas)
    w("A síntese com os 7 anos coincide com `estimativa_principal` do JSON nos cinco contrastes (conferido a 1e-9).")
    w()


# ------------------------------------------------------------------------------------------------ S6


def s6(m: pd.DataFrame) -> None:
    w("## S6. GR4H contra a LSTM (degrau 4) e a LSTM_Lumped (degrau 3), por bacia e ano de teste")
    w()
    w("Valores de `painel_por_ano.csv` (média das sementes em cada ano; GR4H é determinístico, uma calibração por fold). FHV e FLV em %.")
    w()
    for b in BACIAS:
        linhas = []
        cont = {"LSTM": 0, "LSTM_Lumped": 0}
        for a in ANOS[b]:
            def g(c, col):
                x = m[(m["bacia"] == b) & (m["config"] == c) & (m["ano"] == a)][col]
                return float(x.iloc[0]) if len(x) else float("nan")
            gr = {k: g("GR4H", k) for k in ("nse", "fhv", "flv")}
            ls = {k: g("LSTM", k) for k in ("nse", "fhv", "flv")}
            lu = {k: g("LSTM_Lumped", k) for k in ("nse", "fhv", "flv")}
            cont["LSTM"] += gr["nse"] > ls["nse"]
            cont["LSTM_Lumped"] += gr["nse"] > lu["nse"]
            linhas.append([a] + [num_md(x, 3 if k == "nse" else 1) for z in (gr, ls, lu) for k, x in z.items()])
        cab = ["Ano"] + [f"{c} {k.upper()}" for c in ("GR4H", "LSTM", "LSTM_Lumped") for k in ("nse", "fhv", "flv")]
        w(f"### {NOME_BACIA_TXT[b]}")
        w()
        # média dos anos
        mm = ["Média"]
        for c in ("GR4H", "LSTM", "LSTM_Lumped"):
            for k in ("nse", "fhv", "flv"):
                x = m[(m["bacia"] == b) & (m["config"] == c)][k]
                mm.append(num_md(float(x.mean()), 3 if k == "nse" else 1))
        linhas.append(mm)
        tabela_md(cab, linhas)
        n = len(ANOS[b])
        w(f"Anos em que o NSE do GR4H é maior que o da LSTM: {cont['LSTM']} de {n}; maior que o da LSTM_Lumped: {cont['LSTM_Lumped']} de {n}.")
        w()


# ------------------------------------------------------------------------------------------------ I0


def i0(d: dict, idx: dict, m: pd.DataFrame) -> None:
    w("## I0: NSE e logNSE por bacia e ano de teste dos três braços (média das sementes)")
    w()
    arms = ("I0_padrao", "I0_nivel", "I0_transportado")
    for b in BACIAS:
        linhas = []
        for a in ANOS[b]:
            lin = [a]
            for arm in arms:
                rs = [r for s in (42, 43, 44, 45, 46) if (r := idx.get((b, a, arm, s))) and r["estado"] == "ok"]
                if not rs:
                    lin += ["n/d", "n/d", "-"]
                    continue
                nse = float(np.mean([r["metricas"]["nse"] for r in rs]))
                lg = float(np.mean([r["metricas"]["lognse"] for r in rs]))
                x = m[(m["bacia"] == b) & (m["config"] == arm) & (m["ano"] == a)]
                if len(x) and (abs(float(x["nse"].iloc[0]) - nse) > 1e-9 or abs(float(x["lognse"].iloc[0]) - lg) > 1e-9):
                    w(f"ATENCAO: {b} {a} {arm}: média das rodadas difere do painel")
                lin += [num_md(nse), num_md(lg), ",".join(str(r["semente"]) for r in rs)]
            linhas.append(lin)
        mm = ["Média"]
        for arm in arms:
            x = m[(m["bacia"] == b) & (m["config"] == arm)]
            mm += [num_md(float(x["nse"].mean())), num_md(float(x["lognse"].mean())), f"{len(x)} anos"]
        linhas.append(mm)
        w(f"### {NOME_BACIA_TXT[b]}")
        w()
        tabela_md(["Ano"] + [f"{arm} {k}" for arm in arms for k in ("NSE", "logNSE", "sementes")], linhas)
    w("Na JG em 2019 falta a semente 43 nos três braços (duas sementes na célula: ver coluna de sementes).")
    w()


# ------------------------------------------------------------------------------------------------ dispersão


def dispersao(d: dict, idx: dict) -> None:
    w("## Dispersão entre sementes: desvio-padrão amostral (ddof = 1) do NSE de teste entre as sementes de cada ano")
    w()
    w("Sementes de cada célula = as usadas por `por_config_ano` (inclui a reposição 43 por 45). Média e mediana sobre os anos de teste. "
      "Configurações com uma semente por desenho (degrau 13 no Preto, PeDist na JG) ficam fora.")
    w()
    pca = d["por_config_ano"]
    reg = []
    for b in BACIAS:
        linhas = []
        for c in ORDEM:
            if c not in pca.get(b, {}):
                continue
            sds, sds_log = [], []
            for a in ANOS[b]:
                e = pca[b][c].get(str(a))
                if not e:
                    continue
                nse = [idx[(b, a, c, s)]["metricas"]["nse"] for s in e["sementes"] if (b, a, c, s) in idx]
                lg = [idx[(b, a, c, s)]["metricas"]["lognse"] for s in e["sementes"] if (b, a, c, s) in idx]
                if len(nse) >= 2:
                    sd = float(np.std(nse, ddof=1))
                    sds.append((a, sd))
                    sds_log.append(float(np.std(lg, ddof=1)))
                    reg.append({"bacia": b, "config": c, "ano": a, "n_sementes": len(nse), "sementes": ",".join(map(str, e["sementes"])), "sd_nse": sd})
            if sds:
                v = [x for _, x in sds]
                linhas.append([c, len(sds), num_md(float(np.mean(v)), 4), num_md(float(np.median(v)), 4), num_md(min(v), 4),
                               num_md(max(v), 4), num_md(float(np.mean(sds_log)), 4)])
        w(f"### {NOME_BACIA_TXT[b]}")
        w()
        tabela_md(["Configuração", "Anos", "Média dos DP", "Mediana dos DP", "Mínimo", "Máximo", "Média dos DP do logNSE"], linhas)
    pd.DataFrame(reg).to_csv(PASTA_SI / "dispersao_nse_por_ano.csv", index=False, encoding="utf-8")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d, df, h = carregar()
    m = media_painel(df)
    idx = idx_rodadas(d)
    w("# Números para as leituras do SI (reescrita)")
    w()
    w(f"Gerado por `numeros_si_reescrita.py` a partir de `numeros_artigo.json` (SHA-256 {h}, conferido) e `painel_por_ano.csv`. Nenhum número digitado à mão.")
    w()
    s8(d)
    s2(d)
    s6(m)
    i0(d, idx, m)
    dispersao(d, idx)
    (PASTA_SI / "numeros_si_reescrita.md").write_text("\n".join(MD) + "\n", encoding="utf-8")
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
