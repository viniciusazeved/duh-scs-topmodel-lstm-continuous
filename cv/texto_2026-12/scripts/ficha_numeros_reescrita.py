"""Ficha de números da reescrita do Paper 1 (Resultados, Discussão, Conclusões e resumo), tirada só do numeros_artigo.json.

Fonte única: grade_cv_p1/resultados/numeros_artigo.json (gravado pelo consolida_cv.py sem --provisorio no P4 de 06/12).
A ficha sai em texto_2026-12/FICHA_NUMEROS_REESCRITA.md, com o SHA-256 do JSON no alto, em ponto decimal (como no
texto em inglês). Nada aqui é recalculado a partir das séries: só leitura e arredondamento do que o consolida gravou,
mais duas contas declaradas como pós-hoc (médias da Jacaré-Guaçu sem 2021 e amplitude dos anos), marcadas na ficha.
Uso (de texto_2026-12):
    python -B scripts/ficha_numeros_reescrita.py
"""
import hashlib
import json
import sys
from pathlib import Path

TEXTO = Path(__file__).resolve().parents[1]
JSON = TEXTO.parent / "grade_cv_p1" / "resultados" / "numeros_artigo.json"
SAIDA = TEXTO / "FICHA_NUMEROS_REESCRITA.md"
BACIAS = (("preto", "Preto"), ("jg", "Jacaré-Guaçu"))
METRICAS_FAMILIA = ("nse", "lognse", "abs_pbias_jul_out", "kge", "abs_flv", "abs_flv_y", "abs_fhv", "pbias")
METRICAS_DESCR = ("nse", "lognse", "abs_pbias_jul_out", "kge")


def f(x, casas=3, sinal=False):
    if x is None:
        return "n/d"
    s = f"{x:+.{casas}f}" if sinal else f"{x:.{casas}f}"
    return s.replace("-", "−") if s.startswith("-") or "-" in s else s


def ic(d, casas=3):
    if not d:
        return "n/d"
    return f"[{f(d.get('inferior'), casas, True)}; {f(d.get('superior'), casas, True)}]"


def linha_bacia(pb, casas=3):
    """Uma linha por bacia: média, IC90, anos favoráveis, p da permutação e, se houver, TOST e inversão."""
    partes = [f"{f(pb.get('media'), casas, True)} {ic(pb.get('ic90'), casas)}",
              f"{pb.get('anos_favoraveis')}/{pb.get('k')} anos fav."]
    if pb.get("p") is not None:
        partes.append(f"p {f(pb['p'], 4)} (piso {f(pb.get('piso'), 4)})")
    t = pb.get("tost")
    if t:
        partes.append(f"TOST p {f(t['p_tost'], 4)}, IC90 t [{f(t['ic'][0], casas, True)}; {f(t['ic'][1], casas, True)}], "
                      f"{'equivalente' if t['equivalente'] else 'não equivalente'}")
    e = pb.get("equivalencia_inversao")
    if e:
        partes.append(f"inversão: {e.get('rotulo')}")
    return "; ".join(partes)


def efeitos(pb, casas=3):
    return ", ".join(f"{a} {f(v, casas, True)}" for a, v in (pb.get("efeitos") or {}).items())


def secao_contraste(d, cid, metricas, out):
    c = d["contrastes"][cid]
    out.append(f"### {cid}: {c['A']} menos {c['B']} ({c['tipo']})\n")
    for m in metricas:
        pm = c["por_metrica"].get(m)
        if not pm:
            continue
        casas = 1 if "pbias" in m or "flv" in m or "fhv" in m else 3
        out.append(f"- {m}:")
        for b, nome in BACIAS:
            pb = pm["por_bacia"].get(b)
            if pb:
                out.append(f"  - {nome}: {linha_bacia(pb, casas)}")
                if m == "nse" or cid.startswith("I0"):
                    out.append(f"    - por ano: {efeitos(pb, casas)}")
        s = pm.get("sintese")
        if s and not s.get("uma_bacia_so"):
            e = s.get("equivalencia_inversao") or {}
            out.append(f"  - síntese: {f(s.get('estimativa_principal'), casas, True)} {ic(s.get('ic90'), casas)}; "
                       f"p {f(s.get('p_principal'), 4)} (piso {f(s.get('piso'), 4)}); média dos doze bacia-anos "
                       f"{f(s.get('media_doze'), casas, True)} (p {f(s.get('p_doze'), 4)}); inversão: {e.get('rotulo')}")
            sens = s.get("sensibilidade_inversao")
            if sens and m == "nse" and cid.startswith("C"):
                out.append("    - sensibilidade da margem (inversão, síntese): "
                           + ", ".join(f"{k}: {v.get('rotulo') if isinstance(v, dict) else v}" for k, v in sens.items()))
    out.append("")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    bruto = JSON.read_bytes()
    sha = hashlib.sha256(bruto).hexdigest()
    d = json.loads(bruto.decode("utf-8"))
    out = ["# Ficha de números da reescrita do Paper 1\n",
           f"Gerada por `scripts/ficha_numeros_reescrita.py` a partir de `grade_cv_p1/resultados/numeros_artigo.json` "
           f"(SHA-256 `{sha}`; provisório: {d['provisorio']}). Ponto decimal, como no inglês; efeitos com sinal; "
           "IC90 por inversão do teste de permutação de sinais, salvo onde diz TOST. Anos favoráveis: efeito a favor de A "
           "(maior NSE, logNSE e KGE; menor módulo nas métricas abs_). Contas pós-hoc estão marcadas.\n"]

    # Cobertura
    cob, prob = d["cobertura"], d["problemas"]
    out.append("## Cobertura\n")
    out.append(f"- rodadas na grade: {cob['rodadas_na_grade']}; falhas definitivas: {len(prob['falhas_definitivas'])}; "
               f"faltando {len(prob['faltando'])}; inválidas {len(prob['invalidas'])}; pares recusados {len(prob['pares_recusados'])}.")
    for fd in prob["falhas_definitivas"]:
        out.append(f"  - falha definitiva: {json.dumps(fd, ensure_ascii=False)[:200]}")
    out.append(f"- reposições ({len(d['reposicoes'])} entradas):")
    for r in d["reposicoes"]:
        out.append(f"  - {r.get('contraste', r.get('config', '?'))} {r.get('bacia')} {r.get('ano')}: semente "
                   f"{r.get('semente')} reposta por {r.get('reposta_por')} ({json.dumps(r, ensure_ascii=False)[:160]})")
    out.append("- extras: " + "; ".join(f"{k} " + ", ".join(f"{b} {v.get('ok', 0)}" for b, v in vv.items())
                                       for k, vv in cob["extras"].items()))
    t3c = d["conferencias"]["t3_nse_results_json"]
    out.append(f"- conferência T3: {t3c['n_rodadas']} rodadas, maior diferença de NSE {t3c['max_dif_nse']:.1e}.\n")

    # Família
    h = d["holm_familia_nse"]
    out.append("## Família principal (NSE, margem 0,047; Holm com m = 5 só na síntese)\n")
    out.append("- p da síntese e p de Holm: " + "; ".join(f"{c} {f(h['p'][c], 4)} -> {f(h['p_ajustado_por_contraste'][c], 3)}"
                                                       for c in h["contrastes"]))
    for cid, lf in d["leituras_familia"].items():
        outras = "; ".join(f"{m}: {v['categoria']} (médias {f(v['medias_bacias']['preto'], 3, True)} e "
                           f"{f(v['medias_bacias']['jg'], 3, True)})" for m, v in lf.get("equivalencia_outras_metricas", {}).items())
        out.append(f"- {cid}: categoria {lf['categoria']} (médias por bacia {f(lf['medias_bacias']['preto'], 3, True)} e "
                   f"{f(lf['medias_bacias']['jg'], 3, True)}; mesmo sinal: {lf['mesmo_sinal_nas_bacias']}); {outras}")
    out.append("")
    for cid in ("C1", "C2", "C3", "C4", "C5"):
        secao_contraste(d, cid, METRICAS_FAMILIA, out)

    # Pós-hoc: JG sem 2021
    out.append("## Pós-hoc (conta da ficha, não do consolida): Jacaré-Guaçu sem 2021, NSE\n")
    for cid in ("C1", "C2", "C3", "C4", "C5", "D1", "D2", "R1"):
        pb = d["contrastes"][cid]["por_metrica"]["nse"]["por_bacia"].get("jg")
        if pb:
            v = [x for a, x in pb["efeitos"].items() if a != "2021"]
            out.append(f"- {cid}: com 2021 {f(pb['media'], 3, True)}; sem 2021 {f(sum(v) / len(v), 3, True)} "
                       f"(efeito de 2021: {f(pb['efeitos'].get('2021'), 3, True)})")
    out.append("")

    out.append("## Descritivos com p sem ajuste (D1 a D4) e PeDist (PD1 e PD2)\n")
    for cid in ("D1", "D2", "D3", "D4", "PD1", "PD2"):
        secao_contraste(d, cid, METRICAS_DESCR, out)
    for b, nome in BACIAS:
        p = d["pedist"][b]
        out.append(f"- PeDist {nome}: perto do PeOnly (PD1) {p['perto_do_peonly_PD1']}; perto do Topmodel (PD2) "
                   f"{p['perto_do_topmodel_PD2']}; sementes por ano {p['sementes_por_ano']} (rótulo causal do consolida fora do texto, R44)")
    out.append("")

    out.append("## Descritivos sem p no texto (degraus, roteamento, controles, janela de 720 h) e I0\n")
    for cid in ("G1", "G2", "G3", "R1", "R2", "E2", "J1", "J2", "I0_volume", "I0_memoria"):
        secao_contraste(d, cid, ("nse", "lognse", "abs_pbias_jul_out"), out)

    # Tab. 3
    out.append("## Tab. 3 por bacia (média dos anos das médias das sementes; Δ pareado contra a LSTM)\n")
    for b, nome in BACIAS:
        out.append(f"### {nome}\n")
        out.append("| config | grupo | sementes/ano | n | NSE | NSE ens. | logNSE | KGE | PBIAS | FHV | FLV | abs PBIAS jul-out | Δ NSE [IC90] | fav. |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for t in d["tab3"][b]:
            dl = t.get("delta_nse_lstm")
            dtxt = "ref." if t["config"] == "LSTM" else (f"{f(dl, 3, True)} [{f(t.get('ic90_inferior'), 3, True)}; "
                                                          f"{f(t.get('ic90_superior'), 3, True)}]" if dl is not None else "n/d")
            fav = f"{t.get('anos_favoraveis')}/{t.get('k_delta')}" if dl is not None and t["config"] != "LSTM" else ""
            out.append(f"| {t['config']} | {t['grupo']} | {t['sementes_por_ano']} | {t['n_rodadas']} | {f(t['nse'])} | "
                       f"{f(t.get('nse_conjunto'))} | {f(t.get('lognse'))} | {f(t.get('kge'))} | {f(t.get('pbias'), 1, True)} | "
                       f"{f(t.get('fhv'), 1, True)} | {f(t.get('flv'), 1, True)} | {f(t.get('abs_pbias_jul_out'), 1)} | {dtxt} | {fav} |")
        out.append("")

    # Painel por ano
    out.append("## NSE por configuração e ano (média das sementes)\n")
    for b, nome in BACIAS:
        pca = d["por_config_ano"][b]
        anos = sorted({a for cfg in pca.values() for a in cfg})
        out.append(f"### {nome}\n")
        out.append("| config | " + " | ".join(anos) + " |")
        out.append("|---|" + "---|" * len(anos))
        for cfg, por_ano in pca.items():
            cel = []
            for a in anos:
                x = por_ano.get(a)
                cel.append(f(x["metricas"].get("nse")) if x and x.get("metricas") else "")
            out.append(f"| {cfg} | " + " | ".join(cel) + " |")
        out.append("")

    # Parâmetros aprendidos
    pa = d["parametros_aprendidos"]
    out.append("## Parâmetros aprendidos (resumo por bacia e configuração)\n")
    for b, nome in BACIAS:
        out.append(f"### {nome}\n")
        for cfg, params in pa["resumo_por_bacia_e_config"][b].items():
            desc = "; ".join(f"{p}: n {v.get('n')}, mediana {f(v.get('mediana'))}, [{f(v.get('minimo'))}; {f(v.get('maximo'))}]"
                             for p, v in params.items() if isinstance(v, dict) and "mediana" in v)
            out.append(f"- {cfg}: {desc}")
        out.append("")
    out.append(f"- Jacaré-Guaçu, s_tc acima de 2,8: {len(pa['jg_s_tc_acima_de_2_8'])} rodadas")
    for r in pa["jg_s_tc_acima_de_2_8"]:
        out.append(f"  - {r['id']}: s_tc {f(r['s_tc'])}, massa fora de 240 h (ponderada pela área) {f(r['massa_fora_240h_ponderada_area'])}")
    out.append("")

    SAIDA.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"gravado {SAIDA} ({len(out)} linhas); SHA-256 do JSON {sha[:16]}…")
    return 0


if __name__ == "__main__":
    sys.exit(main())
