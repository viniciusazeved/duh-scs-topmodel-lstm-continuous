"""Complemento da ficha de números da reescrita: dispersão entre sementes e tempo de treino.

Fontes (só leitura):
- grade_cv_p1/resultados/numeros_artigo.json (lista `rodadas`: métricas de cada rodada válida);
- grade_cv_p1/runs/<bacia>/fold_<ano>/<config>/seed<semente>/results.json (epoch_time_median_s, epochs_trained,
  gpu_name), só das rodadas válidas da grade (as do JSON).

Dispersão entre sementes (descritiva, Métodos l. 152): em cada bacia, configuração e ano de teste com mais de uma
semente, o desvio-padrão amostral (ddof = 1) do NSE (e do logNSE) entre as sementes daquele ano; a ficha dá a média e a
mediana desses desvios sobre os anos, e em quantos anos o desvio da configuração ficou abaixo do da LSTM no mesmo ano.
Tempo: mediana, sobre as rodadas de cada configuração e bacia, da mediana do tempo por época de cada rodada; razão contra
a LSTM da mesma bacia (cada bacia roda em uma placa só: Preto na RTX 3000 e JG na RTX 2000). Épocas: média de
epochs_trained sobre as rodadas da grade (incluídas as 25 de paciência).
Saída: texto_2026-12/FICHA_NUMEROS_EXTRA.md.
"""
import hashlib
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

TEXTO = Path(__file__).resolve().parents[1]
GRADE = TEXTO.parent / "grade_cv_p1"
JSON = GRADE / "resultados" / "numeros_artigo.json"
RUNS = GRADE / "runs"
SAIDA = TEXTO / "FICHA_NUMEROS_EXTRA.md"
BACIAS = (("preto", "Preto"), ("jg", "Jacaré-Guaçu"))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    bruto = JSON.read_bytes()
    d = json.loads(bruto.decode("utf-8"))
    out = ["# Complemento da ficha: dispersão entre sementes e tempo de treino\n",
           f"Gerado por `scripts/ficha_extra_reescrita.py`; JSON SHA-256 `{hashlib.sha256(bruto).hexdigest()}`. "
           "Descritivo, sem teste.\n"]

    # rodadas válidas da grade (sem extras), por bacia/config/ano
    por = defaultdict(lambda: defaultdict(dict))
    for r in d["rodadas"]:
        if r.get("estado") != "ok" or r.get("extra"):
            continue
        m = r.get("metricas") or {}
        por[(r["bacia"], r["nome"])][r["ano"]][r["semente"]] = m

    out.append("## Dispersão entre sementes (DP amostral por ano; média e mediana sobre os anos)\n")
    for b, nome in BACIAS:
        out.append(f"### {nome}\n")
        out.append("| config | anos com >1 semente | DP NSE média | DP NSE mediana | DP logNSE média | anos com DP NSE < DP da LSTM |")
        out.append("|---|---|---|---|---|---|")
        sd_lstm = {}
        for ano, sem in por[(b, "LSTM")].items():
            v = [m["nse"] for m in sem.values() if m.get("nse") is not None]
            if len(v) > 1:
                sd_lstm[ano] = st.stdev(v)
        configs = sorted({c for (bb, c) in por if bb == b}, key=lambda c: c)
        for c in configs:
            sd_nse, sd_log, abaixo, comp = [], [], 0, 0
            for ano, sem in sorted(por[(b, c)].items()):
                v = [m["nse"] for m in sem.values() if m.get("nse") is not None]
                w = [m["lognse"] for m in sem.values() if m.get("lognse") is not None]
                if len(v) > 1:
                    s = st.stdev(v)
                    sd_nse.append(s)
                    if ano in sd_lstm and c != "LSTM":
                        comp += 1
                        abaixo += s < sd_lstm[ano]
                if len(w) > 1:
                    sd_log.append(st.stdev(w))
            if not sd_nse:
                out.append(f"| {c} | 0 | n/d | n/d | n/d | n/d |")
                continue
            out.append(f"| {c} | {len(sd_nse)} | {st.mean(sd_nse):.3f} | {st.median(sd_nse):.3f} | "
                       f"{st.mean(sd_log):.3f} | {abaixo}/{comp} |")
        out.append("")

    out.append("## Tempo por época e épocas até a parada (rodadas válidas da grade)\n")
    tempos = defaultdict(list)
    epocas = []
    gpus = defaultdict(set)
    faltou = 0
    for r in d["rodadas"]:
        if r.get("estado") != "ok" or r.get("extra"):
            continue
        p = RUNS / r["bacia"] / f"fold_{r['ano']}" / r["nome"] / f"seed{r['semente']}" / "results.json"
        if not p.exists():
            faltou += 1
            continue
        rj = json.loads(p.read_text(encoding="utf-8"))
        tempos[(r["bacia"], r["nome"])].append(rj.get("epoch_time_median_s"))
        epocas.append(rj.get("epochs_trained"))
        gpus[r["bacia"]].add(rj.get("gpu_name"))
    out.append(f"- results.json não achados: {faltou}")
    out.append(f"- épocas: média {st.mean(epocas):.1f}, mediana {st.median(epocas):.0f}, mínimo {min(epocas)}, "
               f"máximo {max(epocas)} (n = {len(epocas)})")
    for b, nome in BACIAS:
        out.append(f"\n### {nome} (placas: {', '.join(sorted(g for g in gpus[b] if g))})\n")
        base = st.median([t for t in tempos[(b, "LSTM")] if t])
        out.append("| config | n | mediana do tempo por época (s) | razão contra a LSTM |")
        out.append("|---|---|---|---|")
        for (bb, c), ts in sorted(tempos.items()):
            if bb != b:
                continue
            ts = [t for t in ts if t]
            med = st.median(ts)
            out.append(f"| {c} | {len(ts)} | {med:.1f} | {med / base:.1f} |")
    SAIDA.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"gravado {SAIDA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
