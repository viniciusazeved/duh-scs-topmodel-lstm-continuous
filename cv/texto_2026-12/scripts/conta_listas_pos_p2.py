"""Conta as rodadas das listas da grade (só as listas, nenhuma métrica) por bacia, camada, configuração, janela e semente.

Lê grade_cv_p1/listas/preto.json, jg.json e cortadas.json (cortes do portão P2, 03/12/2026 10:00:36) e imprime, por
bacia: configuração, janela (lookback), camada, sementes e folds, e o total; depois, as cortadas por corte e bacia.
Serve para o texto declarar as sementes por bacia e por família (Métodos 3.5 e Tab. 2) sem ler resultado.
Uso (de texto_2026-12):
    python -B scripts/conta_listas_pos_p2.py
"""
import json
from collections import defaultdict
from pathlib import Path

LISTAS = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao\grade_cv_p1\listas")


def rodadas(nome):
    dados = json.loads((LISTAS / f"{nome}.json").read_text(encoding="utf-8"))
    return dados["rodadas"] if isinstance(dados, dict) else dados


def resumo(rods, rotulo):
    grupos = defaultdict(lambda: {"sementes": set(), "folds": set(), "n": 0, "camadas": set()})
    for r in rods:
        chave = (r.get("bacia"), r.get("config"), r.get("lookback"))
        g = grupos[chave]
        g["sementes"].add(r.get("seed"))
        g["folds"].add(r.get("fold"))
        g["camadas"].add(str(r.get("camada")))
        g["n"] += 1
    print(f"== {rotulo}: {len(rods)} rodadas")
    for (bacia, config, lb), g in sorted(grupos.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]), str(kv[0][2]))):
        print(f"  {bacia} | {config} | lookback {lb} | camada {','.join(sorted(g['camadas']))} | "
              f"sementes {sorted(g['sementes'])} | folds {sorted(g['folds'])} | n {g['n']}")


def main():
    for nome in ("preto", "jg"):
        resumo(rodadas(nome), nome)
    dados = json.loads((LISTAS / "cortadas.json").read_text(encoding="utf-8"))
    cortadas = dados["rodadas"] if isinstance(dados, dict) and "rodadas" in dados else dados
    chaves = sorted({k for r in cortadas for k in r})
    print(f"== cortadas: {len(cortadas)} rodadas; campos: {chaves}")
    # o id é "<bacia>/<...>/<config>/seed<N>"; a configuração é o penúltimo campo, a semente o último
    por = defaultdict(lambda: {"n": 0, "sementes": set(), "folds": set()})
    for r in cortadas:
        partes = r["id"].split("/")
        config = partes[-2]
        semente = partes[-1]
        fold = next((p for p in partes if p.startswith("fold_")), "?")
        meio = "/".join(partes[1:-2])
        g = por[(r.get("bacia"), r.get("corte"), meio if not meio.startswith("fold_") else "fold", config, r.get("quando"))]
        g["n"] += 1
        g["sementes"].add(semente)
        g["folds"].add(fold)
    for k, g in sorted(por.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        print(f"  bacia {k[0]} | corte {k[1]} | {k[2]} | {k[3]} | quando {k[4]} | sementes {sorted(g['sementes'])} | "
              f"folds {len(g['folds'])} | n {g['n']}")


if __name__ == "__main__":
    main()
