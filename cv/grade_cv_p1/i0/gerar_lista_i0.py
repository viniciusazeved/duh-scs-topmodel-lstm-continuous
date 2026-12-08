"""Gera as rodadas "cmd" do I0 para o executor da grade: uma por checkpoint do LSTM_DUH_Topmodel_PeOnly.

Escrito em 02/12/2026 pelo Claude Code (Opus 5.5). Não mexe em listas/: grava em i0/listas_i0/, por bacia, dois
arquivos (ou importe `entradas_i0` de dentro do gerar_listas.py):

  i0_<bacia>_entradas.json   vetor de rodadas COM "depende_de" (o id do treino do PeOnly do mesmo fold e semente),
                             para acrescentar ao fim de listas/<bacia>.json. O executor só lança cada I0 depois que
                             o treino de que ele depende tiver .done válido; a dependência tem de estar NA MESMA lista
                             (o executor procura o id entre as rodadas da lista; fora dela, a rodada fica bloqueada).
  i0_<bacia>.json            lista avulsa (nome, paralelo, rodadas), SEM "depende_de", para um executor próprio
                             depois dos treinos; com --so-prontos, só os checkpoints que já têm .done válido (pode
                             ser regerada à medida que os treinos terminam: o executor relê a lista a cada volta).

Uso (de dentro de grade_cv_p1):
  python -B i0/gerar_lista_i0.py                    todas as rodadas (15 do Preto e 21 da JG)
  python -B i0/gerar_lista_i0.py --so-prontos       idem, só checkpoints prontos (na lista avulsa e no vetor)
  python -B i0/gerar_lista_i0.py --runs runs_teste/t1 --saida runs_teste/i0 --sufixo _teste_t1 --so-prontos

Cada rodada roda `python -B i0/rodar_i0.py --bacia B --ano A --seed S --runs R --saida O`, com cwd em grade_cv_p1
(é o que o executor faz com uma rodada "cmd"); o produto é O/B/fold_A/seedS/i0.json, gravado por último e de forma
atômica. Checkpoint sem .done faz o rodar_i0.py sair com código 5, o que o executor conta como falha (duas falhas
encerram a rodada): por isso a rodada só pode ser lançada depois do treino (depende_de, ou lista avulsa com
--so-prontos, ou lista avulsa rodada depois da camada do PeOnly).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

AQUI = Path(__file__).resolve().parent      # grade_cv_p1/i0
GRADE = AQUI.parent                         # grade_cv_p1
NV = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
FOLD = {
    "preto": str(NV / "preto_dados" / "dataset_v2c" / "folds" / "fold_{ano}.h5"),
    "jg": str(NV / "jg_dados" / "dataset_v2c3" / "folds" / "fold_{ano}.h5"),
}
ANOS = {"preto": [2021, 2022, 2023, 2024, 2025], "jg": [2017, 2018, 2019, 2020, 2021, 2022, 2023]}
SEMENTES = (42, 43, 44)
CONFIG = "LSTM_DUH_Topmodel_PeOnly"
SOBRA_VRAM_MB = 900        # a mesma sobra do gerar_listas.py (contexto CUDA e folga do alocador)
VRAM_PADRAO_MB = 3000      # sem medida do teste do I0


def done_valido(pasta: Path) -> bool:
    """O mesmo critério do executor (done_valido): .done legível com NSE finito."""
    d = pasta / ".done"
    if not d.exists():
        return False
    try:
        return math.isfinite(float(json.loads(d.read_text(encoding="utf-8")).get("nse")))
    except Exception:  # noqa: BLE001
        return False


def vram_i0() -> dict[str, int]:
    """Pico de VRAM do teste do I0 na GPU (runs_teste/i0), por bacia, mais a sobra; vazio se não houver."""
    est = {}
    for pj in (GRADE / "runs_teste" / "i0").glob("*/fold_*/seed*/i0.json"):
        try:
            r = json.loads(pj.read_text(encoding="utf-8"))
            if r.get("status") == "ok" and not r.get("parcial") and r.get("vram_pico_mb"):
                bacia = pj.parts[-4]
                est[bacia] = max(est.get(bacia, 0), round(float(r["vram_pico_mb"]) + SOBRA_VRAM_MB))
        except Exception:  # noqa: BLE001
            pass
    return est


def id_treino(bacia: str, ano: int, seed: int) -> str:
    """Id da rodada de treino do PeOnly, no formato do gerar_listas.py (lookback 240)."""
    return f"{bacia}/fold_{ano}/{CONFIG}/seed{seed}"


def entrada(bacia: str, ano: int, seed: int, runs: str = "runs", saida: str = "i0/saida",
            dependencia: bool = True, vram_mb: int | None = None) -> dict:
    pasta = f"{saida}/{bacia}/fold_{ano}/seed{seed}"
    r = {
        "id": f"i0/{bacia}/fold_{ano}/seed{seed}",
        "tipo": "cmd",
        "camada": "I0",
        "bacia": bacia, "fold": ano, "config": "I0", "seed": seed, "lookback": 240,
        "data_path": FOLD[bacia].format(ano=ano),
        "checkpoint": f"{runs}/{bacia}/fold_{ano}/{CONFIG}/seed{seed}",
        "args": ["i0/rodar_i0.py", "--bacia", bacia, "--ano", str(ano), "--seed", str(seed),
                 "--runs", runs, "--saida", saida],
        "saida": pasta,
        "produto": f"{pasta}/i0.json",
        "vram_mb": vram_mb if vram_mb is not None else VRAM_PADRAO_MB,
    }
    if dependencia:
        r["depende_de"] = [id_treino(bacia, ano, seed)]
    return r


def entradas_i0(bacia: str, runs: str = "runs", saida: str = "i0/saida", dependencia: bool = True,
                so_prontos: bool = False, anos=None, sementes=SEMENTES) -> list[dict]:
    """Rodadas do I0 de uma bacia, na ordem das listas da grade (semente, depois ano).

    Para acrescentar ao fim de listas/<bacia>.json: `dependencia=True` (o padrão). Na troca de semente pela regra
    de falhas do P0 (45, 46), passe `sementes` com a semente nova no ano afetado ou gere a rodada com `entrada`.
    """
    vram = vram_i0().get(bacia)
    rodadas = []
    for s in sementes:
        for a in (anos or ANOS[bacia]):
            e = entrada(bacia, a, s, runs, saida, dependencia, vram)
            if not Path(e["data_path"]).exists():
                raise SystemExit(f"fold inexistente: {e['data_path']}")
            if so_prontos and not done_valido(GRADE / e["checkpoint"]):
                continue
            rodadas.append(e)
    ids = [r["id"] for r in rodadas]
    assert len(ids) == len(set(ids)), "id repetido"
    return rodadas


def grava_atomico(destino: Path, conteudo) -> None:
    tmp = destino.with_name(destino.name + ".tmp")   # o executor relê a lista a cada volta
    tmp.write_text(json.dumps(conteudo, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, destino)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bacias", nargs="+", default=["preto", "jg"], choices=sorted(FOLD))
    ap.add_argument("--runs", default="runs", help="pasta dos checkpoints, relativa a grade_cv_p1")
    ap.add_argument("--saida", default="i0/saida", help="pasta de saída do I0, relativa a grade_cv_p1")
    ap.add_argument("--destino", default="i0/listas_i0", help="onde gravar, relativa a grade_cv_p1 (dentro de i0/)")
    ap.add_argument("--sufixo", default="", help="sufixo do nome dos arquivos (ex.: _teste_t1)")
    ap.add_argument("--so-prontos", action="store_true", help="só checkpoints com .done válido")
    ap.add_argument("--anos", nargs="+", type=int, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEMENTES))
    ap.add_argument("--paralelo", type=int, default=1, help="'paralelo' da lista avulsa")
    args = ap.parse_args()

    destino = GRADE / args.destino
    if not str(destino.resolve()).lower().startswith(str(AQUI.resolve()).lower()):
        raise SystemExit(f"destino {destino} fora de grade_cv_p1/i0 (as listas da grade não se mexem daqui)")
    destino.mkdir(parents=True, exist_ok=True)
    for bacia in args.bacias:
        anos = [a for a in (args.anos or ANOS[bacia]) if a in ANOS[bacia]]
        com = entradas_i0(bacia, args.runs, args.saida, True, args.so_prontos, anos, args.seeds)
        sem = entradas_i0(bacia, args.runs, args.saida, False, args.so_prontos, anos, args.seeds)
        nome = f"i0_{bacia}{args.sufixo}"
        grava_atomico(destino / f"{nome}_entradas.json", com)
        grava_atomico(destino / f"{nome}.json", {"nome": nome, "paralelo": args.paralelo, "rodadas": sem})
        print(f"{bacia}: {len(sem)} rodadas | lista avulsa {destino / (nome + '.json')} | vetor com depende_de "
              f"{destino / (nome + '_entradas.json')} | vram_mb {sem[0]['vram_mb'] if sem else '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
