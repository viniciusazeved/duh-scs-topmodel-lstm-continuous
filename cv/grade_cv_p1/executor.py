#!/usr/bin/env python
"""Executor da grade da CV anual do P1: um job da gpuq por placa, várias rodadas por job.

Uso (de dentro de grade_cv_p1):
    gpuq submit "D:\\TTD_SCS_LSTM\\.venv\\Scripts\\python.exe -B executor.py --lista listas/preto.json" \
        --name p1cv_preto --gpu rtx3000 --epochs <n de rodadas>

- Relê a lista a cada volta: a sessão pode cortar, reordenar ou mudar o "paralelo" sem
  derrubar o job (a ordem da lista é a ordem de execução).
- Pula o que já tem .done válido; grava o .done de forma atômica.
- Falha (regra do P0): código de saída != 0, results.json ausente, NSE não finito, previsão
  não finita ou mais de 1% de lotes pulados em alguma época. A falha repete uma vez com a
  mesma semente; na segunda, a rodada é marcada (.falha_definitiva) e a troca de semente é
  decisão da sessão, declarada.
- Tira o GPUQ_JOB_ID do ambiente do treinador (senão os dois gravam o mesmo progress.json);
  o progresso do job na gpuq é o número de rodadas feitas.
- Parar com calma: criar o arquivo listas/<nome>.parar (não lança mais nada e espera as
  rodadas em curso).
- Memória da placa (02/12, depois do T1): com --vram-orcamento-mb, cada rodada tem uma
  estimativa ("vram_mb" na rodada, ou "vram_padrao_mb" na lista); só lança se a soma das
  estimativas das que rodam mais a nova couber no orçamento, se a placa (nvidia-smi, pelo
  nome em --placa) tiver livre a estimativa mais a margem, e se a última rodada lançada já
  tiver 90 s. Se a primeira pendente não couber, lança a primeira da lista que couber
  (uma leve ao lado de uma pesada); a ordem da lista continua valendo para o resto.
- Tipos de rodada: "treino" (treinar_cv.py), "abc" (abc/treinar_abc.py, mesma linha de
  comando e mesma validação) e "cmd" (args livres; feita quando o "produto" existe).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import gpuq_progress as progress  # noqa: E402

LIMITE_PULADOS = 0.01
MAX_TENTATIVAS = 2

_sha_cache: dict[str, str] = {}


def agora() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_arquivo(caminho: str) -> str:
    if caminho not in _sha_cache:
        h = hashlib.sha256()
        with open(caminho, "rb") as f:
            for bloco in iter(lambda: f.read(1 << 20), b""):
                h.update(bloco)
        _sha_cache[caminho] = h.hexdigest()
    return _sha_cache[caminho]


def escrever_atomico(caminho: Path, conteudo: dict) -> None:
    tmp = caminho.with_name(caminho.name + ".tmp")
    tmp.write_text(json.dumps(conteudo, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    os.replace(tmp, caminho)


def done_valido(saida: Path) -> bool:
    d = saida / ".done"
    if not d.exists():
        return False
    try:
        x = json.loads(d.read_text(encoding="utf-8"))
        return math.isfinite(float(x.get("nse")))
    except Exception:
        return False


def n_falhas(saida: Path) -> int:
    return len(list(saida.glob(".falha_*"))) if saida.exists() else 0


def validar(saida: Path, codigo: int) -> tuple[bool, str, dict]:
    if codigo != 0:
        return False, f"código de saída {codigo}", {}
    rj = saida / "results.json"
    if not rj.exists():
        return False, "sem results.json", {}
    try:
        r = json.loads(rj.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"results.json ilegível ({e})", {}
    nse = r.get("test_metrics", {}).get("nse")
    if nse is None or not math.isfinite(float(nse)):
        return False, f"NSE não finito ({nse})", r
    if not r.get("previsoes_finitas", False):
        return False, "previsão não finita", r
    if float(r.get("fracao_pulada_max", 0.0)) > LIMITE_PULADOS:
        return False, f"lotes pulados acima de 1% ({r.get('fracao_pulada_max')})", r
    if not (saida / "predictions.npz").exists():
        return False, "sem predictions.npz", r
    return True, "ok", r


TIPOS_TREINO = {"treino": "treinar_cv.py", "abc": "abc/treinar_abc.py"}
ESPERA_ENTRE_LANCAMENTOS = float(os.environ.get("P1CV_ESPERA_S", "90"))   # env só para o teste do executor
MARGEM_LIVRE_MB = 500.0
JANELA_FILA = int(os.environ.get("P1CV_JANELA", "4"))   # quantas vezes a primeira pendente pode ser ultrapassada


def vram_livre_mb(placa: str | None) -> float | None:
    """Memória livre da placa pelo nvidia-smi (agregada; o WDDM não dá por processo)."""
    if not placa:
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return None
    chave = placa.lower().replace(" ", "")   # "rtx3000" casa com "NVIDIA RTX 3000 Ada Generation ..."
    for linha in out.strip().splitlines():
        nome, livre = linha.rsplit(",", 1)
        if chave in nome.lower().replace(" ", ""):
            return float(livre)
    return None


def estimativa(rod: dict, dados: dict) -> float:
    return float(rod.get("vram_mb", dados.get("vram_padrao_mb", 3500)))


def comando(py: str, rod: dict) -> list[str]:
    tipo = rod.get("tipo", "treino")
    if tipo in TIPOS_TREINO:
        cmd = [py, "-B", str(AQUI / TIPOS_TREINO[tipo]),
               "--model", rod["model_type"], "--seed", str(rod["seed"]),
               "--data-path", rod["data_path"], "--output-dir", str(AQUI / rod["saida"]),
               "--lookback", str(rod.get("lookback", 240))]
        return cmd + [str(a) for a in rod.get("extra", [])]
    return [py, "-B"] + [str(a) for a in rod["args"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lista", required=True)
    ap.add_argument("--paralelo", type=int, default=None, help="sobrepõe o 'paralelo' da lista")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--vram-orcamento-mb", type=float, default=None,
                    help="soma máxima das estimativas de VRAM das rodadas simultâneas")
    ap.add_argument("--placa", default=None, help="parte do nome da placa no nvidia-smi (ex.: 'RTX 3000')")
    args = ap.parse_args()

    lista_path = (AQUI / args.lista).resolve()
    nome = lista_path.stem
    parar = lista_path.with_suffix(".parar")
    log_path = AQUI / "runs" / f"_executor_{nome}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "a", encoding="utf-8")

    def registrar(msg: str) -> None:
        linha = f"[{agora()}] {msg}"
        print(linha, flush=True)
        log.write(linha + "\n")
        log.flush()

    env = dict(os.environ)
    env.pop("GPUQ_JOB_ID", None)
    env["PYTHONUNBUFFERED"] = "1"

    rodando: dict[str, tuple[subprocess.Popen, float, Path, object, float]] = {}
    ultimo_lancamento = 0.0
    cabeca_id, pulos = None, 0   # primeira pendente e quantas vezes foi ultrapassada
    tr = progress.track(total_epochs=1, name=f"p1cv_{nome}")
    registrar(f"início: lista {lista_path}, python {args.python}, CUDA_VISIBLE_DEVICES="
              f"{os.environ.get('CUDA_VISIBLE_DEVICES')}, orçamento de VRAM {args.vram_orcamento_mb} MB, "
              f"placa {args.placa}")

    dados = None
    while True:
        try:
            dados = json.loads(lista_path.read_text(encoding="utf-8"))
        except Exception as e:   # lista sendo regravada: usa a última lida
            if dados is None:
                raise
            registrar(f"aviso: lista ilegível nesta volta ({e}); uso a anterior")
        rodadas = dados["rodadas"]
        paralelo = args.paralelo or int(dados.get("paralelo", 1))
        total = len(rodadas)

        # recolhe as que terminaram
        for rid in list(rodando):
            proc, t0, saida, fh, _ = rodando[rid]
            codigo = proc.poll()
            if codigo is None:
                continue
            fh.close()
            del rodando[rid]
            seg = time.time() - t0
            rod = next((r for r in rodadas if r["id"] == rid), None)
            if rod is not None and rod.get("tipo", "treino") not in TIPOS_TREINO:
                prod = AQUI / rod["produto"]
                ok, motivo, r = (codigo == 0 and prod.exists()), f"código {codigo}", {}
            else:
                ok, motivo, r = validar(saida, codigo)
            if ok:
                fold_sha = sha256_arquivo(rod["data_path"]) if rod and rod.get("data_path") else None
                escrever_atomico(saida / ".done", {
                    "id": rid, "quando": agora(), "segundos": round(seg, 1),
                    "nse": r.get("test_metrics", {}).get("nse", 0.0) if r else 0.0,
                    "gpu": r.get("gpu_name") if r else None,
                    "epochs_trained": r.get("epochs_trained") if r else None,
                    "model_type": rod.get("model_type") if rod else None,
                    "seed": rod.get("seed") if rod else None,
                    "lookback": rod.get("lookback", 240) if rod else None,
                    "data_path": rod.get("data_path") if rod else None,
                    "fold_sha256": fold_sha,
                    "saida": str(saida),
                })
                nse = r.get("test_metrics", {}).get("nse") if r else None
                registrar(f"OK {rid} em {seg/60:.1f} min, NSE {nse}, épocas {r.get('epochs_trained') if r else '-'}")
            else:
                k = n_falhas(saida) + 1
                escrever_atomico(saida / f".falha_{k}", {"id": rid, "quando": agora(), "motivo": motivo,
                                                         "segundos": round(seg, 1)})
                log_treino = saida / "treino.log"
                if log_treino.exists():
                    os.replace(log_treino, saida / f"treino_falha{k}.log")
                registrar(f"FALHA {k} {rid}: {motivo}")

        feitas = sum(1 for r in rodadas if done_valido(AQUI / r["saida"]))
        tr.epoch(feitas, total_epochs=total, metrics={"rodando": len(rodando)})

        pendentes = [r for r in rodadas
                     if not done_valido(AQUI / r["saida"])
                     and r["id"] not in rodando
                     and n_falhas(AQUI / r["saida"]) < MAX_TENTATIVAS]

        # "depende_de": ids que precisam ter .done válido antes (ex.: o I0 depois do PeOnly)
        por_id = {r["id"]: r for r in rodadas}

        def deps_ok(r: dict) -> bool:
            return all(d in por_id and done_valido(AQUI / por_id[d]["saida"]) for d in r.get("depende_de", []))

        lancaveis = [r for r in pendentes if deps_ok(r)]

        if parar.exists():
            if not rodando:
                registrar(f"parado pelo arquivo {parar.name}; feitas {feitas} de {total}")
                break
        elif not lancaveis and not rodando:
            definitivas = [r["id"] for r in rodadas if n_falhas(AQUI / r["saida"]) >= MAX_TENTATIVAS
                           and not done_valido(AQUI / r["saida"])]
            bloqueadas = [r["id"] for r in pendentes if not deps_ok(r)]
            registrar(f"fim da lista: feitas {feitas} de {total}; falhas definitivas: {definitivas}; "
                      f"bloqueadas por dependência: {bloqueadas}")
            break
        else:
            pendentes = lancaveis
            while pendentes and len(rodando) < paralelo:
                if args.vram_orcamento_mb is None:
                    rod = pendentes.pop(0)
                    nota = ""
                else:
                    if rodando and time.time() - ultimo_lancamento < ESPERA_ENTRE_LANCAMENTOS:
                        break   # a última ainda não chegou ao pico de memória
                    em_uso = sum(est for (_, _, _, _, est) in rodando.values())
                    livre = vram_livre_mb(args.placa)

                    def cabe(r: dict) -> bool:
                        e = estimativa(r, dados)
                        return (em_uso + e <= args.vram_orcamento_mb
                                and (livre is None or livre >= e + MARGEM_LIVRE_MB))

                    # A ordem da lista é a de corte: a primeira pendente só pode ser ultrapassada
                    # JANELA_FILA vezes; depois a placa esvazia e ela entra (sozinha sempre entra).
                    cabeca = pendentes[0]
                    if cabeca["id"] != cabeca_id:
                        cabeca_id, pulos = cabeca["id"], 0
                    if not rodando or cabe(cabeca):
                        rod = cabeca
                    elif pulos < JANELA_FILA:
                        rod = next((r for r in pendentes[1:] if cabe(r)), None)
                        if rod is not None:
                            pulos += 1
                    else:
                        rod = None
                    if rod is None:
                        break
                    pendentes.remove(rod)
                    nota = f"; estimativa {estimativa(rod, dados):.0f} MB, em uso {em_uso:.0f} MB, livre {livre} MB"
                saida = AQUI / rod["saida"]
                saida.mkdir(parents=True, exist_ok=True)
                fh = open(saida / "treino.log", "w", encoding="utf-8")
                cmd = comando(args.python, rod)
                proc = subprocess.Popen(cmd, cwd=str(AQUI), env=env, stdout=fh, stderr=subprocess.STDOUT)
                ultimo_lancamento = time.time()
                rodando[rod["id"]] = (proc, ultimo_lancamento, saida, fh, estimativa(rod, dados))
                registrar(f"início {rod['id']} (pid {proc.pid}; tentativa {n_falhas(saida) + 1}{nota})")

        time.sleep(5)

    tr.done(metrics={"feitas": feitas})
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
