"""Confere o T0b e o T1 (plano final.md, seção 3.6) e projeta o tempo das grades.

Uso: python -B conferir_testes.py t0b | t1
"""

import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
PARAMS = {  # plano 3.6 e 3.4 (contas conferidas pelo levantamento)
    ("preto", "LSTM"): 101505, ("preto", "LSTM_DUH_Topmodel_PeOnly"): 101767, ("preto", "LSTM_PET"): 101761,
    ("preto", "LSTM_PETdist"): 148097, ("preto", "LSTM_DUH_Topmodel_PeDist"): 148359,
    ("jg", "LSTM"): 89985, ("jg", "LSTM_DUH_Topmodel_PeOnly"): 90247, ("jg", "LSTM_PET"): 90241,
    ("jg", "LSTM_PETdist"): 125057, ("jg", "LSTM_DUH_Topmodel_PeDist"): 125319,
}
JANELAS = {("preto", 2021): (23834, 8432, 8068)}   # treino, validação, teste (LEIA-ME do dataset)
EPOCAS_ANTIGAS = {}   # épocas médias da grade antiga, lidas abaixo


def epocas_antigas():
    grade = Path(r"D:\TTD_SCS_LSTM\ablacao_skill\outputs\grade_sim")
    soma = {}
    for rj in grade.glob("seed*/*/*/results.json"):
        try:
            r = json.loads(rj.read_text(encoding="utf-8"))
        except Exception:
            continue
        nome = rj.parent.parent.name
        soma.setdefault(nome, []).append(r.get("epochs_trained", np.nan))
    return {k: float(np.nanmean(v)) for k, v in soma.items()}


def t0b():
    rj = AQUI / "runs_teste" / "t0b" / "LSTM" / "seed42" / "results.json"
    r = json.loads(rj.read_text(encoding="utf-8"))
    ref = json.loads(Path(r"D:\TTD_SCS_LSTM\ablacao_skill\outputs\grade_sim\seed42\LSTM\LSTM\results.json").read_text(encoding="utf-8"))
    nse, nse_ref = r["test_metrics"]["nse"], ref["test_metrics"]["nse"]
    print(f"T0b: parâmetros {r['n_params']} (esperado 117633); NSE {nse:.6f} contra {nse_ref:.6f} da grade antiga "
          f"(diferença {nse - nse_ref:+.6f}; tolerância 0,002); épocas {r['epochs_trained']} contra {ref.get('epochs_trained')}; "
          f"placa {r['gpu_name']}; janelas de teste {r['n_test_janelas']}")
    ok = r["n_params"] == 117633 and abs(nse - nse_ref) <= 0.002
    print("T0b:", "PASSA" if ok else "NÃO PASSA")


def t1():
    antigas = epocas_antigas()
    linhas = []
    for rj in sorted((AQUI / "runs_teste" / "t1").glob("*/fold_*/*/seed42/results.json")):
        r = json.loads(rj.read_text(encoding="utf-8"))
        bacia = rj.parts[-5]
        nome = rj.parts[-3]
        cfg = nome.split("_L720")[0]
        ep = r["epoch_times_s"]
        s_ep = float(np.median(ep)) if ep else float("nan")
        esp = PARAMS.get((bacia, cfg)) if "_L720" not in nome else None
        done = rj.parent / ".done"
        parede = json.loads(done.read_text(encoding="utf-8"))["segundos"] if done.exists() else r["elapsed_s"] + 30
        linhas.append({
            "fixo": max(parede - sum(ep), 0.0),
            "bacia": bacia, "config": nome, "params": r["n_params"], "params_esperado": esp,
            "s_epoca": s_ep, "s_total": r["elapsed_s"], "vram_mb": r.get("vram_pico_mb"),
            "janelas": (r["n_train_janelas"], r["n_val_janelas"], r["n_test_janelas"]),
            "fora_mascara": (r["n_train_excluidas_mascara"], r["n_val_excluidas_mascara"],
                             r["n_test_janelas"] - r["n_test_pontuadas"]),
            "pulados": r["lotes_pulados_por_epoca"], "nse2": r["test_metrics"]["nse"],
            "finitas": r["previsoes_finitas"], "ep_antigas": antigas.get(cfg),
            "learned": r.get("learned_params"),
        })
    print(f"{'bacia':6} {'config':32} {'params':>8} {'esper.':>8} {'s/ép':>6} {'VRAM MB':>8} {'janelas (tr, va, te)':>24} "
          f"{'fora pela máscara':>18} {'pulados':>8} {'NSE(2 ép)':>9} {'ép. antigas':>11}")
    for x in linhas:
        flag = "" if x["params_esperado"] in (None, x["params"]) else " <<< PARÂMETROS"
        print(f"{x['bacia']:6} {x['config']:32} {x['params']:>8} {str(x['params_esperado']):>8} {x['s_epoca']:6.1f} "
              f"{(x['vram_mb'] or 0):8.0f} {str(x['janelas']):>24} {str(x['fora_mascara']):>18} {str(x['pulados']):>8} "
              f"{x['nse2']:9.3f} {str(round(x['ep_antigas'], 1) if x['ep_antigas'] else '-'):>11}{flag}"
              f"{'' if x['finitas'] else ' <<< NÃO FINITA'}")
    # projeção: parte fixa medida (parede do .done menos as épocas) + épocas médias da grade antiga x s/época
    lista = {n: json.loads((AQUI / "listas" / f"{n}.json").read_text(encoding="utf-8")) for n in ("preto", "jg")}
    custo = {(x["bacia"], x["config"]): (x["fixo"], x["s_epoca"]) for x in linhas}
    print(f"\n{'bacia':6} {'config':32} {'fixo s':>7} {'s/ép':>6} {'ép.':>5} {'min/rodada':>10}")
    for (b, c), (fixo, s_ep) in custo.items():
        ep = antigas.get(c.split("_L720")[0]) or 40.0
        print(f"{b:6} {c:32} {fixo:7.0f} {s_ep:6.1f} {ep:5.1f} {(fixo + ep * s_ep) / 60:10.1f}")
    for n, d in lista.items():
        por_camada = {}
        faltam = set()
        for rod in d["rodadas"]:
            nome = rod["config"] if rod.get("lookback", 240) == 240 else f"{rod['config']}_L{rod['lookback']}"
            c = custo.get((rod["bacia"], nome))
            if c is None:
                faltam.add(nome)
                continue
            ep = antigas.get(rod["config"]) or 40.0
            por_camada[rod["camada"]] = por_camada.get(rod["camada"], 0) + (c[0] + ep * c[1]) / 3600
        tot = sum(por_camada.values())
        print(f"\nprojeção {n}, placa do T1, uma rodada por vez: "
              + "; ".join(f"camada {k}: {v:.1f} h" for k, v in por_camada.items()) + f"; total {tot:.1f} h"
              + (f" (sem medida: {sorted(faltam)})" if faltam else ""))
        for g in (1.6, 2.0, 2.5):
            print(f"  com ganho de vazão {g}: total {tot / g:.1f} h")
    print("nota: parte fixa = tempo de parede do .done menos a soma das épocas (carga, modelo, teste); épocas = média "
          "da grade antiga por configuração (40 se não houver).")


if __name__ == "__main__":
    {"t0b": t0b, "t1": t1}[sys.argv[1]]()
