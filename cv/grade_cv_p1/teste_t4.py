#!/usr/bin/env python
"""T4 do consolida_cv.py: a estatística com efeitos sintéticos e um teste de ponta a ponta com efeito conhecido.

Escrito em 02/12/2026 pelo Claude Code (Opus 5.5). Uso (de dentro de grade_cv_p1):
  ..\\ambiente\\.venv\\Scripts\\python.exe -B teste_t4.py

Parte A (só números, pelas funções do consolida, que chamam o p1nv):
  efeitos todos positivos dão p = 2/32 = 0,0625 no Preto (5 anos), 2/128 = 0,015625 na JG (7 anos) e 2/512 = 0,00390625
  na síntese principal (9 anos civis, 2017 a 2025, com 2021 a 2023 trocando de sinal juntos) e na forma "doze"; Holm de
  cinco p iguais a 0,00390625 dá 0,01953125 em todos, abaixo de 0,05; no Preto o IC90 por inversão é limitado e o IC95
  não (piso 0,0625).
Parte B (ponta a ponta): grava em runs_teste/t4/ rodadas falsas com previsões sintéticas sobre as horas reais dos h5
  (NSE escolhido em cada rodada; lixo nas horas da máscara da JG) e confere que o consolida recupera métricas, efeitos,
  p, Holm e leituras; cenário limpo com uma falha definitiva trocada pela semente 45, lotes pulados abaixo de 1%, s_tc
  acima de 2,8 na JG e um extra no formato do GR4H (sem target_idx); D3 só no Preto mesmo com Baseflow na JG, D4 com a
  troca de semente, a linha da LSTM com o traço na Tab. 3 (ANALISE_PLANO_ESCLARECIMENTOS.md, itens 1, 4 e 5); corte 8
  (Topmodel e Baseflow fora da lista da JG): C2 só no Preto, no Holm com m = 5, inconclusivo (item 2); cenário com
  problemas (par com placa diferente, rodada faltando, rodada com alvo adulterado): recusa sem --provisorio e passa com
  ele; determinismo (duas execuções, uma em outro processo, mesmo SHA-256); recálculo independente das métricas.
Só escreve em runs_teste/t4/ (apaga e refaz a pasta a cada execução).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import consolida_cv as cc  # noqa: E402
from p1nv.estatistica import intervalos, multiplicidade, permutacao  # noqa: E402

T4 = AQUI / "runs_teste" / "t4"
PLACA = {"preto": "NVIDIA RTX 3000 Ada Generation Laptop GPU", "jg": "NVIDIA RTX 2000 Ada Generation"}
# As duas últimas entraram depois (D3 e D4); ficam no fim para não mudar a semente do gerador das outras.
MT = {"LSTM": "lstm", "LSTM_PETdist": "lstm_petdist", "LSTM_DUH_SCS": "lstm_duh_base_scs",
      "LSTM_DUH_SCS_PeOnly": "lstm_duh_base_scs_peonly", "LSTM_DUH_Topmodel": "lstm_duh_base_topmodel",
      "LSTM_DUH_Topmodel_PeOnly": "lstm_duh_base_topmodel_peonly", "LSTM_PET": "lstm_pet",
      "LSTM_DUH_Topmodel_Baseflow": "lstm_duh_base_topmodel_baseflow"}
DELTA = {"LSTM": 0.0, "LSTM_PETdist": 0.010, "LSTM_DUH_SCS": 0.020, "LSTM_DUH_SCS_PeOnly": 0.035,
         "LSTM_DUH_Topmodel": 0.025, "LSTM_DUH_Topmodel_PeOnly": 0.040, "LSTM_PET": 0.005,
         "LSTM_DUH_Topmodel_Baseflow": 0.030}
FALHAS: list[str] = []


def checa(cond: bool, texto: str) -> None:
    print(("ok    " if cond else "FALHA ") + texto)
    if not cond:
        FALHAS.append(texto)


# ------------------------------------------------------------------------------------------------ parte A


def parte_a() -> None:
    print("\nParte A: permutação, síntese e Holm com efeitos sintéticos")
    ef_preto = {a: 0.010 + 0.004 * i for i, a in enumerate(cc.ANOS["preto"])}
    ef_jg = {a: 0.020 + 0.003 * i for i, a in enumerate(cc.ANOS["jg"])}
    bp = cc.bloco_por_bacia(ef_preto, "nse", True)
    bj = cc.bloco_por_bacia(ef_jg, "nse", True)
    checa(bp["p"] == 0.0625 and bp["k"] == 5, f"Preto, 5 anos positivos: p = {bp['p']} (esperado 0,0625)")
    checa(bj["p"] == 0.015625 and bj["k"] == 7, f"JG, 7 anos positivos: p = {bj['p']} (esperado 0,015625)")
    bs = cc.bloco_sintese({"preto": ef_preto, "jg": ef_jg}, "nse", True)
    checa(bs["p_principal"] == 0.00390625 and bs["k_unidades"] == 9,
          f"síntese principal: p = {bs['p_principal']} com {bs['k_unidades']} unidades (esperado 0,00390625 e 9)")
    checa(bs["p_doze"] == 0.00390625, f"síntese 'doze': p = {bs['p_doze']} (esperado 0,00390625)")
    esq = permutacao.esquema_da_sintese({"preto": ef_preto, "jg": ef_jg}, forma="principal")
    u = dict(zip(esq.rotulos, esq.unidade.tolist()))
    juntos = all(u[("jg", a)] == u[("preto", a)] for a in (2021, 2022, 2023))
    separados = len({u[("jg", a)] for a in (2017, 2018, 2019, 2020)} | {u[("preto", a)] for a in (2024, 2025)}) == 6
    checa(juntos and separados, "2021 a 2023 trocam de sinal juntos nas duas bacias; os outros anos são unidades próprias")
    est = 0.5 * (np.mean(list(ef_jg.values())) + np.mean(list(ef_preto.values())))
    checa(abs(bs["estimativa_principal"] - est) < 1e-15 and abs(bs["ic90"]["estimativa"] - est) < 1e-12,
          f"estimativa da síntese = (média JG + média Preto)/2 = {est:.6f}")
    pesos = dict(zip(esq.rotulos, esq.w.tolist()))
    checa(abs(pesos[("jg", 2017)] - 1 / 14) < 1e-15 and abs(pesos[("preto", 2021)] - 1 / 10) < 1e-15,
          "pesos da síntese principal: 1/14 por ano da JG e 1/10 por ano do Preto")
    h = multiplicidade.holm({f"C{i}": 0.00390625 for i in range(1, 6)})
    checa(all(x == 0.01953125 for x in h["p_ajustado"]) and all(h["rejeita"]),
          f"Holm de cinco p = 0,00390625: ajustados {h['p_ajustado'][0]} e todos abaixo de 0,05")
    ic90 = bp["ic90"]
    ic95 = intervalos.ic_por_inversao(permutacao.esquema_da_bacia(ef_preto), 0.95)
    checa(math.isfinite(ic90["inferior"]) and math.isfinite(ic90["superior"])
          and ic90["inferior"] <= bp["media"] <= ic90["superior"],
          f"Preto: IC90 por inversão limitado [{ic90['inferior']:.4f}, {ic90['superior']:.4f}] com a média dentro")
    checa(math.isinf(ic95["inferior"]) and math.isinf(ic95["superior"]), "Preto: IC95 por inversão ilimitado (piso 0,0625)")
    um_negativo = dict(ef_preto)
    um_negativo[2023] = -0.001
    checa(cc.bloco_por_bacia(um_negativo, "nse", True)["p"] > 0.0625, "um ano negativo no Preto tira o p do piso")
    checa("erros" in cc.bloco_por_bacia({2021: 0.01}, "nse", True), "um ano só: TOST recusado e registrado, sem quebrar")


# ------------------------------------------------------------------------------------------------ parte B: dados


def referencia(bacia: str, ano: int) -> dict:
    pasta = cc.FOLDS_DIR[bacia]
    with h5py.File(pasta / f"fold_{ano}.h5", "r") as f:
        q = np.asarray(f["test/streamflow"][:]).reshape(-1)
        ts = np.asarray(f["test/timestamps"][:]).astype(np.int64).reshape(-1)
        m = np.asarray(f["test/pulse_mask"][:]).astype(bool).reshape(-1)
    idx = np.flatnonzero(np.isfinite(q))
    folds = json.loads((pasta / "folds.json").read_text(encoding="utf-8"))
    return {"q": q[idx].astype(np.float32), "ts": ts[idx], "mask": m[idx], "idx": idx,
            "sha": folds["folds"][str(ano)]["arquivo"]["sha256"]}


def nse_nominal(bacia: str, ano: int, config: str, semente: int) -> float:
    base = 0.70 + 0.02 * (ano % 5) / 4 + 0.004 * (semente - 43) + (0.01 if bacia == "jg" else 0.0)
    fator = 1.0 + 0.25 * ((ano % 3) - 1)          # o efeito varia com o ano e fica positivo
    return base + DELTA[config] * fator


def previsao(ref: dict, nse: float, semente_rng: int, lixo_na_mascara: bool = True) -> np.ndarray:
    """Previsão positiva com NSE = `nse` nas horas pontuadas (fórmula do treinador) e lixo nas horas da máscara."""
    o = ref["q"].astype(np.float64)
    pont = ~ref["mask"]
    rng = np.random.default_rng(semente_rng)
    u = rng.uniform(-0.5, 0.5, size=o.size)
    g = o * u
    op = o[pont]
    sst = float(np.sum((op - op.mean()) ** 2)) + 1e-10
    lam = math.sqrt((1.0 - nse) * sst / float(np.sum(g[pont] ** 2)))
    assert lam < 1.9, lam
    p = o + lam * g
    if lixo_na_mascara:
        p[~pont] = o[~pont] * 50.0 + 1000.0
    return p.astype(np.float32)


def nse_treinador(pred32: np.ndarray, alvo32: np.ndarray) -> float:
    """compute_metrics do treinar_cv.py, em float32 como o treinador grava (cópia independente da fórmula)."""
    ss_res = np.sum((alvo32 - pred32) ** 2)
    ss_tot = np.sum((alvo32 - np.mean(alvo32)) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-10))


def gravar_rodada(raiz: Path, bacia: str, ano: int, config: str, semente: int, ref: dict, *, placa: str | None = None,
                  learned: dict | None = None, pulados=(0, 0), adulterar_alvo: bool = False) -> float:
    pasta = raiz / bacia / f"fold_{ano}" / config / f"seed{semente}"
    pasta.mkdir(parents=True, exist_ok=True)
    nse = nse_nominal(bacia, ano, config, semente)
    rng = ano * 100000 + list(MT).index(config) * 1000 + semente
    pred = previsao(ref, nse, rng)
    alvo = ref["q"].copy()
    if adulterar_alvo:
        alvo[100] = alvo[100] + 1.0
    pont = ~ref["mask"]
    nse_t = nse_treinador(pred[pont], ref["q"][pont])
    np.savez_compressed(pasta / "predictions.npz", pred=pred.reshape(-1, 1), target=alvo.reshape(-1, 1),
                        target_idx=ref["idx"].astype(np.int64), target_ts=ref["ts"].astype(np.int64),
                        pulse_mask=ref["mask"].astype(bool))
    tot = [200, 200]
    res = {"model_name": config, "model_type": MT[config], "n_params": 1, "test_metrics": {"nse": nse_t},
           "n_test_janelas": int(ref["q"].size), "n_test_pontuadas": int(pont.sum()),
           "learned_params": learned or {}, "epochs_trained": 2, "gpu_name": placa or PLACA[bacia],
           "lotes_pulados_por_epoca": list(pulados), "lotes_total_por_epoca": tot,
           "fracao_pulada_max": max(p / t for p, t in zip(pulados, tot)), "previsoes_finitas": True}
    (pasta / "results.json").write_text(json.dumps(res), encoding="utf-8")
    done = {"id": f"{bacia}/fold_{ano}/{config}/seed{semente}", "nse": nse_t, "gpu": placa or PLACA[bacia],
            "epochs_trained": 2, "model_type": MT[config], "seed": semente, "lookback": 240,
            "fold_sha256": ref["sha"]}
    (pasta / ".done").write_text(json.dumps(done), encoding="utf-8")
    return nse


def gravar_lista(caminho: Path, chaves: list[tuple]) -> None:
    rods = [{"id": f"{b}/fold_{a}/{c}/seed{s}", "camada": "T4", "bacia": b, "fold": a, "config": c,
             "model_type": MT.get(c), "seed": s, "lookback": 240, "data_path": "", "saida": ""}
            for b, a, c, s in chaves]
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps({"nome": caminho.stem, "paralelo": 1, "rodadas": rods}), encoding="utf-8")


def montar_limpo(refs: dict) -> dict:
    raiz = T4 / "runs_limpo"
    chaves = []
    for b in cc.BACIAS:
        for a in cc.ANOS[b]:
            for c in MT:
                for s in cc.SEMENTES_BASE:
                    chaves.append((b, a, c, s))
                    if (b, a, c, s) == ("preto", 2022, "LSTM", 43):
                        pasta = raiz / b / f"fold_{a}" / c / f"seed{s}"
                        pasta.mkdir(parents=True, exist_ok=True)
                        for k in (1, 2):   # falha definitiva: duas tentativas sem .done
                            (pasta / f".falha_{k}").write_text(json.dumps({"motivo": "teste T4"}), encoding="utf-8")
                        continue
                    learned = None
                    if "DUH" in c:
                        stc = 3.2 if (b == "jg" and c == "LSTM_DUH_Topmodel_PeOnly" and s == 42) else 1.4
                        learned = {"tc_scale": stc, "sigma": 4.0}
                    pul = (1, 0) if (b, a, c, s) == ("jg", 2019, "LSTM_PETdist", 44) else (0, 0)
                    gravar_rodada(raiz, b, a, c, s, refs[(b, a)], learned=learned, pulados=pul)
    # troca declarada: semente 45 na LSTM e no outro braço de cada contraste que a usa (C1, C2, C3, D4 e E2); o
    # SCS_PeOnly e o Baseflow ficam sem a 45, e o delta deles na Tab. 3 sai com duas sementes em 2022 (esclarecimento 5)
    for c in ("LSTM", "LSTM_DUH_Topmodel_PeOnly", "LSTM_DUH_Topmodel", "LSTM_DUH_SCS", "LSTM_PETdist", "LSTM_PET"):
        gravar_rodada(raiz, "preto", 2022, c, 45, refs[("preto", 2022)],
                      learned={"tc_scale": 1.4, "sigma": 4.0} if "DUH" in c else None)
    # física pura com falha definitiva: só relatada, não bloqueia (P0, seção 10)
    pasta = raiz / "preto" / "fold_2021" / "Phys_DUH_SCS" / "seed42"
    pasta.mkdir(parents=True, exist_ok=True)
    for k in (1, 2):
        (pasta / f".falha_{k}").write_text(json.dumps({"motivo": "teste T4"}), encoding="utf-8")
    chaves.append(("preto", 2021, "Phys_DUH_SCS", 42))
    gravar_lista(T4 / "listas" / "limpo.json", chaves)
    # corte 8 da seção 11 do P0 sobre as mesmas rodadas: a lista tira o Topmodel e o Baseflow da JG
    gravar_lista(T4 / "listas" / "corte8.json", [k for k in chaves if not (
        k[0] == "jg" and k[2] in ("LSTM_DUH_Topmodel", "LSTM_DUH_Topmodel_Baseflow"))])
    # extra no formato do GR4H: sem semente e sem target_idx
    nse_gr4h = {}
    for b in cc.BACIAS:
        for a in cc.ANOS[b]:
            ref = refs[(b, a)]
            nse = 0.60 + 0.01 * (a % 4)
            pred = previsao(ref, nse, 7 * a)
            d = T4 / "extras" / "gr4h" / "saida" / b / f"fold_{a}"
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / "predictions.npz", pred=pred.reshape(-1, 1), target=ref["q"].reshape(-1, 1),
                                target_ts=ref["ts"], pulse_mask=ref["mask"])
            nse_gr4h[(b, a)] = nse
    return {"raiz": raiz, "nse_gr4h": nse_gr4h}


def montar_problemas(refs: dict) -> Path:
    raiz = T4 / "runs_problemas"
    chaves = []
    for a in cc.ANOS["preto"]:
        for c in ("LSTM", "LSTM_DUH_Topmodel_PeOnly"):
            for s in cc.SEMENTES_BASE:
                chaves.append(("preto", a, c, s))
                if (a, c, s) == (2024, "LSTM", 43):
                    continue                                                   # rodada faltando
                placa = "OUTRA PLACA" if (a, c, s) == (2023, "LSTM_DUH_Topmodel_PeOnly", 44) else None
                adult = (a, c, s) == (2025, "LSTM_DUH_Topmodel_PeOnly", 42)   # alvo adulterado: inválida
                gravar_rodada(raiz, "preto", a, c, s, refs[("preto", a)], placa=placa, adulterar_alvo=adult,
                              learned={"tc_scale": 1.4, "sigma": 4.0} if "DUH" in c else None)
    gravar_lista(T4 / "listas" / "problemas.json", chaves)
    return raiz


# ------------------------------------------------------------------------------------------------ parte B: conferência


def metricas_independentes(pred: np.ndarray, obs: np.ndarray, ts: np.ndarray, pont: np.ndarray) -> dict:
    """Recálculo independente (outra escrita das fórmulas; médias diárias pelo pandas)."""
    s, o = pred[pont].astype(np.float64), obs[pont].astype(np.float64)
    n = s.size
    out = {"nse": 1 - ((o - s) ** 2).sum() / (((o - o.mean()) ** 2).sum() + 1e-10)}
    r = np.corrcoef(s, o)[0, 1]
    al, be = s.std() / (o.std() + 1e-10), s.mean() / (o.mean() + 1e-10)
    out["kge"] = 1 - math.sqrt((r - 1) ** 2 + (al - 1) ** 2 + (be - 1) ** 2)
    e = 0.01 * o.mean()
    out["lognse"] = 1 - ((np.log(s + e) - np.log(o + e)) ** 2).sum() / ((np.log(o + e) - np.log(o + e).mean()) ** 2).sum()
    out["pbias"] = 100 * (s.sum() - o.sum()) / (o.sum() + 1e-9)
    k = int(0.3 * n)
    a_s, a_o = np.log(np.sort(s)[:k] + 1e-3).sum(), np.log(np.sort(o)[:k] + 1e-3).sum()
    out["flv"] = 100 * (a_s - a_o) / (abs(a_o) + 1e-9)
    h = max(1, int(0.02 * n))
    out["fhv"] = 100 * (np.sort(s)[-h:].sum() - np.sort(o)[-h:].sum()) / (np.sort(o)[-h:].sum() + 1e-9)
    df = pd.DataFrame({"s": s, "o": o}, index=pd.to_datetime(ts[pont], unit="s"))
    g = df.groupby(df.index.floor("D"))
    m, c = g.mean(), g.size()
    m = m[(c >= 18) & (m.index.month.isin([7, 8, 9, 10]))]
    out["abs_pbias_jul_out"] = abs(100 * (m["s"] - m["o"]).sum() / (m["o"].sum() + 1e-10))
    return out


def rodar_consolida(args: list[str]) -> int:
    print(f"  consolida_cv.py {' '.join(args)}")
    return cc.main(args)


def parte_b() -> None:
    print("\nParte B: ponta a ponta com previsões sintéticas em runs_teste/t4")
    assert T4.parent.name == "runs_teste" and T4.name == "t4"
    if T4.exists():
        shutil.rmtree(T4)
    T4.mkdir(parents=True)
    refs = {(b, a): referencia(b, a) for b in cc.BACIAS for a in cc.ANOS[b]}
    info = montar_limpo(refs)
    raiz_p = montar_problemas(refs)
    saidas = T4 / "saidas"

    # cenário limpo, definitivo
    rc = rodar_consolida(["--runs", "runs_teste/t4/runs_limpo", "--listas", "runs_teste/t4/listas/limpo.json",
                          "--saida", "runs_teste/t4/saidas/limpo_1", "--base-extras", "runs_teste/t4/extras"])
    checa(rc == 0, f"limpo sem --provisorio: código {rc} (esperado 0)")
    d = json.loads((saidas / "limpo_1" / "numeros_artigo.json").read_text(encoding="utf-8"))
    checa(d["provisorio"] is False and not d["bloqueantes"], "limpo: não provisório e sem bloqueantes")
    fis = [x for x in d["problemas"]["falhas_definitivas"] if x["fisica_pura"]]
    checa(len(fis) == 1 and fis[0]["id"] == "preto/fold_2021/Phys_DUH_SCS/seed42",
          "falha definitiva da física pura relatada sem bloquear o modo definitivo")
    checa(d["plano"]["confere"], "SHA-256 do ANALISE_PLANO.md confere com o registrado")
    esc = AQUI / "ANALISE_PLANO_ESCLARECIMENTOS.md"
    checa(d["plano"]["esclarecimentos"]["sha256"] == hashlib.sha256(esc.read_bytes()).hexdigest(),
          "SHA-256 do ANALISE_PLANO_ESCLARECIMENTOS.md gravado no JSON")
    amb = d["ambiente"]
    checa(amb["python"] == platform.python_version() and amb["numpy"] == np.__version__
          and amb["scipy"] == scipy.__version__ and amb["h5py"] == h5py.__version__,
          f"versões reais gravadas no JSON (esclarecimento 6): Python {amb['python']}, numpy {amb['numpy']}, "
          f"scipy {amb['scipy']}, h5py {amb['h5py']}")
    rods = {r["id"]: r for r in d["rodadas"]}
    # métricas recuperadas
    piores = {"nominal": 0.0, "independente": 0.0, "t3": 0.0}
    for r in d["rodadas"]:
        if r["estado"] != "ok":
            continue
        b, a, c, s = r["bacia"], r["ano"], r["nome"], r["semente"]
        piores["nominal"] = max(piores["nominal"], abs(r["metricas"]["nse"] - nse_nominal(b, a, c, s)))
        piores["t3"] = max(piores["t3"], r["conferencias"]["dif_nse_results_json"])
    checa(piores["nominal"] < 1e-5, f"NSE recuperado igual ao escolhido em todas as rodadas (máx. dif. {piores['nominal']:.1e})")
    checa(piores["t3"] <= 1e-6, f"T3: NSE do consolida contra o do results.json (float32), máx. dif. {piores['t3']:.1e}")
    amostra = [("preto", 2021, "LSTM", 42), ("jg", 2019, "LSTM_DUH_Topmodel_PeOnly", 44), ("jg", 2023, "LSTM", 43)]
    for b, a, c, s in amostra:
        z = np.load(info["raiz"] / b / f"fold_{a}" / c / f"seed{s}" / "predictions.npz")
        ref = refs[(b, a)]
        ind = metricas_independentes(z["pred"][:, 0], z["target"][:, 0], z["target_ts"], ~ref["mask"])
        mc = rods[f"{b}/fold_{a}/{c}/seed{s}"]["metricas"]
        pior = max(abs(ind[k] - mc[k]) / max(1.0, abs(ind[k])) for k in ind)
        checa(pior < 1e-9, f"recálculo independente de {b} {a} {c} s{s} (nse, kge, lognse, pbias, flv, fhv, "
                           f"|pbias| jul-out): máx. dif. relativa {pior:.1e}")
    jg_mask = int(refs[("jg", 2019)]["mask"].sum())
    r = rods["jg/fold_2019/LSTM_DUH_Topmodel_PeOnly/seed44"]
    checa(jg_mask > 0 and r["n_pontuadas"] == r["n_horas"] - jg_mask,
          f"JG 2019: {jg_mask} horas da máscara fora das métricas (o lixo nelas não mexe no NSE)")
    # troca de semente
    rep = [x for x in d["reposicoes"] if x.get("contraste") == "C1" and x["bacia"] == "preto" and x["ano"] == 2022]
    checa(len(rep) == 1 and rep[0]["semente"] == 43 and rep[0]["reposta_por"] == 45,
          "falha definitiva da LSTM (Preto 2022, semente 43) trocada pela 45 nos dois braços do C1, declarada")
    par = d["contrastes"]["C1"]["pareamento"]["preto"]["2022"]
    checa(par["sementes"] == [42, 44, 45], f"C1, Preto 2022: sementes usadas {par['sementes']}")
    par4 = d["contrastes"]["C4"]["pareamento"]["preto"]["2022"]
    checa(par4["sementes"] == [42, 43, 44], "C4 (não usa a LSTM) segue com 42, 43 e 44 em 2022")
    cfg = d["por_config_ano"]["preto"]["LSTM"]["2022"]
    esperado = np.mean([nse_nominal("preto", 2022, "LSTM", s) for s in (42, 44, 45)])
    checa(cfg["sementes"] == [42, 44, 45] and abs(cfg["metricas"]["nse"] - esperado) < 1e-5,
          "média da LSTM em Preto 2022 com a semente 45 no lugar da 43")
    checa(any(x["id"] == "jg/fold_2019/LSTM_PETdist/seed44" for x in d["lotes_pulados"]["rodadas_com_lote_pulado"])
          and rods["jg/fold_2019/LSTM_PETdist/seed44"]["estado"] == "ok",
          "rodada com 0,5% de lotes pulados conta e aparece na lista de lotes pulados")
    # efeitos, p, Holm e leituras
    contr = {"C1": ("LSTM_DUH_Topmodel_PeOnly", "LSTM"), "C2": ("LSTM_DUH_Topmodel", "LSTM"),
             "C3": ("LSTM_DUH_SCS", "LSTM"), "C4": ("LSTM_DUH_SCS_PeOnly", "LSTM_DUH_SCS"),
             "C5": ("LSTM_DUH_Topmodel_PeOnly", "LSTM_PETdist"), "D1": ("LSTM_DUH_Topmodel_PeOnly",
                                                                     "LSTM_DUH_SCS_PeOnly"),
             "D2": ("LSTM_DUH_Topmodel_PeOnly", "LSTM_DUH_Topmodel"),
             "D3": ("LSTM_DUH_Topmodel_Baseflow", "LSTM_DUH_Topmodel"), "D4": ("LSTM_PET", "LSTM")}
    so_preto = {"D3"}
    duas = [c for c in contr if c not in so_preto]
    checa(all(d["contrastes"][c]["A"] == A and d["contrastes"][c]["B"] == B and
              d["contrastes"][c]["tipo"] == ("familia" if c.startswith("C") else "descritivo_com_p")
              for c, (A, B) in contr.items()), "os 9 contrastes com p: braços e tipo (D3 e D4 descritivos, sem Holm)")
    checa(not {"B1", "E1"} & set(d["contrastes"]), "B1 e E1 fora dos descritivos sem teste (viraram D3 e D4)")
    pior = 0.0
    for cid, (A, B) in contr.items():
        for b in cc.BACIAS:
            if cid in so_preto and b == "jg":
                continue
            for a in cc.ANOS[b]:
                esp = (DELTA[A] - DELTA[B]) * (1.0 + 0.25 * ((a % 3) - 1))
                pior = max(pior, abs(d["contrastes"][cid]["por_metrica"]["nse"]["por_bacia"][b]["efeitos"][str(a)] - esp))
    checa(pior < 2e-5, f"efeitos do ano recuperados nos 9 contrastes (12 bacia-anos; 5 no D3) (máx. dif. {pior:.1e})")
    nse_c = {cid: d["contrastes"][cid]["por_metrica"]["nse"] for cid in contr}
    checa(all(nse_c[c]["por_bacia"]["preto"]["p"] == 0.0625 for c in contr),
          "p do Preto = 0,0625 nos 9 contrastes com p")
    checa(all(nse_c[c]["por_bacia"]["jg"]["p"] == 0.015625 for c in duas),
          "p da JG = 0,015625 nos 8 contrastes das duas bacias")
    checa(all(nse_c[c]["sintese"]["p_principal"] == 0.00390625 and nse_c[c]["sintese"]["k_unidades"] == 9
              for c in duas), "p da síntese principal = 0,00390625 com 9 unidades nos 8 contrastes das duas bacias")
    s3 = nse_c["D3"]["sintese"]
    checa("jg" not in d["contrastes"]["D3"]["pareamento"] and "jg" not in nse_c["D3"]["por_bacia"]
          and s3["uma_bacia_so"] and s3["k_unidades"] == 5 and s3["p_principal"] == 0.0625,
          "D3 (Baseflow menos Topmodel) só no Preto mesmo com rodadas da JG: síntese de uma bacia, 5 unidades, p 0,0625")
    checa(d["contrastes"]["D4"]["pareamento"]["preto"]["2022"]["sementes"] == [42, 44, 45]
          and d["contrastes"]["D3"]["pareamento"]["preto"]["2022"]["sementes"] == [42, 43, 44],
          "D4 (usa a LSTM) troca a 43 pela 45 em Preto 2022; D3 (não usa) segue com 42, 43 e 44")
    for cid in ("D3", "D4"):
        bp = nse_c[cid]["por_bacia"]["preto"]
        checa(math.isfinite(bp["ic90"]["inferior"]) and bp["ic90"]["inferior"] <= bp["media"] <= bp["ic90"]["superior"]
              and bp["anos_favoraveis"] == 5 and bp["k"] == 5,
              f"{cid} no Preto: IC90 [{bp['ic90']['inferior']:.4f}, {bp['ic90']['superior']:.4f}] e 5/5 anos favoráveis")
    fam = {x.split(" & ")[0]: x for x in
           (saidas / "limpo_1" / "familia_principal.tex").read_text(encoding="utf-8").splitlines() if " & " in x}
    checa(" & NA & " in fam["D3"] and "5/5" in fam["D3"] and "7/7" in fam["D4"] and fam["D4"].count("5/5") == 1
          and fam["D3"].split(" & ")[6] == "" and fam["D4"].split(" & ")[6] == "" and fam["C1"].split(" & ")[6] != "",
          "tabela da família: D3 e D4 com IC90, p e anos favoráveis (D3 com NA na JG), sem p de Holm")
    h = d["holm_familia_nse"]
    checa(h["m"] == 5 and all(v == 0.01953125 for v in h["p_ajustado_por_contraste"].values())
          and all(h["rejeita"].values()), "Holm na família (m = 5): ajustados 0,01953125, todos abaixo de 0,05")
    lei = d["leituras_familia"]
    checa(all(lei[c]["diferenca"] and lei[c]["categoria"] in ("diferença", "diferença e equivalência")
              for c in ("C1", "C2", "C3", "C4", "C5")), "leitura: diferença nos 5 contrastes da família")
    coerente = all(lei[c]["categoria"] == {(True, True): "diferença e equivalência", (True, False): "diferença",
                                           (False, True): "equivalência", (False, False): "inconclusivo"}
                   [(lei[c]["diferenca"], lei[c]["equivalencia"])] for c in lei)
    ic1 = nse_c["C1"]["sintese"]["ic90"]
    checa(coerente and lei["C4"]["categoria"] == "diferença e equivalência",
          f"categorias coerentes com as duas condições; C4 (efeito ~0,015) também na equivalência; C1 (efeito ~0,040, "
          f"IC90 da síntese [{ic1['inferior']:.4f}, {ic1['superior']:.4f}]): {lei['C1']['categoria']}")
    # Tab. 3, conjunto, extra GR4H e s_tc
    tab = {lin["config"]: lin for lin in d["tab3"]["preto"]}
    esp_lstm = np.mean([np.mean([nse_nominal("preto", a, "LSTM", s) for s in ((42, 44, 45) if a == 2022 else
                                                                               (42, 43, 44))])
                        for a in cc.ANOS["preto"]])
    checa(abs(tab["LSTM"]["nse"] - esp_lstm) < 1e-5, f"Tab. 3, LSTM no Preto: NSE médio {tab['LSTM']['nse']:.6f}")
    checa(tab["LSTM_DUH_Topmodel_PeOnly"]["anos_favoraveis"] == 5 and tab["LSTM_DUH_Topmodel_PeOnly"]["k_delta"] == 5,
          "Tab. 3: anos favoráveis do PeOnly contra a LSTM = 5/5")
    bf = tab["LSTM_DUH_Topmodel_Baseflow"]
    checa(bf["sementes_delta_por_ano"] == [2, 3] and bf["pares_sem_reposicao_delta"] == 1 and bf["k_delta"] == 5
          and math.isfinite(bf["ic90_inferior"]),
          "Tab. 3: Baseflow sem a semente 45 fica com 2 sementes no delta de Preto 2022, registrado na linha, sem bloquear")
    t3tex = {x.split(" & ")[0]: x for x in
             (saidas / "limpo_1" / "tab3_preto.tex").read_text(encoding="utf-8").splitlines() if " & " in x}
    with open(saidas / "limpo_1" / "tab3_preto.csv", encoding="utf-8", newline="") as f:
        lstm_csv = next(x for x in csv.DictReader(f) if x["config"] == "LSTM")
    checa(t3tex["LSTM"].endswith("& --- & --- \\\\") and lstm_csv["delta_nse_lstm"] == "—"
          and lstm_csv["anos_favoraveis"] == "—" and lstm_csv["ic90_inferior"] == "—",
          "Tab. 3: a linha da LSTM leva o traço nas colunas do delta (LaTeX e CSV)")
    z = [np.load(info["raiz"] / "jg" / "fold_2020" / "LSTM" / f"seed{s}" / "predictions.npz")["pred"][:, 0]
         for s in cc.SEMENTES_BASE]
    ref = refs[("jg", 2020)]
    conj = metricas_independentes(np.mean(np.stack([x.astype(np.float64) for x in z]), axis=0), ref["q"], ref["ts"],
                                  ~ref["mask"])["nse"]
    checa(abs(d["por_config_ano"]["jg"]["LSTM"]["2020"]["conjunto"]["nse"] - conj) < 1e-12,
          "NSE do conjunto (média das previsões das 3 sementes) igual ao recálculo independente")
    gr = {(r["bacia"], r["ano"]): r for r in d["extras_rodadas"] if r["nome"] == "GR4H"}
    pior_gr = max(abs(gr[k]["metricas"]["nse"] - v) for k, v in info["nse_gr4h"].items())
    checa(len(gr) == 12 and pior_gr < 1e-5 and all(x["conferencias"]["indice_igual_h5"] is None for x in gr.values()),
          f"extra no formato do GR4H (sem target_idx) lido nos 12 folds, NSE recuperado (máx. dif. {pior_gr:.1e})")
    checa("GR4H" in tab, "o extra GR4H entra na Tab. 3 como linha descritiva")
    jg_stc = d["parametros_aprendidos"]["jg_s_tc_acima_de_2_8"]
    checa(len(jg_stc) == 7 and all(x["s_tc"] == 3.2 and x["massa_fora_240h_ponderada_area"] > 0 for x in jg_stc),
          f"JG com s_tc 3,2 > 2,8: {len(jg_stc)} rodadas listadas com a massa fora de 240 h "
          f"({jg_stc[0]['massa_fora_240h_ponderada_area']:.4f})")
    checa(d["conferencias"]["iuh_contra_t2b"].get("confere") is True, "réplica do IUH confere com o T2b")

    # determinismo: a segunda execução em outro processo dá o mesmo JSON, byte a byte
    cmd = [sys.executable, "-B", str(AQUI / "consolida_cv.py"), "--runs", "runs_teste/t4/runs_limpo", "--listas",
           "runs_teste/t4/listas/limpo.json", "--saida", "runs_teste/t4/saidas/limpo_2", "--base-extras",
           "runs_teste/t4/extras"]
    p = subprocess.run(cmd, cwd=str(AQUI), capture_output=True, text=True, encoding="utf-8", errors="replace")
    sha = [hashlib.sha256((saidas / x / "numeros_artigo.json").read_bytes()).hexdigest() for x in ("limpo_1", "limpo_2")]
    todos = [(saidas / x / "numeros_artigo.sha256").read_text(encoding="utf-8") for x in ("limpo_1", "limpo_2")]
    checa(p.returncode == 0 and sha[0] == sha[1] and todos[0] == todos[1],
          f"determinismo: mesmo SHA-256 em duas execuções, uma em outro processo ({sha[0][:16]}...), e as tabelas iguais")
    reg = (saidas / "limpo_1" / "numeros_artigo.sha256").read_text(encoding="utf-8").split()[0]
    checa(reg == sha[0], "numeros_artigo.sha256 confere com o JSON gravado")

    # corte 8 (P0, seção 11; esclarecimento 2): sem o Topmodel na JG, o C2 fica só no Preto, entra no Holm (m = 5) com
    # o p do Preto e sai inconclusivo por construção; os outros quatro não mudam
    rc = rodar_consolida(["--runs", "runs_teste/t4/runs_limpo", "--listas", "runs_teste/t4/listas/corte8.json",
                          "--saida", "runs_teste/t4/saidas/corte8", "--base-extras", "runs_teste/t4/extras"])
    d8 = json.loads((saidas / "corte8" / "numeros_artigo.json").read_text(encoding="utf-8"))
    s2 = d8["contrastes"]["C2"]["por_metrica"]["nse"]["sintese"]
    h8, l8 = d8["holm_familia_nse"], d8["leituras_familia"]
    outros = ("C1", "C3", "C4", "C5")
    checa(rc == 0 and not d8["bloqueantes"] and len(d8["cobertura"]["fora_da_lista"]) == 42,
          "corte 8: grade completa sem bloqueantes; as 42 rodadas da JG tiradas da lista ficam fora das contas")
    checa(s2["uma_bacia_so"] and s2["k_unidades"] == 5 and s2["p_principal"] == 0.0625
          and "jg" not in d8["contrastes"]["D2"]["por_metrica"]["nse"]["por_bacia"],
          "corte 8: C2 e D2 só no Preto; síntese do C2 com o p do Preto (0,0625, 5 unidades)")
    checa(h8["m"] == 5 and h8["p_ajustado_por_contraste"]["C2"] == 0.0625 and not h8["rejeita"]["C2"]
          and all(h8["p_ajustado_por_contraste"][c] == 0.01953125 and h8["rejeita"][c] for c in outros),
          "corte 8: Holm com m = 5; C2 ajustado 0,0625 (não rejeita), os outros quatro em 0,01953125")
    checa(l8["C2"]["categoria"] == "inconclusivo" and l8["C2"]["duas_bacias"] is False
          and all(l8[c]["categoria"] == lei[c]["categoria"] for c in outros),
          "corte 8: C2 inconclusivo por construção (uma bacia só); leituras dos outros quatro iguais às do cenário completo")

    # cenário com problemas
    destino = saidas / "problemas_definitivo"
    rc = rodar_consolida(["--runs", "runs_teste/t4/runs_problemas", "--listas", "runs_teste/t4/listas/problemas.json",
                          "--saida", "runs_teste/t4/saidas/problemas_definitivo", "--sem-extras"])
    checa(rc == 3 and not (destino / "numeros_artigo.json").exists(),
          f"com problemas e sem --provisorio: código {rc} (esperado 3) e nada gravado")
    rc = rodar_consolida(["--runs", "runs_teste/t4/runs_problemas", "--listas", "runs_teste/t4/listas/problemas.json",
                          "--saida", "runs_teste/t4/saidas/problemas_provisorio", "--sem-extras", "--provisorio"])
    d2 = json.loads((saidas / "problemas_provisorio" / "numeros_artigo.json").read_text(encoding="utf-8"))
    pr = d2["problemas"]
    checa(rc == 0 and d2["provisorio"] is True and d2["bloqueantes"], "com --provisorio: grava, marcado e com pendências")
    rec = [x for x in pr["pares_recusados"] if x["contraste"] == "C1"]
    checa(len(rec) == 1 and rec[0]["ano"] == 2023 and rec[0]["semente"] == 44 and "placa" in rec[0]["motivo"],
          "par com gpu_name diferente (C1, Preto 2023, semente 44) recusado e listado")
    checa(pr["faltando"] == ["preto/fold_2024/LSTM/seed43"], f"rodada faltando listada: {pr['faltando']}")
    inval = [x["id"] for x in pr["invalidas"]]
    checa(inval == ["preto/fold_2025/LSTM_DUH_Topmodel_PeOnly/seed42"],
          f"rodada com alvo diferente do h5 marcada inválida e fora das contas: {inval}")
    par = d2["contrastes"]["C1"]["pareamento"]["preto"]
    checa(par["2023"]["sementes"] == [42, 43] and par["2024"]["sementes"] == [42, 44]
          and par["2025"]["sementes"] == [43, 44], "C1 provisório: 2023 sem a 44, 2024 sem a 43, 2025 sem a 42")
    ef = d2["contrastes"]["C1"]["por_metrica"]["nse"]["por_bacia"]["preto"]["efeitos"]
    pior = max(abs(ef[str(a)] - DELTA["LSTM_DUH_Topmodel_PeOnly"] * (1.0 + 0.25 * ((a % 3) - 1))) for a in cc.ANOS["preto"])
    checa(pior < 2e-5, f"efeitos do C1 continuam certos com menos sementes (máx. dif. {pior:.1e})")
    tab = (saidas / "problemas_provisorio" / "tab3_preto.tex").read_text(encoding="utf-8")
    checa("PROVISIONAL" in tab and "PROVISÓRIO" in tab, "tabelas do modo provisório marcadas")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parte_a()
    parte_b()
    print(f"\nT4: {'PASSA' if not FALHAS else 'NÃO PASSA'} ({len(FALHAS)} falhas)")
    for f in FALHAS:
        print("  - " + f)
    sys.exit(0 if not FALHAS else 1)
