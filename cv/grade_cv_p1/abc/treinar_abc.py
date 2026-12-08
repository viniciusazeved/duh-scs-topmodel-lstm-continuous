#!/usr/bin/env python
"""ABC (modo B) nos folds da CV anual do P1: UMA rede, UMA semente, UM fold.

Adaptação de entrega_ABC/scripts/lumped_lstm.py (congelado, SHA-256 abaixo no LEIA-ME) para a
mesma linha de comando e as mesmas saídas do treinar_cv.py da grade. O modelo é o do ABC:
chuva média areal (ponderada por area_km2) da bacia, log1p, mais hora/23 e (mês-1)/11 (UTC),
3 canais, lookback 240 h, horizonte 1 h, 5 redes de backbones.py (copiado sem edição).

Mudanças em relação ao lumped_lstm.py, marcadas com [CV] no código (lista no LEIA-ME):
 a) dados: --data-path (h5 do fold) no lugar de dataset_58585000_{produto}.h5; só o modo B;
 b) H = 1 (--horizon, padrão 1); L por --lookback (padrão 240);
 c) janelas: as regras do ABC (alvo com vazão, janela de chuva sem NaN) mais a pulse_mask:
    janela de treino e de validação com alvo na máscara sai; o teste fica com todas;
 d) uma rede e uma semente por processo; --patience e --epochs viram argumentos, com os
    padrões do ABC (25 e 150);
 e) saídas iguais às do treinar_cv.py (results.json, predictions.npz, config.json) e
    instrumentação do gpuq_progress; guarda de treino degenerado (como a A1 da grade);
 f) calendário calculado vetorizado (mesmo valor do ABC, conferido no teste).
Nada mais muda: arquitetura, perda, AdamW 1e-3 e 1e-5, ReduceLROnPlateau 0,5/7, recorte de
gradiente, parada pela val NSE, lote 1024 e use_deterministic_algorithms do ABC.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # ABC l. 17

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))            # backbones.py (cópia sem edição)
sys.path.insert(1, str(AQUI.parent))     # gpuq_progress.py local da grade_cv_p1

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import random

import h5py
import numpy as np
import torch
import torch.nn as nn

from backbones import make_backbone, n_params

REDES = ["lstm", "gru", "transformer", "dlinear", "mlp"]   # as 5 redes da Tab. S5 do ABC
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def calendario(ts: np.ndarray):
    """hora UTC / 23 e (mês - 1) / 11, o mesmo do ABC (l. 49 e 50), vetorizado. [CV] f)"""
    ts = np.asarray(ts, dtype=np.int64)
    hora = ((ts // 3600) % 24).astype(np.float32) / 23.0
    mes = (ts.astype("datetime64[s]").astype("datetime64[M]").astype(np.int64) % 12).astype(np.float32) / 11.0
    return hora, mes


def carrega(h5_path: Path):
    """Chuva média areal ponderada por área (ABC l. 40 a 52) para treino, validação e teste."""
    with h5py.File(h5_path, "r") as f:                                  # [CV] a)
        area = f["ottobacia/area_km2"][:].astype(np.float32)
        out = {}
        for sp in ["train", "val", "test"]:
            P = np.clip(f[f"{sp}/precipitation"][:].astype(np.float32), 0, None)
            Q = f[f"{sp}/streamflow"][:].astype(np.float32)
            TS = f[f"{sp}/timestamps"][:].astype(np.int64)
            pm = (f[f"{sp}/pulse_mask"][:].astype(bool) if "pulse_mask" in f[sp]
                  else np.zeros(len(Q), dtype=bool))                    # [CV] c)
            Pag = (P * area[None, :]).sum(1) / area.sum()
            hora, mes = calendario(TS)
            out[sp] = {"Pag": Pag, "Q": Q, "hora": hora, "mes": mes, "ts": TS, "pm": pm}
    return out


def janelas(Pag, Q, pm, L, H, excluir_mascara):
    """Regras do ABC (l. 55 a 63) + máscara de pulsos [CV] c). Devolve (índices t, n excluídas).

    t é a última hora da janela de chuva; o alvo é t+1..t+H (com H=1, a hora seguinte).
    Equivale à AblationDataset da grade: início i = t-L+1, alvo em i+L.
    """
    T = Q.shape[0]
    t_ini, t_fim = L - 1, T - 1 - H
    qn = np.concatenate([[0], np.cumsum(np.isnan(Q))])
    pn = np.concatenate([[0], np.cumsum(np.isnan(Pag))])
    ts = np.arange(t_ini, t_fim + 1)
    alvo = (qn[ts + 1 + H] - qn[ts + 1]) > 0
    look = (pn[ts + 1] - pn[ts - L + 1]) > 0
    ok = ts[~(alvo | look)]
    if not excluir_mascara:
        return ok, 0
    mn = np.concatenate([[0], np.cumsum(pm.astype(np.int64))])
    na_mascara = (mn[ok + 1 + H] - mn[ok + 1]) > 0                       # [CV] c)
    return ok[~na_mascara], int(na_mascara.sum())


def nse_np(sim, obs):
    m = np.isfinite(sim) & np.isfinite(obs)
    sim, obs = sim[m], obs[m]
    den = np.sum((obs - obs.mean()) ** 2)
    return float(1 - np.sum((sim - obs) ** 2) / den) if den > 0 else float("nan")


def compute_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    """Mesma função do treinar_cv.py, para o test_metrics ser comparável."""
    mask = ~np.isnan(target) & ~np.isnan(pred)
    pred = pred[mask]
    target = target[mask]
    if len(pred) == 0:
        return {"nse": np.nan, "kge": np.nan, "rmse": np.nan, "pbias": np.nan}
    ss_res = np.sum((target - pred) ** 2)
    ss_tot = np.sum((target - np.mean(target)) ** 2)
    nse = 1 - ss_res / (ss_tot + 1e-10)
    r = np.corrcoef(pred, target)[0, 1] if len(pred) > 1 else 0
    alpha = np.std(pred) / (np.std(target) + 1e-10)
    beta = np.mean(pred) / (np.mean(target) + 1e-10)
    kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    rmse = np.sqrt(np.mean((pred - target) ** 2))
    pbias = 100 * np.sum(pred - target) / (np.sum(target) + 1e-10)
    return {"nse": nse, "kge": kge, "rmse": rmse, "pbias": pbias, "r": r}


def set_det(s):   # ABC l. 84 a 87, sem mudança
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def main() -> int:
    ap = argparse.ArgumentParser(description="ABC modo B em um fold da CV anual do P1")
    ap.add_argument("--model", required=True, choices=sorted(REDES + ["tcn", "mamba"]),
                    help="rede do backbones.py (as 5 do ABC: " + ", ".join(REDES) + ")")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--lookback", type=int, default=240)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=150)        # ABC l. 166
    ap.add_argument("--patience", type=int, default=25)       # ABC l. 90 (pac)
    ap.add_argument("--batch-size", type=int, default=1024)   # ABC l. 165
    a = ap.parse_args()

    h5_path = Path(a.data_path)
    if not h5_path.exists():
        print(f"[ERRO] Dataset não encontrado: {h5_path}")
        return 1
    L, H, seed, batch = a.lookback, a.horizon, a.seed, a.batch_size
    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = {"modo": "B", "canais": ["log1p(chuva media areal)", "hora/23", "(mes-1)/11"],
              "lookback": L, "horizon": H, "epochs": a.epochs, "patience": a.patience,
              "batch_size": batch, "lr": 1e-3, "weight_decay": 1e-5, "grad_clip": 1.0,
              "dropout": 0.1, "use_deterministic_algorithms": True}
    with open(out_dir / "config.json", "w") as f:
        json.dump({"config": config, "model_types": [a.model], "seed": seed,
                   "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                   "data_path": str(h5_path)}, f, indent=2)

    print(f"ABC modo B | rede={a.model} seed={seed} device={DEVICE}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    print(f"Dataset: {h5_path}\nLookback {L} h | Horizon {H} h | Epochs {a.epochs} | "
          f"Batch {batch} | Patience {a.patience}")

    dados = carrega(h5_path)
    idxs, excl = {}, {}
    for sp in dados:
        idxs[sp], excl[sp] = janelas(dados[sp]["Pag"], dados[sp]["Q"], dados[sp]["pm"], L, H,
                                     excluir_mascara=(sp != "test"))
    print("janelas: " + " ".join(f"{sp}={len(idxs[sp])}" for sp in idxs)
          + f" | fora pela máscara: train={excl['train']} val={excl['val']}")

    t_run0 = time.perf_counter()
    set_det(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    # ABC l. 92: nan_to_num só nos tensores; as janelas com NaN já saíram dos índices
    T = {sp: {k: torch.as_tensor(np.nan_to_num(dados[sp][k]), device=DEVICE)
              for k in ("Pag", "Q", "hora", "mes")} for sp in dados}
    look = torch.arange(-(L - 1), 1, device=DEVICE)
    fwd = torch.arange(1, H + 1, device=DEVICE)

    def batches(sp, idx, shuffle, g=None):   # ABC l. 97 a 109, sem mudança
        order = torch.randperm(len(idx), generator=g, device=DEVICE) if shuffle else torch.arange(len(idx), device=DEVICE)
        for i in range(0, len(idx), batch):
            t = idx[order[i:i + batch]]
            li = t.view(-1, 1) + look.view(1, -1)
            x = torch.cat([torch.log1p(T[sp]["Pag"][li]).unsqueeze(-1),
                           T[sp]["hora"][li].unsqueeze(-1), T[sp]["mes"][li].unsqueeze(-1)], -1)
            y = T[sp]["Q"][t.view(-1, 1) + fwd.view(1, -1)]
            yield x, y

    def prever(sp):
        model.eval(); s_, o_ = [], []
        with torch.no_grad():
            for x, y in batches(sp, it[sp], False):
                s_.append(torch.expm1(torch.clamp(torch.relu(model(x)), max=15.0)).cpu().numpy())
                o_.append(y.cpu().numpy())
        return np.concatenate(s_), np.concatenate(o_)

    model = make_backbone(a.model, 3, H=H, L=L).to(DEVICE)
    npar = n_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=7, min_lr=1e-6)
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    it = {sp: torch.as_tensor(idxs[sp], device=DEVICE) for sp in dados}
    best, ruim = -1e9, 0
    best_state = {k: t.clone() for k, t in model.state_dict().items()}
    hist = {"val_nse": [], "train_loss": [], "epoch_time_s": [], "pulados": [], "total": []}

    import gpuq_progress as progress   # [CV] e)
    tr = progress.track(total_epochs=a.epochs, name=f"ABC_{a.model}")

    for ep in range(a.epochs):
        t0 = time.perf_counter()
        model.train()
        n_pul = n_tot = 0
        soma_loss = 0.0
        n_ok = 0
        for x, y in batches("train", it["train"], True, g):
            n_tot += 1
            pl = model(x)
            loss = nn.functional.mse_loss(pl, torch.log1p(torch.clamp(y, min=0))) \
                + 0.01 * nn.functional.mse_loss(torch.expm1(torch.clamp(torch.relu(pl), max=15.0)), y)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(loss):
                opt.step()
                soma_loss += float(loss); n_ok += 1
            else:
                n_pul += 1
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tempo = time.perf_counter() - t0

        s, o = prever("val")
        vi = min(5, H - 1)
        v = nse_np(s[:, vi], o[:, vi])
        if np.isfinite(v):
            sched.step(v)
        hist["val_nse"].append(v); hist["train_loss"].append(soma_loss / max(n_ok, 1))
        hist["epoch_time_s"].append(tempo); hist["pulados"].append(n_pul); hist["total"].append(n_tot)
        tr.epoch(ep + 1, metrics={"val_nse": float(v), "loss": hist["train_loss"][-1]})
        print(f"  ép {ep + 1}: loss {hist['train_loss'][-1]:.4f} val_nse {v:.4f} {tempo:.1f} s", flush=True)
        if np.isfinite(v) and v > best + 1e-5:
            best, best_state, ruim = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            ruim += 1
            if ruim >= a.patience:
                break

    if best <= -1e9:   # [CV] e) guarda como a A1 da grade: nenhuma época com val NSE finito
        print("[ERRO] Treino degenerado: nenhuma época com val NSE finito.")
        return 1
    model.load_state_dict(best_state)
    torch.save(best_state, out_dir / "best_model.pt")

    pred, targ = prever("test")                                    # m3/s, (n, H)
    tes = dados["test"]
    target_idx = idxs["test"] + H                                  # hora absoluta do alvo (H=1)
    target_ts = tes["ts"][target_idx]
    mask_alvo = tes["pm"][target_idx]
    pont = ~mask_alvo
    test_metrics = compute_metrics(pred[pont, 0], targ[pont, 0])
    test_metrics_todas = compute_metrics(pred[:, 0], targ[:, 0])
    elapsed = time.perf_counter() - t_run0
    frac = [p / t if t else 0.0 for p, t in zip(hist["pulados"], hist["total"])]
    print(f"Test NSE (pontuadas {int(pont.sum())} de {len(pont)}): {test_metrics['nse']:.4f}; "
          f"todas: {test_metrics_todas['nse']:.4f}")

    results = {
        "model_name": f"ABC_{a.model}", "model_type": a.model, "n_params": int(npar),
        "config": config,
        "protocolo": {"origem": "entrega_ABC/scripts/lumped_lstm.py (modo B, H=1)",
                      "entrada": "log1p(chuva media areal ponderada por area_km2) + hora/23 + (mes-1)/11",
                      "batch_size": batch, "use_deterministic_algorithms": True,
                      "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                      "otimizador": "AdamW lr 1e-3 wd 1e-5", "scheduler": "ReduceLROnPlateau max 0.5/7 min 1e-6",
                      "parada": f"val NSE@1h, melhora > 1e-5, paciencia {a.patience}",
                      "perda": "mse(log1p) + 0.01 mse(expm1(clamp(relu,15)))", "grad_clip": 1.0},
        "test_metrics": test_metrics, "test_metrics_todas": test_metrics_todas,
        "n_test_janelas": int(len(pont)), "n_test_pontuadas": int(pont.sum()),
        "n_train_janelas": int(len(idxs["train"])), "n_val_janelas": int(len(idxs["val"])),
        "n_train_excluidas_mascara": excl["train"], "n_val_excluidas_mascara": excl["val"],
        "test_by_horizon": {"1h": test_metrics_todas},
        "learned_params": {}, "best_val_nse": float(best),
        "epochs_trained": len(hist["val_nse"]),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vram_pico_mb": (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
        "elapsed_s": elapsed,
        "epoch_time_mean_s": float(np.mean(hist["epoch_time_s"])),
        "epoch_time_median_s": float(np.median(hist["epoch_time_s"])),
        "epoch_times_s": hist["epoch_time_s"],
        "val_nse_por_epoca": hist["val_nse"], "train_loss_por_epoca": hist["train_loss"],
        "lotes_pulados_por_epoca": hist["pulados"], "lotes_total_por_epoca": hist["total"],
        "fracao_pulada_max": max(frac) if frac else 0.0,
        "previsoes_finitas": bool(np.isfinite(pred).all()),
        "torch": torch.__version__,
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    np.savez(out_dir / "predictions.npz", pred=pred.astype(np.float32), target=targ.astype(np.float32),
             target_idx=target_idx, target_ts=target_ts, pulse_mask=mask_alvo)
    tr.done(metrics={"best_val_nse": float(best)})

    if not np.isfinite(test_metrics["nse"]):
        print(f"[FALHA] NSE principal não finito: {test_metrics['nse']}")
        return 1
    print(f"[OK] Resultados salvos em: {out_dir} | NSE@1h={test_metrics['nse']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
