#!/usr/bin/env python
"""Le a simulacao do R de cada fold, grava predictions.npz e params.json e escreve o resumo.
Uso: python -B finaliza_gr4h_cv.py
pred/target em m3/s, formato (n,1), nas horas do ano de TESTE com vazao observada;
target_ts epoch UTC (s); pulse_mask bool. Metricas fora da pulse_mask.
"""
from __future__ import annotations
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
DIRS = {"preto": BASE / "preto_dados" / "dataset_v2c" / "folds", "jg": BASE / "jg_dados" / "dataset_v2c3" / "folds"}
NOMES = {"preto": "Preto (58585000)", "jg": "Jacare-Guacu (62776800)"}


def nse(o, s): return 1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2)


def kge(o, s):
    r = np.corrcoef(o, s)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)


def main():
    linhas, erros = [], []
    for bacia, d in DIRS.items():
        folds = json.loads((d / "folds.json").read_text(encoding="utf-8"))["folds"]
        for ano in sorted(int(k) for k in folds):
            sd = HERE / "saida" / bacia / f"fold_{ano}"
            try:
                par = dict(l.split("=") for l in (sd / "params_r.txt").read_text().split())
                sim = pd.read_csv(sd / "sim_continua.csv")
                inp = pd.read_csv(HERE / "entrada" / bacia / f"fold_{ano}.csv")
                with h5py.File(d / f"fold_{ano}.h5", "r") as f:
                    area = float(f["ottobacia/area_km2"][:].astype(np.float64).sum())
                    ts = f["test/timestamps"][:]
                    q = f["test/streamflow"][:].astype(np.float64)
                    pm = f["test/pulse_mask"][:].astype(bool)
                t = pd.to_datetime(sim["Dates"], utc=True)
                sim_ts = (t.astype("int64") // 10**9 if t.dt.unit == "s" else t.astype("int64") // (10**9 if t.dt.unit == "ns" else 10**6)).to_numpy()
                sim_ts = np.asarray(((t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()).to_numpy(), dtype=np.int64)
                sel = np.isfinite(q)
                assert sel.sum() == folds[str(ano)]["test"]["horas_com_vazao"]
                tts = ts[sel]
                pos = pd.Series(np.arange(len(sim_ts)), index=sim_ts).reindex(tts)
                assert not pos.isna().any(), "hora de teste fora da simulacao (aquecimento?)"
                qsim = sim["Qsim_mm"].to_numpy()[pos.astype(int).to_numpy()] * area / 3.6
                assert np.isfinite(qsim).all()
                target = q[sel]
                mask = pm[sel]
                np.savez(sd / "predictions.npz", pred=qsim.reshape(-1, 1).astype(np.float32),
                         target=target.reshape(-1, 1).astype(np.float32), target_ts=tts.astype(np.int64),
                         pulse_mask=mask)
                params = {"X1": float(par["X1"]), "X2": float(par["X2"]), "X3": float(par["X3"]), "X4": float(par["X4"]),
                          "NSE_calibracao": float(par["NSE_cal"]), "tempo_calibracao_s": float(par["tempo_s"]),
                          "area_km2": area, "n_horas_teste": int(sel.sum()), "n_horas_fora_mascara": int((~mask).sum())}
                (sd / "params.json").write_text(json.dumps(params, indent=1), encoding="utf-8")
                o, s = target[~mask], qsim[~mask]
                linhas.append(dict(bacia=bacia, ano=ano, nse=nse(o, s), kge=kge(o, s), **params))
                print(bacia, ano, round(nse(o, s), 4), round(kge(o, s), 4), flush=True)
            except Exception as e:  # registra e segue
                erros.append((bacia, ano, repr(e)))
                print("ERRO", bacia, ano, repr(e), flush=True)
    df = pd.DataFrame(linhas)
    df.to_csv(HERE / "metricas_gr4h_cv.csv", index=False)
    (HERE / "erros.json").write_text(json.dumps(erros, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
