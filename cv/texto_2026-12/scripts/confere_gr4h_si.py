#!/usr/bin/env python
"""Conferencia independente dos numeros do GR4H por fold citados no SI (S6).

Le, so para leitura, a simulacao continua do R (sim_continua.csv) de cada fold e a vazao
de teste do fold (h5), alinha pelo carimbo UTC, converte mm/h em m3/s pela soma das areas
das unidades e recalcula NSE e KGE fora da mascara de pulsos. Compara com
metricas_gr4h_cv.csv e grava numeros_si_gr4h.json nesta pasta (texto_2026-12).
Uso: python -B scripts/confere_gr4h_si.py
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parents[1]
NV = AQUI.parent
GR = NV / "grade_cv_p1" / "gr4h"
FOLDS = {"preto": NV / "preto_dados" / "dataset_v2c" / "folds", "jg": NV / "jg_dados" / "dataset_v2c3" / "folds"}


def nse(o, s):
    return float(1 - np.sum((s - o) ** 2) / np.sum((o - o.mean()) ** 2))


def kge(o, s):
    r = np.corrcoef(o, s)[0, 1]
    return float(1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2))


def main() -> None:
    ref = pd.read_csv(GR / "metricas_gr4h_cv.csv")
    saida = {"script": str(Path(__file__).resolve()), "fonte_ref": str(GR / "metricas_gr4h_cv.csv"), "bacias": {}}
    for bacia, d in FOLDS.items():
        meta = json.loads((d / "folds.json").read_text(encoding="utf-8"))["folds"]
        linhas = []
        for ano in sorted(int(k) for k in meta):
            with h5py.File(d / f"fold_{ano}.h5", "r") as f:
                area = float(np.asarray(f["ottobacia/area_km2"][:], dtype=np.float64).sum())
                ts = np.asarray(f["test/timestamps"][:], dtype=np.int64)
                q = np.asarray(f["test/streamflow"][:], dtype=np.float64)
                pm = np.asarray(f["test/pulse_mask"][:]).astype(bool)
            sim = pd.read_csv(GR / "saida" / bacia / f"fold_{ano}" / "sim_continua.csv")
            t = pd.to_datetime(sim["Dates"], utc=True)
            st = ((t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()).to_numpy().astype(np.int64)
            serie = pd.Series(sim["Qsim_mm"].to_numpy(dtype=np.float64), index=st)
            ok = np.isfinite(q) & ~pm
            qs = serie.reindex(ts[ok]).to_numpy() * area / 3.6
            assert np.isfinite(qs).all()
            o = q[ok]
            r = ref[(ref.bacia == bacia) & (ref.ano == ano)].iloc[0]
            linha = dict(ano=ano, nse=round(nse(o, qs), 4), kge=round(kge(o, qs), 4),
                         nse_ref=round(float(r.nse), 4), kge_ref=round(float(r.kge), 4),
                         nse_calib=round(float(r.NSE_calibracao), 3), horas=int(ok.sum()),
                         horas_pulso_teste=int((np.isfinite(q) & pm).sum()),
                         val=meta[str(ano)]["val"]["anos"], treino=meta[str(ano)]["train"]["anos"])
            linha["bate"] = abs(linha["nse"] - linha["nse_ref"]) < 1e-3 and abs(linha["kge"] - linha["kge_ref"]) < 1e-3
            linhas.append(linha)
            print(bacia, linha, flush=True)
        df = pd.DataFrame(linhas)
        saida["bacias"][bacia] = dict(
            folds=linhas,
            nse_media=round(float(df.nse.mean()), 3), kge_media=round(float(df.kge.mean()), 3),
            nse_min=round(float(df.nse.min()), 3), nse_max=round(float(df.nse.max()), 3),
            kge_min=round(float(df.kge.min()), 3), kge_max=round(float(df.kge.max()), 3),
            nse_calib_min=round(float(df.nse_calib.min()), 3), nse_calib_max=round(float(df.nse_calib.max()), 3),
            todos_batem=bool(df.bate.all()))
        print(bacia, {k: v for k, v in saida["bacias"][bacia].items() if k != "folds"}, flush=True)
    (AQUI / "numeros_si_gr4h.json").write_text(json.dumps(saida, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
