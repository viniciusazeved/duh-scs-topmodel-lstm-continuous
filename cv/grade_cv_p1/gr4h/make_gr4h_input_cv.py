#!/usr/bin/env python
"""Monta a entrada do GR4H por bacia e por fold (CV por ano civil do Paper 1, nova versao).

Serie continua desde o inicio da grade ate o fim dos anos com vazao (truncada na ultima hora com
forcante finita). P e E: media ponderada pela area das unidades. Qmm = Q*3.6/area_total.
Qcal (vazao de calibracao, mm/h) so existe nas horas de TREINO do fold e fora da pulse_mask.
Qobs_all (mm/h) e a vazao observada de qualquer split (so para conferencia).
Uso: python -B make_gr4h_input_cv.py
"""
from __future__ import annotations
import json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]  # nova_versao
BACIAS = {
    "preto": {"dir": BASE / "preto_dados" / "dataset_v2c" / "folds", "grade_ini": "2020-01-01"},
    "jg": {"dir": BASE / "jg_dados" / "dataset_v2c3" / "folds", "grade_ini": "2016-01-01"},
}
SPLITS = ("train", "val", "test")


def monta(bacia: str, ano: int) -> dict:
    cfg = BACIAS[bacia]
    meta = json.loads((cfg["dir"] / "folds.json").read_text(encoding="utf-8"))["folds"][str(ano)]
    with h5py.File(cfg["dir"] / f"fold_{ano}.h5", "r") as f:
        area = f["ottobacia/area_km2"][:].astype(np.float64)
        ts = f["test/timestamps"][:]
        for s in SPLITS:
            assert (f[f"{s}/timestamps"][:] == ts).all(), "grade diferente entre splits"
        w = area / area.sum()
        # forcante igual nos tres splits (conferido na grade inteira)
        P = f["test/precipitation"][:].astype(np.float64)
        E = f["test/pet"][:].astype(np.float64)
        for s in ("train", "val"):
            a = f[f"{s}/precipitation"][:]
            assert np.array_equal(a, f["test/precipitation"][:], equal_nan=True), f"P difere em {s}"
        q = {s: f[f"{s}/streamflow"][:].astype(np.float64) for s in SPLITS}
        pm = {s: f[f"{s}/pulse_mask"][:].astype(bool) for s in SPLITS}
    Pm = (P * w[:, None].T).sum(axis=1)
    Em = (E * w[:, None].T).sum(axis=1)
    finite = np.isfinite(Pm) & np.isfinite(Em)
    # conferencia: splits de vazao disjuntos
    comb = np.full(len(ts), np.nan)
    for s in SPLITS:
        ok = np.isfinite(q[s])
        assert not np.isfinite(comb[ok]).any(), "vazao em dois splits"
        comb[ok] = q[s][ok]
    anos_flow = pd.to_datetime(ts[np.isfinite(comb)], unit="s").year
    fim_ano = pd.Timestamp(f"{anos_flow.max()}-12-31 23:00")
    t = pd.to_datetime(ts, unit="s")
    keep = t <= fim_ano
    # trunca na ultima hora finita
    last_ok = np.where(finite & keep)[0].max()
    n = last_ok + 1
    assert finite[:n].all(), "NaN de forcante dentro da corrida"
    assert not np.isfinite(comb[n:]).any(), "vazao apos o fim da corrida"
    area_tot = float(area.sum())
    qcal_m3 = q["train"].copy()
    qcal_m3[pm["train"]] = np.nan
    df = pd.DataFrame({
        "Dates": t[:n].strftime("%Y-%m-%d %H:%M:%S"),
        "P": Pm[:n], "E": Em[:n],
        "Qcal": qcal_m3[:n] * 3.6 / area_tot,
        "Qobs_all": comb[:n] * 3.6 / area_tot,
    })
    out = HERE / "entrada" / bacia
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"fold_{ano}.csv", index=False, float_format="%.9g")
    return {"bacia": bacia, "ano": ano, "n_horas": int(n), "ini": str(t[0]), "fim": str(t[n - 1]),
            "area_km2": area_tot, "n_cal": int(np.isfinite(df.Qcal).sum()),
            "n_teste_com_vazao": int(np.isfinite(q["test"]).sum()),
            "n_teste_laudo": meta["test"]["horas_com_vazao"]}


if __name__ == "__main__":
    log = []
    for bacia, cfg in BACIAS.items():
        anos = sorted(int(k) for k in json.loads((cfg["dir"] / "folds.json").read_text(encoding="utf-8"))["folds"])
        for ano in anos:
            r = monta(bacia, ano)
            assert r["n_teste_com_vazao"] == r["n_teste_laudo"], r
            print(r, flush=True)
            log.append(r)
    (HERE / "entrada" / "resumo_entrada.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
