"""T2 do plano (final.md, 3.6): conferência independente das janelas e da máscara de pulsos.

Para cada rodada de runs_teste/t1 já concluída, recalcula a partir do h5 do fold, sem usar o
treinador, quantas janelas valem em cada split, quantas a máscara tira do treino e da validação
e quais horas do teste ficam pontuadas; compara com o results.json e com o predictions.npz.

Uso: python -B conferir_t2.py   (de dentro de grade_cv_p1)
"""

import json
from pathlib import Path

import h5py
import numpy as np

AQUI = Path(__file__).resolve().parent


def esperado(h5, split, lookback, horizonte=1):
    with h5py.File(h5, "r") as f:
        p = f[f"{split}/precipitation"][:]
        q = f[f"{split}/streamflow"][:]
        ts = f[f"{split}/timestamps"][:]
        m = f[f"{split}/pulse_mask"][:].astype(bool) if "pulse_mask" in f[split] else np.zeros(len(q), bool)
    assert horizonte == 1
    n = len(q) - lookback - horizonte + 1
    i = np.arange(n)
    t = i + lookback
    linha_nan = np.isnan(p).any(axis=1)
    cs = np.concatenate([[0], np.cumsum(linha_nan)])
    ok = np.isfinite(q[t]) & ((cs[i + lookback] - cs[i]) == 0)
    return {"base": int(ok.sum()), "mascara": int((ok & m[t]).sum()),
            "alvos": t[ok], "mascara_alvos": m[t[ok]], "ts_alvos": ts[t[ok]]}


def main():
    falhas = 0
    linhas = 0
    for rj in sorted((AQUI / "runs_teste" / "t1").glob("*/fold_*/*/seed42/results.json")):
        pasta = rj.parent
        r = json.loads(rj.read_text(encoding="utf-8"))
        cfg = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
        h5, lb = cfg["data_path"], cfg["config"]["lookback"]
        assert cfg["config"]["horizon"] == 1
        tr, va, te = (esperado(h5, s, lb) for s in ("train", "val", "test"))
        npz = np.load(pasta / "predictions.npz")
        conf = {
            "treino": (r["n_train_janelas"], tr["base"] - tr["mascara"]),
            "treino fora": (r["n_train_excluidas_mascara"], tr["mascara"]),
            "validação": (r["n_val_janelas"], va["base"] - va["mascara"]),
            "validação fora": (r["n_val_excluidas_mascara"], va["mascara"]),
            "teste": (r["n_test_janelas"], te["base"]),
            "teste pontuadas": (r["n_test_pontuadas"], te["base"] - te["mascara"]),
        }
        ok = all(a == b for a, b in conf.values())
        ok_npz = (np.array_equal(npz["target_idx"], te["alvos"])
                  and np.array_equal(npz["pulse_mask"].astype(bool), te["mascara_alvos"])
                  and np.array_equal(npz["target_ts"], te["ts_alvos"]))
        linhas += 1
        if not (ok and ok_npz):
            falhas += 1
        nome = "/".join(rj.parts[-5:-2])
        print(f"{'ok ' if ok and ok_npz else 'ERRO'} {nome} L{lb}: "
              + "; ".join(f"{k} {a} (esperado {b})" for k, (a, b) in conf.items())
              + f"; npz {'igual' if ok_npz else 'DIFERENTE'}")
    print(f"T2: {linhas} rodadas conferidas, {falhas} com diferença -> {'PASSA' if linhas and not falhas else 'NÃO PASSA'}")


if __name__ == "__main__":
    main()
