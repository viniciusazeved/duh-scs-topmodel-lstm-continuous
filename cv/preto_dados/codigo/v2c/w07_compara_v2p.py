"""V2c_P, w07 (só relato, não decide nada): onde a V2c_P difere da V2_P, no h5 da chuva e nos datasets.

Esperado: a V1, a grade e as unidades iguais byte a byte; a precipitação, o volume diário, o padrão e a contagem de
postos diferentes só nos dias convencionais mexidos pela C2 (postos e anos corrigidos) e pela C3 (os 5 dias das
retiradas) e nos dias em que a IDW usa esses postos; nos datasets, todo conjunto fora a precipitação com os mesmos bytes.

    ..\\..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w07_compara_v2p.py
Saída: ../../chuva_v2c/relatorio_w07_compara_v2p.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import chuva_lib as cl  # noqa: E402
from chuva_comum import CHUVA, CHUVA_V2C, ESTATICOS, PRETO, agora_local, grava_json, inicia_log  # noqa: E402

A, B = CHUVA_V2C / "chuva_v2c_58585000.h5", CHUVA / "chuva_v2_58585000.h5"


def main() -> None:
    inicia_log("w07")
    rel = {"inicio": agora_local(), "h5": {}}
    with h5py.File(A, "r") as fa, h5py.File(B, "r") as fb:
        for k in fb.keys():
            rel["h5"][k] = bool(fa[k][()].tobytes() == fb[k][()].tobytes())
        grade = pd.to_datetime(fb["timestamps"][:].astype("int64"), unit="s", utc=True)
        pa, pb = fa["precipitation"][:].astype(np.float64), fb["precipitation"][:].astype(np.float64)
        ca, cb = fa["convencional_ottobacia_mm_dia"][:].astype(np.float64), fb["convencional_ottobacia_mm_dia"][:].astype(np.float64)
        dias = pd.to_datetime(fb["dias_convencionais"][:].astype("int64"), unit="s")
        pad_a, pad_b = fa["padrao_v2"][:], fb["padrao_v2"][:]
    with h5py.File(ESTATICOS / "estaticos_58585000.h5", "r") as f:
        area = f["ottobacia/area_km2"][:].astype(np.float64)
    w = area / area.sum()
    dif_h = ~((pa == pb) | (np.isnan(pa) & np.isnan(pb)))
    dia_h = cl.dia_convencional(grade.tz_convert(None) - cl.TZ, 0)
    dias_dif = sorted({str(d.date()) for d in pd.DatetimeIndex(dia_h)[dif_h.any(axis=1)]})
    dif_c = ~((ca == cb) | (np.isnan(ca) & np.isnan(cb)))
    rel["precipitacao"] = {"horas_unidade_diferentes": int(dif_h.sum()), "horas_diferentes": int(dif_h.any(axis=1).sum()),
                           "dias_convencionais_com_hora_diferente": dias_dif,
                           "max_abs_dif_mm_h": float(np.nanmax(np.abs(pa - pb)))}
    rel["volume_diario"] = {"dias_diferentes": [str(d.date()) for d in dias[dif_c.any(axis=1)]],
                            "dias_unidade_diferentes": int(dif_c.sum()),
                            "padrao_dias_unidade_diferentes": int((pad_a != pad_b).sum()),
                            "dias_com_padrao_diferente": [str(d.date()) for d in dias[(pad_a != pad_b).any(axis=1)]]}
    loc = grade.tz_convert(None) - cl.TZ
    ba = pd.Series(np.nansum(pa * w[None, :], axis=1), index=loc)
    bb = pd.Series(np.nansum(pb * w[None, :], axis=1), index=loc)
    rel["bacia_anual_mm"] = {int(a): {"V2c_P": round(float(ba[ba.index.year == a].sum()), 1),
                                      "V2_P": round(float(bb[bb.index.year == a].sum()), 1)} for a in range(2020, 2026)}
    # datasets: todo conjunto fora a precipitação com os mesmos bytes
    ds = {}
    for arq in ["dataset_58585000_v2.h5"] + [f"folds/fold_{y}.h5" for y in range(2021, 2026)]:
        with h5py.File(PRETO / "dataset_v2c" / arq, "r") as fa, h5py.File(PRETO / "dataset" / arq, "r") as fb:
            nomes = []
            fb.visititems(lambda n, o: nomes.append(n) if isinstance(o, h5py.Dataset) else None)
            iguais = {n: bool(fa[n][()].tobytes() == fb[n][()].tobytes()) for n in nomes}
            ds[arq] = {"conjuntos": len(nomes), "diferentes": sorted(n for n, v in iguais.items() if not v)}
    rel["datasets"] = ds
    rel["datasets_so_precipitacao_difere"] = bool(all(all(x.endswith("/precipitation") for x in v["diferentes"])
                                                      for v in ds.values()))
    rel["fim"] = agora_local()
    grava_json(CHUVA_V2C / "relatorio_w07_compara_v2p.json", rel)
    print({k: v for k, v in rel.items() if k not in ("datasets",)})
    print("datasets:", {k: v["diferentes"] for k, v in ds.items()}, "| só a precipitação difere:",
          rel["datasets_so_precipitacao_difere"])


if __name__ == "__main__":
    main()
