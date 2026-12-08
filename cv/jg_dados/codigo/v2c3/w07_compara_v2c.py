"""V2c3, passo w07: onde a V2c3 difere da V2c (item 7.4 do `../../chuva/v2c3/CRITERIOS_V2C3.md`). Código novo, só relato.

1. h5 da chuva: V2c3 contra V2c e s2 da V2c3 contra s2 da V2c, conjunto a conjunto; nos conjuntos diários, os dias
   convencionais que mudam; na `precipitation`, os dias convencionais das horas que mudam. Esperado: só os dias das
   retiradas da C3 (c3_retirados.csv) e a V1 igual.
2. Datasets: dataset_v2c3 contra dataset_v2c e dataset_s2c3 contra dataset_s2 (h5 base e 7 folds): todo conjunto fora a
   precipitação com os mesmos bytes; na precipitação, as horas que mudam, por dia convencional.

    ..\\..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w07_compara_v2c.py
Saídas: ../../dataset_v2c3/relatorio_w07_compara_dataset_v2c.json, ../../dataset_s2c3/relatorio_w07_compara_dataset_s2.json
e ../../chuva/v2c3/relatorio_w07_compara_chuva_v2c.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import v2c_lib as vl  # noqa: E402
from v2c_lib import cl  # noqa: E402

DIARIOS = ("padrao_v2", "convencional_ottobacia_mm_dia", "convencionais_no_dia")


def dias_c3() -> list[str]:
    t = pd.read_csv(vl.V2C3 / "c3_retirados.csv", dtype={"codigo": str})
    return sorted(set(t.dia))


def dia_conv(ts_s: np.ndarray) -> pd.DatetimeIndex:
    utc = pd.to_datetime(ts_s.astype("int64"), unit="s")
    return cl.dia_convencional(utc - vl.TZ, 0)


def difere(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if x.dtype.kind == "f":
        return ~((x == y) | (np.isnan(x) & np.isnan(y)))
    return x != y


def chuva(a: Path, b: Path) -> dict:
    out = {"a": str(a), "b": str(b), "conjuntos": {}}
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        ts = fa["timestamps"][:]
        dias = pd.to_datetime(fa["dias_convencionais"][:].astype("int64"), unit="s")
        for n in sorted(fa.keys()):
            x, y = fa[n][...], fb[n][...]
            r = {"bytes_iguais": bool(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes())}
            if not r["bytes_iguais"] and x.shape == y.shape:
                m = difere(x, y)
                r["celulas_diferentes"] = int(m.sum())
                if n == "precipitation":
                    lin = m.any(axis=1)
                    r["horas_diferentes"] = int(lin.sum())
                    r["dias_convencionais"] = sorted({str(t.date()) for t in dia_conv(ts)[lin]})
                    r["dif_max_mm_h"] = float(np.nanmax(np.abs(x.astype(np.float64) - y.astype(np.float64))))
                elif n in DIARIOS:
                    lin = m.any(axis=1) if m.ndim == 2 else m
                    r["dias_convencionais"] = sorted({str(t.date()) for t in dias[lin]})
            out["conjuntos"][n] = r
    return out


def dataset(pa: Path, pb: Path) -> dict:
    arquivos = ["dataset_62776800_v2.h5"] + [f"folds/fold_{y}.h5" for y in range(2017, 2024)]
    out = {"a": str(pa), "b": str(pb), "arquivos": {}}
    for arq in arquivos:
        r = {"iguais_fora_precipitacao": True, "conjuntos_comparados": 0, "precipitacao": {}}
        with h5py.File(pa / arq, "r") as fa, h5py.File(pb / arq, "r") as fb:
            nomes = []
            fa.visititems(lambda n, o: nomes.append(n) if isinstance(o, h5py.Dataset) else None)
            for n in nomes:
                x, y = fa[n][...], fb[n][...]
                r["conjuntos_comparados"] += 1
                igual = bool(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes())
                if n.endswith("precipitation"):
                    grupo = n.rsplit("/", 1)[0]
                    m = difere(x, y).any(axis=1)
                    ts = fa[f"{grupo}/timestamps"][:]
                    r["precipitacao"][n] = {"bytes_iguais": igual, "horas_diferentes": int(m.sum()),
                                            "dias_convencionais": sorted({str(t.date()) for t in dia_conv(ts)[m]})}
                elif not igual:
                    r["iguais_fora_precipitacao"] = False
                    r.setdefault("diferentes", []).append(n)
        out["arquivos"][arq] = r
    out["todos_iguais_fora_precipitacao"] = bool(all(v["iguais_fora_precipitacao"] for v in out["arquivos"].values()))
    dd = set()
    for v in out["arquivos"].values():
        for p in v["precipitacao"].values():
            dd |= set(p["dias_convencionais"])
    out["dias_convencionais_com_precipitacao_diferente"] = sorted(dd)
    return out


def main() -> None:
    vl.inicia_log("w07")
    c3 = dias_c3()
    print("dias das retiradas da C3:", c3)
    rc = {"inicio": vl.agora_local(), "dias_c3": c3,
          "v2c3_contra_v2c": chuva(vl.V2C3 / "chuva_v2c3_62776800.h5", vl.V2C / "chuva_v2c_62776800.h5"),
          "s2c3_contra_s2": chuva(vl.V2C3 / "chuva_v2c3_s2_62776800.h5", vl.V2C / "chuva_v2c_s2_62776800.h5")}
    for k in ("v2c3_contra_v2c", "s2c3_contra_s2"):
        cj = rc[k]["conjuntos"]
        mud = set()
        for n, r in cj.items():
            mud |= set(r.get("dias_convencionais", []))
        rc[k]["dias_que_mudam"] = sorted(mud)
        rc[k]["so_dias_da_c3"] = bool(mud <= set(c3))
        rc[k]["v1_igual"] = bool(cj["precipitation_v1"]["bytes_iguais"])
        print(k, {n: {kk: vv for kk, vv in r.items() if kk != "dias_convencionais"} for n, r in cj.items()})
        print(k, "dias que mudam:", rc[k]["dias_que_mudam"], "| só dias da C3:", rc[k]["so_dias_da_c3"],
              "| V1 igual:", rc[k]["v1_igual"])
    rc["fim"] = vl.agora_local()
    vl.grava_json(vl.V2C3 / "relatorio_w07_compara_chuva_v2c.json", rc)
    for a, b, nome in ((vl.JG / "dataset_v2c3", vl.JG / "dataset_v2c", "relatorio_w07_compara_dataset_v2c.json"),
                       (vl.JG / "dataset_s2c3", vl.JG / "dataset_s2", "relatorio_w07_compara_dataset_s2.json")):
        r = {"inicio": vl.agora_local(), **dataset(a, b)}
        r["so_dias_da_c3"] = bool(set(r["dias_convencionais_com_precipitacao_diferente"]) <= set(c3))
        r["fim"] = vl.agora_local()
        vl.grava_json(a / nome, r)
        print(a.name, "contra", b.name, "| iguais fora a precipitação:", r["todos_iguais_fora_precipitacao"],
              "| dias com precipitação diferente:", r["dias_convencionais_com_precipitacao_diferente"],
              "| só dias da C3:", r["so_dias_da_c3"])
    print("ok", vl.agora_local())


if __name__ == "__main__":
    main()
