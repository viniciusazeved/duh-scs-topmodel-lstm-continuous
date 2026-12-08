"""Etapa 3 do Preto, passo v07: conferências do chuva_v2_58585000.h5 (formato e consistência), sem mudar nada.

1. Formato contra o chuva_v2_62776800.h5 da JG: mesmas chaves, tipos HDF5 e atributos de dataset; formas; atributos
   de arquivo (os nomes).
2. Grade e unidades: timestamps iguais aos do forcantes_58585000.h5; cobacia igual à ordem do estaticos_58585000.h5.
3. NaN: só nas 14 horas do dia convencional 2026-01-01 (2025-12-31 10:00 a 23:00 UTC), todas as unidades.
4. Conservação do volume: em cada dia convencional inteiro dentro da grade, a soma da V2 por unidade é igual ao volume
   convencional da unidade (convencional_ottobacia_mm_dia), em todos os padrões.
5. Sinais: V1 e V2 sem valor negativo; padrão 0 só onde não há volume convencional.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B v07_conferencias.py
Saída: ../chuva/relatorio_v07_conferencias.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import chuva_lib as cl  # noqa: E402
from chuva_comum import CHUVA, ESTATICOS, FORCANTES, JG_DADOS, agora_local, grava_json, inicia_log  # noqa: E402

H5 = CHUVA / "chuva_v2_58585000.h5"
H5_JG = JG_DADOS / "chuva" / "chuva_v2_62776800.h5"


def estrutura(p: Path) -> dict:
    out = {"datasets": {}, "attrs_arquivo": []}
    with h5py.File(p, "r") as f:
        out["attrs_arquivo"] = sorted(f.attrs.keys())
        for k in f.keys():
            d = f[k]
            out["datasets"][k] = {"dtype": str(d.dtype), "ndim": d.ndim, "attrs": sorted(d.attrs.keys()),
                                  "compressao": d.compression}
    return out


def main() -> None:
    inicia_log("v07")
    rel = {"inicio": agora_local()}
    a, b = estrutura(H5), estrutura(H5_JG)
    rel["formato"] = {"preto": a, "jg": b,
                      "mesmas_chaves": sorted(a["datasets"]) == sorted(b["datasets"]),
                      "mesmos_tipos_e_atributos": all(a["datasets"][k] == b["datasets"][k] for k in b["datasets"]
                                                      if k in a["datasets"]),
                      "attrs_arquivo_so_no_preto": sorted(set(a["attrs_arquivo"]) - set(b["attrs_arquivo"])),
                      "attrs_arquivo_so_na_jg": sorted(set(b["attrs_arquivo"]) - set(a["attrs_arquivo"]))}
    print("formato:", {k: v for k, v in rel["formato"].items() if k not in ("preto", "jg")})
    diferentes = {k: (a["datasets"].get(k), b["datasets"][k]) for k in b["datasets"] if a["datasets"].get(k) != b["datasets"][k]}
    if diferentes:
        print("datasets com tipo ou atributo diferente:", diferentes)
    rel["formato"]["datasets_diferentes"] = {k: str(v) for k, v in diferentes.items()}

    with h5py.File(H5, "r") as f:
        t = f["timestamps"][:]
        cob = [x.decode() for x in f["cobacia"][:]]
        v2 = f["precipitation"][:].astype(np.float64)
        v1 = f["precipitation_v1"][:].astype(np.float64)
        dias = pd.to_datetime(f["dias_convencionais"][:].astype("int64"), unit="s")
        pad = f["padrao_v2"][:]
        cvo = f["convencional_ottobacia_mm_dia"][:].astype(np.float64)
        formas = {k: list(f[k].shape) for k in f.keys()}
    with h5py.File(FORCANTES / "forcantes_58585000.h5", "r") as f:
        tf = f["timestamps"][:]
    with h5py.File(ESTATICOS / "estaticos_58585000.h5", "r") as f:
        cob_e = [x.decode() for x in f["ottobacia/cobacia"][:]]
    rel["formas"] = formas
    rel["grade_igual_forcantes"] = bool(np.array_equal(t, tf))
    rel["cobacia_igual_estaticos"] = cob == cob_e
    grade = pd.to_datetime(t.astype("int64"), unit="s", utc=True)
    nan_h = np.isnan(v2).any(axis=1)
    esperado = (grade >= pd.Timestamp("2025-12-31 10:00", tz="UTC"))
    rel["nan_v2"] = {"horas_com_nan": int(nan_h.sum()), "todas_as_unidades_nessas_horas": bool(np.isnan(v2[nan_h]).all()),
                     "so_nas_14_horas_finais": bool((nan_h == esperado).all())}
    rel["nan_v1"] = int(np.isnan(v1).sum())
    rel["negativos"] = {"v1": int((v1 < 0).sum()), "v2": int((v2 < 0).sum())}
    # conservação do volume por dia convencional inteiro dentro da grade
    dia = cl.dia_convencional(grade.tz_convert(None) - cl.TZ, 0)
    df = pd.DataFrame(v2, index=dia)
    soma = df.groupby(level=0).sum(min_count=1)
    n = pd.Series(1, index=dia).groupby(level=0).sum()
    inteiros = n.index[n == 24]
    s = soma.loc[inteiros].to_numpy()
    c = pd.DataFrame(cvo, index=dias).loc[inteiros].to_numpy()
    ok = ~np.isnan(c)
    dif = np.abs(s[ok] - c[ok])
    p = pd.DataFrame(pad, index=dias).loc[inteiros].to_numpy()
    rel["conservacao_volume"] = {"dias_inteiros": int(len(inteiros)), "dias_unidade": int(ok.sum()),
                                 "max_abs_dif_mm": float(dif.max()), "p99_abs_dif_mm": float(np.quantile(dif, 0.99)),
                                 "max_por_padrao": {int(k): float(np.abs(s[ok & (p == k)] - c[ok & (p == k)]).max())
                                                    for k in np.unique(p[ok])},
                                 "dias_parciais": [str(d.date()) for d in n.index[n < 24]]}
    rel["padrao_0_sem_volume"] = bool((np.isnan(cvo) == (pad == 0)).all())
    rel["contagem_padrao"] = {int(k): int(v) for k, v in zip(*np.unique(pad, return_counts=True))}
    print({k: v for k, v in rel.items() if k not in ("formato", "inicio")})
    rel["fim"] = agora_local()
    grava_json(CHUVA / "relatorio_v07_conferencias.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
