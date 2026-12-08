"""V2c_P, w01a: conferência das funções dos testes, antes de usar (critério 4.7 de ../../chuva_v2c/CRITERIOS_V2C_P.md).

As cópias por função do dd01 (diag_lib: ottobacia_do_posto, referencias, testa, pesos, peso_por_classe e resumo), com as
entradas do diagnóstico do Preto das 02:18 (a V1 da tese juntando os splits pela hora, as 245 peças do P1, a rede do P1
de 2020-12-01 a 2026-01-07 e os anos de 2021 a 2025, como no dd01_diag_dia.preto), têm de reproduzir o
teste_posto_ano_preto.csv (mesma classe e mesmo k_melhor; correlações a 1e-4; contagens iguais) e o
resumo_ano_preto.csv (a 1e-4). Só leitura das entradas.

    ..\\..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w01a_confere_testes.py
Saída: ../../chuva_v2c/relatorio_w01a_confere_testes.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import chuva_preto as cp  # noqa: E402
import diag_lib as dd  # noqa: E402
from chuva_comum import CHUVA_V2C, NV, TESE_QC, agora_local, grava_json, inicia_log, sha256  # noqa: E402

DIAG = NV / "jg_dados" / "chuva" / "degrau1" / "diag_dia"
TOL = 1e-4


def main() -> None:
    inicia_log("w01a")
    rel = {"inicio": agora_local(),
           "referencia": {"teste_posto_ano_preto.csv": sha256(DIAG / "teste_posto_ano_preto.csv"),
                          "resumo_ano_preto.csv": sha256(DIAG / "resumo_ano_preto.csv")}}
    c245, ordem, ot = cp.centroides_245()
    ot = ot.set_index("cob")
    partes = []
    with h5py.File(TESE_QC / "saida" / "dataset_58585000_telemqc_v1.h5", "r") as f:
        area = f["ottobacia/area_km2"][:].astype(np.float64)
        for s in ("train", "val", "test"):
            idx = pd.to_datetime(f[f"{s}/timestamps"][:].astype("int64"), unit="s", utc=True)
            partes.append(pd.DataFrame(f[f"{s}/precipitation"][:].astype(np.float64), index=idx, columns=ordem))
    v1 = pd.concat(partes).sort_index()
    v1 = v1[~v1.index.duplicated(keep="first")]
    v1 = v1.reindex(pd.date_range(v1.index.min(), v1.index.max(), freq="h"))
    meta = cp.meta_p1()
    ps = pd.read_parquet(TESE_QC / "dados_origem" / "postos_md" / "postos_series.parquet")
    ps["codigo"] = ps.codigo.astype(str).str.zfill(8)
    ps["data"] = pd.to_datetime(ps.data)
    ps = ps[(ps.data >= "2020-12-01") & (ps.data < "2026-01-08")]
    conv = ps.pivot_table(index="data", columns="codigo", values="chuva_mm", aggfunc="sum")
    conv = conv[[x for x in conv.columns if x in meta.index]]
    otto = dd.ottobacia_do_posto(meta, list(conv.columns), ot, ordem, cp.EPSG)
    ref = dd.referencias(v1, sorted(set(otto.ottobacia)))
    anos = range(2021, 2026)
    tab = dd.testa(conv, ref, otto, anos)

    r0 = pd.read_csv(DIAG / "teste_posto_ano_preto.csv", dtype={"codigo": str, "ottobacia": str})
    r0["codigo"] = r0.codigo.str.zfill(8)
    tab["ottobacia"] = tab.ottobacia.astype(str)
    m = r0.merge(tab, on=["codigo", "ano"], how="outer", suffixes=("_ref", "_nova"), indicator=True)
    out = {"linhas_ref": int(len(r0)), "linhas_nova": int(len(tab)), "so_numa": int((m._merge != "both").sum()),
           "classe_igual": bool((m.classe_ref == m.classe_nova).all()),
           "k_melhor_igual": bool(((m.k_melhor_ref == m.k_melhor_nova) | (m.k_melhor_ref.isna() & m.k_melhor_nova.isna())).all()),
           "ottobacia_igual": bool((m.ottobacia_ref == m.ottobacia_nova).all()),
           "dias_conv_igual": bool((m.dias_conv_ref == m.dias_conv_nova).all())}
    dif_r, dif_n = 0.0, 0
    for k in ("-1", "+0", "+1"):
        a, b = m[f"r_k{k}_ref"], m[f"r_k{k}_nova"]
        both = a.notna() & b.notna()
        out[f"r_k{k}_nan_igual"] = bool((a.isna() == b.isna()).all())
        dif_r = max(dif_r, float((a[both] - b[both]).abs().max()) if both.any() else 0.0)
        dif_n = max(dif_n, int((m[f"n_k{k}_ref"] - m[f"n_k{k}_nova"]).abs().max()))
    out["dif_max_r"], out["dif_max_n"] = dif_r, dif_n
    out["passa"] = bool(out["so_numa"] == 0 and out["classe_igual"] and out["k_melhor_igual"] and out["ottobacia_igual"]
                        and out["dias_conv_igual"] and dif_r <= TOL and dif_n == 0
                        and all(out[f"r_k{k}_nan_igual"] for k in ("-1", "+0", "+1")))
    rel["teste_posto_ano"] = out

    w, wv = dd.pesos(conv, meta, c245, area, cp.EPSG)
    pc = dd.peso_por_classe(w, wv, tab, anos)
    res = dd.resumo(tab, ["ano"]).join(pc.set_index("ano"))
    r1 = pd.read_csv(DIAG / "resumo_ano_preto.csv").set_index("ano")
    res = res.reindex(columns=r1.columns)
    dif = (res.astype(float) - r1.astype(float)).abs()
    rel["resumo_ano"] = {"colunas": list(r1.columns), "dif_max": float(np.nanmax(dif.to_numpy())),
                         "nan_igual": bool((res.isna() == r1.isna()).all().all()),
                         "passa": bool(float(np.nanmax(dif.to_numpy())) <= TOL and (res.isna() == r1.isna()).all().all())}
    rel["passa"] = bool(out["passa"] and rel["resumo_ano"]["passa"])
    rel["fim"] = agora_local()
    grava_json(CHUVA_V2C / "relatorio_w01a_confere_testes.json", rel)
    print("teste_posto_ano:", out)
    print("resumo_ano:", rel["resumo_ano"])
    print("PASSA:", rel["passa"])


if __name__ == "__main__":
    main()
