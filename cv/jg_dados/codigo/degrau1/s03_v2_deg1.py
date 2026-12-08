"""Degrau 1, passo s03: V2 do degrau (V2_deg1), critério 6 do `../../chuva/degrau1/CRITERIOS_DEGRAU1.md`.

1. Conferência de identidade (6.3): o mesmo caminho, sem acréscimo do SIBH, contra o h5 e as marcações da etapa 3.
2. V2_deg1: a rede da ANA depois da C1 mais os acréscimos do s02 (colunas novas e dias de continuação).

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B s03_v2_deg1.py
Saídas em ../../chuva/degrau1/: chuva_v2_deg1_62776800.h5, marcacoes_qc_deg1_62776800.csv, rede_convencional_por_ano.csv
e relatorio_s03_v2_deg1.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import deg1_lib as dl  # noqa: E402
import deg1_pipeline as dp  # noqa: E402


def compara_h5(r: dict, caminho: Path) -> dict:
    with h5py.File(caminho, "r") as f:
        v2, v1 = f["precipitation"][:], f["precipitation_v1"][:]
    out = {}
    for nome, a, b in (("precipitation", r["v2g"], v2), ("precipitation_v1", r["v1g"], v1)):
        na, nb = np.isnan(a), np.isnan(b)
        out[nome] = {"mesmas_posicoes_nan": bool((na == nb).all()),
                     "dif_max_mm_h": float(np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if (~na & ~nb).any() else 0.0}
    return out


def compara_marcas(tab: pd.DataFrame, csv: Path) -> dict:
    e3 = pd.read_csv(csv, dtype={"codigo": str})
    e3["codigo"] = e3.codigo.str.zfill(8)
    a = tab[["codigo", "periodo", "regra"]].astype(str).sort_values(["codigo", "periodo", "regra"]).reset_index(drop=True)
    b = e3[["codigo", "periodo", "regra"]].astype(str).sort_values(["codigo", "periodo", "regra"]).reset_index(drop=True)
    return {"linhas_degrau": int(len(a)), "linhas_etapa3": int(len(b)), "iguais": bool(a.equals(b)),
            "por_regra_degrau": tab.regra.value_counts().to_dict(), "por_regra_etapa3": e3.regra.value_counts().to_dict()}


def rede_por_ano(conv: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    lin = []
    for a in range(2016, 2026):
        sel = conv.loc[f"{a}-01-01":f"{a}-12-31"]
        nd = (pd.Timestamp(f"{a + 1}-01-01") - pd.Timestamp(f"{a}-01-01")).days
        for c in conv.columns:
            n = int(sel[c].notna().sum())
            if n:
                lin.append({"ano": a, "codigo": c, "dias": n, "cobertura": round(n / nd, 4),
                            "dentro": bool(meta.at[c, "dentro"]), "operadora": str(meta.at[c, "Operadora_Sigla"])})
    return pd.DataFrame(lin)


def main() -> None:
    dl.inicia_log("s03")
    rel = {"inicio": dl.agora_local()}
    d = dp.dados_etapa3()
    conv, meta = d["conv"], d["meta"]
    rel["rede_ana_depois_c1"] = list(conv.columns)

    # 1. conferência de identidade (6.3)
    r0 = dp.constroi(d, conv, meta)
    ident = compara_h5(r0, dl.CHUVA / "chuva_v2_62776800.h5")
    marc = compara_marcas(r0["tab"], dl.CHUVA / "marcacoes_qc_62776800.csv")
    import json
    rel4 = json.loads((dl.CHUVA / "relatorio_v04_v1_v2.json").read_text(encoding="utf-8"))
    ident_ok = (all(v["mesmas_posicoes_nan"] and v["dif_max_mm_h"] <= 1e-6 for v in ident.values()) and marc["iguais"]
                and r0["res"]["postos_fora_r4"] == rel4["qc"]["postos_fora_r4"])
    rel["conferencia_identidade"] = {"h5": ident, "marcacoes": marc, "postos_fora_r4": r0["res"]["postos_fora_r4"],
                                     "frac_volume_degrau": r0["info_v2"]["frac_volume"],
                                     "frac_volume_etapa3": rel4["v2"]["frac_volume"], "passa": bool(ident_ok)}
    print("conferência de identidade:", rel["conferencia_identidade"])
    if not ident_ok:
        dl.grava_json(dl.D1 / "relatorio_s03_v2_deg1.json", rel)
        raise SystemExit("PARADA (critério 6.3): o caminho do degrau sem acréscimo não reproduz a etapa 3")

    # 2. rede estendida
    ac = pd.read_parquet(dl.D1 / "acrescimos_sibh_62776800.parquet")
    ac["data"] = pd.to_datetime(ac.data)
    mt = pd.read_csv(dl.D1 / "acrescimos_meta_62776800.csv")
    conv_ext = conv.reindex(conv.index.union(pd.DatetimeIndex(ac.data.unique())).sort_values())
    sobrepos = 0
    for r in ac.itertuples():
        if r.coluna not in conv_ext.columns:
            conv_ext[r.coluna] = np.nan
        if pd.notna(conv_ext.at[r.data, r.coluna]):
            sobrepos += 1
            continue
        conv_ext.at[r.data, r.coluna] = r.chuva_mm
    rel["acrescimos_aplicados"] = int(len(ac) - sobrepos)
    rel["acrescimos_sobre_valor_da_ana"] = int(sobrepos)
    assert sobrepos == 0, "acréscimo caiu sobre dia com valor da ANA"
    meta_ext = meta.copy()
    for r in mt.itertuples():
        meta_ext.loc[r.codigo, ["nome", "Estacao_Nome", "lat", "lon", "dist_km", "dentro", "Operadora_Sigla",
                                "Tipo_Estacao_Pluviometro"]] = [r.nome, r.Estacao_Nome, float(r.lat), float(r.lon),
                                                                 float(r.dist_km), bool(r.dentro), r.Operadora_Sigla, 1]
    print(f"rede estendida: {conv_ext.shape[1]} colunas ({conv.shape[1]} da ANA), {conv_ext.shape[0]} dias; "
          f"acréscimos aplicados: {rel['acrescimos_aplicados']}")
    conv_ext.to_parquet(dl.D1 / "rede_convencional_deg1_62776800.parquet")
    meta_ext.reset_index().to_parquet(dl.D1 / "meta_convencional_deg1_62776800.parquet", index=False)

    r1 = dp.constroi(d, conv_ext, meta_ext)
    r1["tab"].to_csv(dl.D1 / "marcacoes_qc_deg1_62776800.csv", index=False, encoding="utf-8")
    rel["qc_deg1"] = {"convencao_data": r1["res"]["convencao_data"], "marcacoes": r1["res"]["marcacoes"],
                      "postos_fora_r4": r1["res"]["postos_fora_r4"], "marcacoes_etapa3": rel4["qc"]["marcacoes"]}
    rel["v1_deg1"] = r1["info_v1"]
    rel["v2_deg1"] = r1["info_v2"]
    rel["v2_deg1_grade"] = r1["info_grade"]
    rel["convencionais_por_dia_deg1"] = r1["convencionais_por_dia"]
    rel["convencionais_por_dia_etapa3"] = r0["convencionais_por_dia"]
    print("QC do degrau:", rel["qc_deg1"])
    print("V2_deg1:", r1["info_v2"])
    rp = rede_por_ano(conv_ext, meta_ext)
    rp.to_csv(dl.D1 / "rede_convencional_por_ano.csv", index=False)
    rel["rede_por_ano_deg1"] = rp.groupby("ano").agg(postos=("codigo", "size"), dentro=("dentro", "sum")).to_dict(orient="index")
    rel["rede_por_ano_etapa3"] = rede_por_ano(conv, meta).groupby("ano").agg(
        postos=("codigo", "size"), dentro=("dentro", "sum")).to_dict(orient="index")
    # diferença V2_deg1 contra a V2 da etapa 3 na média da bacia, por ano
    with h5py.File(dl.ESTATICOS / "estaticos_62776800.h5", "r") as f:
        area = f["ottobacia/area_km2"][:].astype(np.float64)
    w = area / area.sum()
    loc = d["grade"].tz_convert(None) - dp.TZ
    b0 = pd.Series(np.nansum(r0["v2g"] * w[None, :], axis=1), index=loc)
    b1 = pd.Series(np.nansum(r1["v2g"] * w[None, :], axis=1), index=loc)
    rel["v2_bacia_anual"] = {int(a): {"etapa3": round(float(b0[b0.index.year == a].sum()), 1),
                                      "deg1": round(float(b1[b1.index.year == a].sum()), 1)} for a in range(2016, 2026)}
    print("V2 na bacia por ano (etapa 3, degrau):", rel["v2_bacia_anual"])
    destino = dl.D1 / "chuva_v2_deg1_62776800.h5"
    dp.grava_h5(destino, d, r1, conv_ext, "telemqc-jg-deg1-2026-11-22", "ANA depois da C1 mais SP Aguas do SIBH",
                dl.D1 / "CRITERIOS_DEGRAU1.md")
    rel["saida"] = {"arquivo": str(destino), "sha256": dl.sha256(destino)}
    rel["fim"] = dl.agora_local()
    dl.grava_json(dl.D1 / "relatorio_s03_v2_deg1.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
