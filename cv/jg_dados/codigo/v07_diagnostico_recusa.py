"""Etapa 3, passo v07: diagnóstico das falhas da aceitação (só informativo; não muda regra, limiar nem a V2).

A V2 da JG falhou no A1 (abr/2018 e jun/2020), no A2 (2020) e no A3 (jun a set/2020). Para a decisão do Vinicius:
1. a rede convencional usada (depois da C1) por ano: quantos postos, dentro e no anel;
2. o total da IDW convencional na bacia em 2020, em abr/2018 e em jun/2020, tirando um posto de cada vez (qual posto
   pesa no excesso) e só com os postos de dentro da bacia;
3. cada posto de dentro da bacia em 2020: total do posto (dias com dado) contra o IMERG da ottobacia que o contém.

    ..\\ambiente\\.venv\\Scripts\\python.exe -I v07_diagnostico_recusa.py
Saídas: ../chuva/diagnostico_recusa_62776800.json e ../chuva/diagnostico_deixa_um_fora_2020.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geopandas as gpd  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import chuva_lib as cl  # noqa: E402
from chuva_comum import CHUVA, ESTATICOS, FORCANTES, agora_local, grava_json, inicia_log  # noqa: E402
from v04_v1_v2_jg import EPSG, carrega_jg  # noqa: E402

JANELAS = {"2020": ("2019-12-31", "2020-12-30"), "abr_2018": ("2018-03-31", "2018-04-29"),
           "jun_2020": ("2020-05-31", "2020-06-29"), "jun_set_2020": ("2020-05-31", "2020-09-29")}


def total_bacia(conv: pd.DataFrame, c: np.ndarray, meta: pd.DataFrame, w: np.ndarray, ini: str, fim: str) -> float:
    """Soma da IDW convencional na bacia (dias convencionais D de ini+1 a fim+1, que cobrem ini 7 h a fim+1 7 h)."""
    co, _ = cl.convencional_ottobacias(c, conv, meta, EPSG)
    d0, d1 = pd.Timestamp(ini) + pd.Timedelta(days=1), pd.Timestamp(fim) + pd.Timedelta(days=1)
    sel = co.loc[d0:d1]
    return float(np.nansum(sel.to_numpy() * w[None, :]))


def main() -> None:
    inicia_log("v07")
    rel = {"inicio": agora_local()}
    d = carrega_jg()
    conv, _ = cl.c1_convencionais(d["piv"], d["conv"])
    meta, c = d["meta"], d["c"]
    w = d["area"] / d["area"].sum()
    dentro = meta.dentro.astype(bool)
    ano = conv.notna().groupby(conv.index.year).any()
    rel["rede_por_ano"] = {}
    for a, r in ano.iterrows():
        ativos_a = [q for q in r.index if bool(r[q])]
        n_d = sum(bool(dentro.get(q, False)) for q in ativos_a)
        rel["rede_por_ano"][int(a)] = {"postos": len(ativos_a), "dentro": int(n_d), "anel": int(len(ativos_a) - n_d)}
    print("rede convencional (depois da C1) por ano:", rel["rede_por_ano"])

    base = {k: total_bacia(conv, c, meta, w, *v) for k, v in JANELAS.items()}
    so_dentro = {k: total_bacia(conv[[q for q in conv.columns if dentro.get(q, False)]], c, meta, w, *v)
                 for k, v in JANELAS.items()}
    rel["total_bacia_mm"] = {"todos": {k: round(v, 1) for k, v in base.items()},
                             "so_postos_dentro": {k: round(v, 1) for k, v in so_dentro.items()}}
    print("total na bacia:", rel["total_bacia_mm"])
    linhas = []
    ativos = [q for q in conv.columns if conv.loc["2018-01-01":"2020-12-31", q].notna().any()]
    for q in ativos:
        sem = conv.drop(columns=[q])
        r = {"codigo": q, "nome": meta.at[q, "nome"], "dentro": bool(dentro.get(q, False)),
             "dist_km": round(float(meta.at[q, "dist_km"]), 2)}
        for k, v in JANELAS.items():
            r[f"{k}_sem_ele"] = round(total_bacia(sem, c, meta, w, *v), 1)
            r[f"{k}_efeito"] = round(base[k] - r[f"{k}_sem_ele"], 1)
            ini, fim = pd.Timestamp(v[0]) + pd.Timedelta(days=1), pd.Timestamp(v[1]) + pd.Timedelta(days=1)
            s = conv.loc[ini:fim, q]
            r[f"{k}_posto_mm"] = round(float(s.sum()), 1) if s.notna().any() else None
            r[f"{k}_dias"] = int(s.notna().sum())
        linhas.append(r)
    tab = pd.DataFrame(linhas).sort_values("2020_efeito", ascending=False)
    tab.to_csv(CHUVA / "diagnostico_deixa_um_fora_2020.csv", index=False)
    pd.set_option("display.width", 250)
    print(tab[["codigo", "nome", "dentro", "2020_posto_mm", "2020_dias", "2020_efeito", "jun_2020_posto_mm",
               "jun_2020_efeito", "abr_2018_posto_mm", "abr_2018_efeito"]].head(15).to_string(index=False))

    # postos de dentro: total de 2020 contra o IMERG da ottobacia que os contém
    with h5py.File(FORCANTES / "forcantes_62776800.h5", "r") as f:
        grade = pd.to_datetime(f["timestamps"][:].astype("int64"), unit="s", utc=True)
        im = pd.DataFrame(f["imerg"][:], index=grade.tz_convert(None) - cl.TZ, columns=d["ordem"])
    ot = d["ot"]
    pts = gpd.GeoDataFrame(meta.loc[[q for q in conv.columns if dentro.get(q, False)]],
                           geometry=gpd.points_from_xy(meta.loc[[q for q in conv.columns if dentro.get(q, False)]].lon,
                                                       meta.loc[[q for q in conv.columns if dentro.get(q, False)]].lat),
                           crs=4326).to_crs(EPSG)
    jn = gpd.sjoin(pts, gpd.GeoDataFrame({"cob_ot": list(ot.index)}, geometry=ot.geometry.values, crs=ot.crs),
                   how="left")
    comp = []
    for q, r in jn.iterrows():
        s = conv.loc["2020-01-01":"2020-12-31", q]
        if s.notna().sum() < 300 or pd.isna(r["cob_ot"]):
            continue
        cob = r["cob_ot"]
        imerg_ano = float(im.loc["2019-12-31 07:00":"2020-12-31 06:00", cob].sum())
        comp.append({"codigo": q, "nome": r["nome"], "dias_2020": int(s.notna().sum()), "posto_2020_mm": round(float(s.sum()), 1),
                     "imerg_ottobacia_2020_mm": round(imerg_ano, 1),
                     "razao_posto_imerg": round(float(s.sum()) / imerg_ano, 3) if imerg_ano > 0 else None})
    rel["postos_dentro_2020_vs_imerg"] = comp
    print(pd.DataFrame(comp).to_string(index=False))

    # razão Q/P anual com cada série de chuva (2017 a 2023): qual P deixa a resposta da bacia mais estável entre anos
    an = pd.read_csv(CHUVA / "aceitacao_anual_62776800.csv", index_col=0)
    qa = pd.read_csv(CHUVA / "vazao_anual_62776800.csv", index_col=0)
    anos = list(range(2017, 2024))
    qp = pd.DataFrame({k: qa.loc[anos, "q_mm"] / an.loc[anos, k]
                       for k in ("V2", "V1", "IMERG", "CHIRPS", "ERA5-Land", "MSWEP", "mediana_grades")})
    qp["cobertura_q"] = qa.loc[anos, "cobertura"]
    rel["q_sobre_p_anual"] = qp.round(4).to_dict(orient="index")
    rel["q_sobre_p_cv_entre_anos"] = {k: round(float(qp[k].std() / qp[k].mean()), 4) for k in
                                      ("V2", "V1", "IMERG", "CHIRPS", "ERA5-Land", "mediana_grades")}
    print("Q/P anual:\n", qp.round(3).to_string())
    print("CV entre anos de Q/P:", rel["q_sobre_p_cv_entre_anos"])
    rel["fim"] = agora_local()
    grava_json(CHUVA / "diagnostico_recusa_62776800.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
