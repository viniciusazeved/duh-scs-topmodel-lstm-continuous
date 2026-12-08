"""Etapa 3, passo v06: aceitação A1 a A4 da V2 da JG e relatos (critérios 5 e 6 do `../chuva/CRITERIOS_V2_JG.md`).

Mesma conta do `origem/29_aceitacao.py` da tese, com as grades da JG e o período da JG:
- séries horárias (V2, V1, IMERG) na média da bacia ponderada pela área das ottobacias, hora local = UTC - 3 h, soma
  mensal com min_count=1; MSWEP horário (v05b) idem; CHIRPS diário e ERA5-Land diário (dia UTC) somados por mês;
- mediana das grades disponíveis no mês (3 de 2016 a 2020, 4 desde 2021); total anual de cada grade só com os 12
  meses presentes (11 em 2025, até novembro);
- A1 (meses de 2016-01 a 2023-12 com mediana >= 20 mm: razão entre 0,5 e 2,0), A2 (anos de 2016 a 2023 dentro de
  ±20% da mediana dos totais anuais das grades), A3 (junho a setembro de cada ano de 2016 a 2023 até 1,3 vez o maior
  das grades no mesmo período), A4 (P menos Q de 672 a 1.165 mm nos anos de 2017 a 2023 com vazão >= 95%);
- 2024 e 2025 (até novembro) pelos mesmos testes, só relatados; V1 relatada.

    ..\\ambiente\\.venv\\Scripts\\python.exe -I v06_aceitacao.py
Saídas em ../chuva/: ACEITACAO_V2_JG.md, aceitacao_mensal_62776800.csv, aceitacao_anual_62776800.csv,
vazao_anual_62776800.csv e relatorio_v06_aceitacao.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import chuva_lib as cl  # noqa: E402
from chuva_comum import CHUVA, ESTATICOS, FORCANTES, PORTAO, agora_local, grava_json, inicia_log  # noqa: E402

GRADES = ("CHIRPS", "IMERG", "ERA5-Land", "MSWEP")
A4_INT = (672.0, 1165.0)
A4_PLANO = (750.0, 1300.0)
DECISIVO = (2016, 2023)
ANOS_Q = range(2017, 2024)
TZ = cl.TZ


def bacia_horaria(arr: np.ndarray, idx_utc: pd.DatetimeIndex, w: np.ndarray) -> pd.Series:
    s = pd.Series(np.nansum(arr.astype(np.float64) * w[None, :], axis=1), index=idx_utc.tz_convert(None) - TZ)
    s[np.isnan(arr).all(axis=1)] = np.nan
    return s


def vazao_horaria(area_km2: float) -> tuple[pd.Series, dict]:
    """Vazão do 62776800 (critério 5.4): média horária das leituras de 15 min do portão, com o QC do portão."""
    h = pd.read_parquet(PORTAO / "dados" / "derivados" / "horario.parquet")
    h = h[h.codigo.astype(str) == "62776800"].copy()
    h["hora"] = pd.to_datetime(h.hora, utc=True)
    h = h.set_index("hora").sort_index()
    q = h.vazao_m3s.where(h.vazao_m3s > 0)
    info = {"horas_brutas": int(q.notna().sum())}
    cota_fora = (h.cota_cm < 80) | (h.cota_cm > 400)
    info["horas_cota_fora_80_400"] = int((cota_fora & q.notna()).sum())
    q = q.mask(cota_fora)
    loc = q.index.tz_convert(None) - TZ
    defeito = (loc >= pd.Timestamp("2017-03-12 23:00")) & (loc <= pd.Timestamp("2017-04-05 11:00"))
    info["horas_defeito_2017"] = int((defeito & q.notna().to_numpy()).sum())
    q[defeito] = np.nan
    tc = pd.read_csv(PORTAO / "saida" / "trechos_constantes.csv", dtype={"codigo": str})
    tc = tc[(tc.codigo == "62776800") & (tc.variavel == "vazao_m3s")]
    n_tc = 0
    for r in tc.itertuples():
        sel = (q.index >= pd.Timestamp(r.inicio_utc)) & (q.index <= pd.Timestamp(r.fim_utc))
        n_tc += int((sel & q.notna().to_numpy()).sum())
        q[sel] = np.nan
    info["horas_trechos_constantes"] = n_tc
    q.index = loc
    q_mm = q * 3.6 / area_km2
    return q_mm, info


def main() -> None:
    inicia_log("v06")
    rel = {"inicio": agora_local()}
    with h5py.File(ESTATICOS / "estaticos_62776800.h5", "r") as f:
        area = f["ottobacia/area_km2"][:].astype(np.float64)
    w = area / area.sum()
    area_total = float(area.sum())
    with h5py.File(CHUVA / "chuva_v2_62776800.h5", "r") as f:
        grade = pd.to_datetime(f["timestamps"][:].astype("int64"), unit="s", utc=True)
        v2 = f["precipitation"][:]
        v1 = f["precipitation_v1"][:]
        dias = pd.to_datetime(f["dias_convencionais"][:].astype("int64"), unit="s")
        conv_o = f["convencional_ottobacia_mm_dia"][:]
    with h5py.File(FORCANTES / "forcantes_62776800.h5", "r") as f:
        im = f["imerg"][:]
    horas = {"V2": bacia_horaria(v2, grade, w), "V1": bacia_horaria(v1, grade, w), "IMERG": bacia_horaria(im, grade, w)}
    ms = pd.read_parquet(CHUVA / "grades" / "mswep_horario_bacia_62776800.parquet")
    ms["hora"] = pd.to_datetime(ms.hora, utc=True)
    horas["MSWEP"] = pd.Series(ms.p_mm_h.to_numpy(), index=pd.DatetimeIndex(ms.hora).tz_convert(None) - TZ)
    mens = pd.DataFrame({k: v.resample("MS").sum(min_count=1) for k, v in horas.items()})
    ch = pd.read_csv(CHUVA / "grades" / "chirps_diario_62776800.csv", index_col=0, parse_dates=True).iloc[:, 0]
    e5 = pd.read_csv(CHUVA / "grades" / "era5land_diario_utc_62776800.csv", index_col=0, parse_dates=True).iloc[:, 0]
    mens["CHIRPS"] = ch.resample("MS").sum(min_count=1).reindex(mens.index)
    mens["ERA5-Land"] = e5.resample("MS").sum(min_count=1).reindex(mens.index)
    cb = pd.Series(np.nansum(conv_o.astype(np.float64) * w[None, :], axis=1), index=dias - pd.Timedelta(days=1))
    cb[np.isnan(conv_o).all(axis=1)] = np.nan
    mens["IDW convencional"] = cb.resample("MS").sum(min_count=1).reindex(mens.index)
    mens = mens.loc["2016-01-01":"2025-12-01"]
    mens.loc[mens.index < "2021-01-01", "MSWEP"] = np.nan
    mens["n_grades"] = mens[list(GRADES)].notna().sum(axis=1)
    mens["mediana_grades"] = mens[list(GRADES)].median(axis=1)
    mens.to_csv(CHUVA / "aceitacao_mensal_62776800.csv", float_format="%.2f")

    ate_nov = mens.loc[:"2025-11-01"]
    cont = ate_nov.groupby(ate_nov.index.year).count()
    anual = ate_nov.groupby(ate_nov.index.year).sum(min_count=1)
    esperado = pd.Series({a: (11 if a == 2025 else 12) for a in anual.index})
    for k in list(GRADES) + ["V2", "V1", "IDW convencional"]:
        anual.loc[cont[k] < esperado, k] = np.nan
    anual["mediana_grades"] = anual[list(GRADES)].median(axis=1)
    anual["n_grades"] = anual[list(GRADES)].notna().sum(axis=1)
    js = {a: mens.loc[f"{a}-06-01":f"{a}-09-01"] for a in range(2016, 2026)}
    js_tab = pd.DataFrame({a: g[list(GRADES) + ["V2", "V1"]].sum(min_count=4) for a, g in js.items()}).T
    js_tab.loc[:2020, "MSWEP"] = np.nan

    q_mm, info_q = vazao_horaria(area_total)
    linhas_q = []
    for a in range(2016, 2026):
        idx = pd.date_range(f"{a}-01-01", f"{a}-12-31 23:00", freq="h")
        qa = q_mm.reindex(idx)
        linhas_q.append({"ano": a, "horas": len(idx), "horas_validas": int(qa.notna().sum()),
                         "cobertura": round(float(qa.notna().mean()), 4),
                         "q_mm": round(float(qa.mean() * len(idx)), 1) if qa.notna().any() else None})
    qa_tab = pd.DataFrame(linhas_q).set_index("ano")
    qa_tab.to_csv(CHUVA / "vazao_anual_62776800.csv")
    p_ano = pd.DataFrame({k: horas[k].groupby(horas[k].index.year).sum(min_count=1) for k in ("V2", "V1")})

    veredito, linhas, testes = {}, [], {}
    for k in ("V2", "V1"):
        out = {}
        for rotulo, (a0, a1), m1 in (("decisivo", DECISIVO, f"{DECISIVO[1]}-12-01"), ("2024_2025", (2024, 2025), "2025-11-01")):
            sel = mens.loc[f"{a0}-01-01":m1]
            sel = sel[sel.mediana_grades >= 20]
            r = sel[k] / sel.mediana_grades
            a1f = r[(r < 0.5) | (r > 2.0) | r.isna()]
            an = anual.loc[a0:a1]
            ra = an[k] / an.mediana_grades
            a2f = ra[(ra < 0.8) | (ra > 1.2) | ra.isna()]
            a3 = {}
            for a in range(a0, a1 + 1):
                lim = 1.3 * float(js_tab.loc[a, list(GRADES)].max())
                a3[a] = {"total": round(float(js_tab.loc[a, k]), 1), "limite": round(lim, 1),
                         "maior_grade": round(float(js_tab.loc[a, list(GRADES)].max()), 1),
                         "passa": bool(js_tab.loc[a, k] <= lim)}
            a4 = {}
            if rotulo == "decisivo":
                for a in ANOS_Q:
                    cob = float(qa_tab.loc[a, "cobertura"])
                    pmq = float(p_ano.loc[a, k] - qa_tab.loc[a, "q_mm"]) if cob >= 0.95 else None
                    a4[a] = {"P": round(float(p_ano.loc[a, k]), 1), "Q": qa_tab.loc[a, "q_mm"], "cobertura_q": cob,
                             "P_menos_Q": None if pmq is None else round(pmq, 1),
                             "passa": None if pmq is None else bool(A4_INT[0] <= pmq <= A4_INT[1]),
                             "dentro_750_1300_do_plano": None if pmq is None else bool(A4_PLANO[0] <= pmq <= A4_PLANO[1])}
            ok = a1f.empty and a2f.empty and all(v["passa"] for v in a3.values()) and \
                all(v["passa"] in (True, None) for v in a4.values())
            out[rotulo] = {"A1_meses_avaliados": int(len(r)),
                           "A1_fora": {f"{i:%Y-%m}": (None if pd.isna(v) else round(float(v), 3)) for i, v in a1f.items()},
                           "A1_razao_min_max": [round(float(r.min()), 3), round(float(r.max()), 3)] if len(r) else None,
                           "A2_razao_anual": {int(i): (None if pd.isna(v) else round(float(v), 3)) for i, v in ra.items()},
                           "A2_fora": {int(i): (None if pd.isna(v) else round(float(v), 3)) for i, v in a2f.items()},
                           "A3": a3, "A4": a4, "passa": bool(ok)}
        testes[k] = out
        veredito[k] = out["decisivo"]["passa"]
    rel["testes"] = testes
    rel["veredito_decisivo"] = {k: ("ACEITA" if v else "RECUSADA") for k, v in veredito.items()}
    rel["vazao"] = {"info_qc": info_q, "anual": qa_tab.to_dict(orient="index"), "area_km2": round(area_total, 2)}
    print("VEREDITO (2016 a 2023):", rel["veredito_decisivo"])
    print(json.dumps(testes["V2"]["decisivo"], indent=1, ensure_ascii=False)[:4000])

    # coeficiente de escoamento nos mesmos dias (critério 6.5): dias locais com 24 h de vazão e de V2
    pv = horas["V2"]
    qd = q_mm.groupby(q_mm.index.normalize()).agg(["sum", "count"])
    pd_ = pv.groupby(pv.index.normalize()).agg(["sum", "count"])
    jd = qd.add_suffix("_q").join(pd_.add_suffix("_p"), how="inner")
    jd = jd[(jd.count_q == 24) & (jd.count_p == 24) & (jd.index >= "2017-01-01") & (jd.index <= "2023-12-31")]
    ce = jd.groupby(jd.index.year).agg(q=("sum_q", "sum"), p=("sum_p", "sum"), dias=("sum_q", "size"))
    ce["coef"] = ce.q / ce.p
    rel["coef_escoamento"] = {"periodo": round(float(jd.sum_q.sum() / jd.sum_p.sum()), 4), "dias": int(len(jd)),
                              "por_ano": {int(a): {"coef": round(float(r.coef), 4), "dias": int(r.dias)}
                                          for a, r in ce.iterrows()}}
    print("coeficiente de escoamento 2017 a 2023:", rel["coef_escoamento"]["periodo"], "dias", len(jd))

    # 25 maiores horas da V2 na bacia com o posto dominante na V1 (critério 6.4)
    from v04_v1_v2_jg import carrega_jg
    d = carrega_jg()
    d["conv"], _ = cl.c1_convencionais(d["piv"], d["conv"])     # mudança C1, como no v04
    mask, _, _ = cl.qc(d["piv"], d["meta"], d["conv"], 31982)
    m = d["piv"].mask(mask)
    m = m.mask(m > 305.0)
    px, py = cl.xy(d["meta"], list(m.columns), 31982)
    dd = np.maximum(np.hypot(d["c"][:, 0:1] - px.to_numpy()[None, :], d["c"][:, 1:2] - py.to_numpy()[None, :]), 50.0)
    wt = 1.0 / dd**2
    top = horas["V2"].nlargest(25)
    maiores = []
    for t, v in top.items():
        tu = (t + TZ).tz_localize("UTC")
        x = m.loc[tu].to_numpy(np.float64) if tu in m.index else np.full(m.shape[1], np.nan)
        pres = ~np.isnan(x)
        if not pres.any():
            maiores.append({"hora_local": str(t), "V2": round(float(v), 2), "V1": None, "posto": None, "fracao": None})
            continue
        den = wt[:, pres].sum(axis=1)
        contrib = (w[:, None] * wt[:, pres] * x[pres][None, :] / den[:, None]).sum(axis=0)
        j = int(np.argmax(contrib))
        maiores.append({"hora_local": str(t), "V2": round(float(v), 2), "V1": round(float(horas["V1"].get(t, np.nan)), 2),
                        "posto": str(np.array(m.columns)[pres][j]),
                        "fracao": round(float(contrib[j] / max(contrib.sum(), 1e-9)), 3)})
    rel["maiores_horas_v2"] = maiores

    anual["P_menos_Q_V2"] = p_ano["V2"] - qa_tab.q_mm.reindex(anual.index)
    anual.to_csv(CHUVA / "aceitacao_anual_62776800.csv", float_format="%.1f")
    js_tab.to_csv(CHUVA / "aceitacao_jun_set_62776800.csv", float_format="%.1f")
    rel["anual"] = anual.round(1).to_dict(orient="index")
    rel["jun_set"] = js_tab.round(1).to_dict(orient="index")
    rel["fim"] = agora_local()
    grava_json(CHUVA / "relatorio_v06_aceitacao.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
