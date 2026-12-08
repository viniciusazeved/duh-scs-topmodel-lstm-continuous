"""Degrau 1: construção da V1 e da V2 com uma rede convencional dada (critério 6) e aceitação A1 a A4 (critério 7).

`constroi` repete, sem mudar a conta, a sequência do `main` do `v04_v1_v2_jg.py` da etapa 3 (QC, V1, índice completo,
IDW convencional, V2, grade); `aceitacao` repete o `main` do `v06_aceitacao.py` (séries na bacia, grades, vazão, A1 a
A4), com o h5 como parâmetro e sem gravar nada na pasta da etapa 3. As funções da etapa 3 (`chuva_lib`, `carrega_jg`,
`bacia_horaria`, `vazao_horaria`) são importadas sem edição.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import deg1_lib as dl  # noqa: F401  (põe a pasta da etapa 3 no sys.path)
import chuva_lib as cl  # noqa: E402
from v04_v1_v2_jg import EPSG, carrega_jg  # noqa: E402
from v06_aceitacao import A4_INT, A4_PLANO, ANOS_Q, DECISIVO, GRADES, bacia_horaria, vazao_horaria  # noqa: E402

CHUVA = dl.CHUVA
TZ = cl.TZ


def dados_etapa3() -> dict:
    """Entradas da etapa 3 (só leitura), com a C1 aplicada como no v04."""
    d = carrega_jg()
    d["conv_todos"] = d["conv"]
    d["conv"], d["teste_c1"] = cl.c1_convencionais(d["piv"], d["conv"])
    return d


def constroi(d: dict, conv: pd.DataFrame, meta: pd.DataFrame) -> dict:
    """QC, V1 e V2 como no v04 (critério 6.1), com a rede convencional `conv` e os metadados `meta`."""
    piv, c, ordem, grade = d["piv"], d["c"], d["ordem"], d["grade"]
    mask, tab, res = cl.qc(piv, meta, conv, EPSG)
    ext = res.pop("_extras")
    if res["convencao_data"]["desloc_dias"] != 0:
        raise SystemExit("PARADA (critério 3.7 da etapa 3): a convenção de data no QC deu deslocamento diferente de 0")
    px, py = cl.xy(meta, list(piv.columns), EPSG)
    v1, info_v1 = cl.idw(piv, px.to_numpy(), py.to_numpy(), c, ordem, mascara=mask, sem_posto_nan=True)
    idx = cl.indice_completo(piv.index, grade)
    v1c = v1.reindex(idx)
    conv_o, n_conv = cl.convencional_ottobacias(c, conv, meta, EPSG)
    v2, info_v2, padrao = cl.constroi_v2(v1c, conv_o, d["imerg"])
    v1g = v1c.reindex(grade).to_numpy(np.float32)
    v2g = v2.reindex(grade).to_numpy(np.float32)
    nan_v2 = np.isnan(v2g).all(axis=1)
    info_grade = {"horas": int(len(grade)), "horas_nan": int(nan_v2.sum()),
                  "horas_nan_lista": [str(t) for t in grade[nan_v2][:30]], "horas_otto_nan": int(np.isnan(v2g).sum()),
                  "media_mm_h": float(np.nanmean(v2g)), "max_mm_h": float(np.nanmax(v2g))}
    nc = n_conv.reindex(pd.date_range("2016-01-01", "2025-12-31", freq="D"))
    por_dia = {str(a): {"min": int(g.min()), "mediana": float(g.median()), "max": int(g.max())}
               for a, g in nc.groupby(nc.index.year)}
    return {"mask": mask, "tab": tab, "res": res, "ext": ext, "v1g": v1g, "v2g": v2g, "padrao": padrao,
            "conv_o": conv_o, "n_conv": n_conv, "info_v1": {**info_v1,
                                                            "horas_sem_posto_no_indice_completo": int(v1c.isna().all(axis=1).sum()),
                                                            "horas_sem_posto_na_grade": int(v1c.reindex(grade).isna().all(axis=1).sum())},
            "info_v2": info_v2, "info_grade": info_grade, "convencionais_por_dia": por_dia}


def grava_h5(destino: Path, d: dict, r: dict, conv: pd.DataFrame, versao: str, descricao_rede: str,
             criterios: Path) -> None:
    """Mesmos conjuntos do h5 da etapa 3 (v04)."""
    grade, ordem = d["grade"], d["ordem"]
    dias = r["padrao"].index
    destino.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(destino, "w") as f:
        f.create_dataset("timestamps", data=(grade.as_unit("s").asi8).astype(np.int64))
        f["timestamps"].attrs["descricao"] = "segundos UTC desde 1970, rotulo no inicio da hora (grade da etapa 2)"
        f.create_dataset("precipitation", data=r["v2g"], compression="gzip")
        f["precipitation"].attrs["descricao"] = (
            "V2 mm/h: volume diario (7 h a 7 h local) da IDW (p=2, d>=50 m) dos convencionais (" + descricao_rede +
            "), padrao horario da V1 (telemetria com QC R0-R4), do IMERG ou uniforme; R0 de 305 mm/h reaplicado")
        f.create_dataset("precipitation_v1", data=r["v1g"], compression="gzip")
        f["precipitation_v1"].attrs["descricao"] = ("V1, mm/h: telemetria ANA com QC por regra (R0-R4), IDW(p=2) "
                                                    "dinamica por hora, d>=50 m; NaN = hora sem posto")
        f.create_dataset("cobacia", data=np.array(ordem, dtype="S"))
        f.create_dataset("dias_convencionais", data=(pd.DatetimeIndex(dias).as_unit("s").asi8).astype(np.int64))
        f.create_dataset("padrao_v2", data=r["padrao"].to_numpy(np.int8), compression="gzip")
        f["padrao_v2"].attrs["codigos"] = ("0 sem volume convencional; 1 telemetrico (V1); 2 IMERG; 3 uniforme; "
                                           "4 IMERG por hora sem posto; 5 uniforme por hora sem posto")
        f.create_dataset("convencional_ottobacia_mm_dia", data=r["conv_o"].reindex(dias).to_numpy(np.float32),
                         compression="gzip")
        f.create_dataset("convencionais_no_dia", data=r["n_conv"].reindex(dias).fillna(0).to_numpy(np.int16))
        f.attrs.update({"bacia": "62776800", "epsg_metrico": EPSG, "versao": versao,
                        "criterios": str(criterios), "criterios_sha256_texto_original":
                            (criterios.parent / "CRITERIOS_DEGRAU1.sha256").read_text(encoding="utf-8").split()[0],
                        "qc_params": json.dumps(r["res"]["params"]),
                        "postos_fora_r4": ",".join(r["res"]["postos_fora_r4"]),
                        "telemetricos": ",".join(d["piv"].columns), "convencionais": ",".join(conv.columns),
                        "cap_mm_h": 305.0, "created": datetime.now().isoformat(timespec="seconds")})


# ------------------------------------------------------------------ aceitação (mesma conta do v06.main)

def le_h5(caminho: Path) -> dict:
    with h5py.File(caminho, "r") as f:
        return {"grade": pd.to_datetime(f["timestamps"][:].astype("int64"), unit="s", utc=True),
                "v2": f["precipitation"][:], "v1": f["precipitation_v1"][:],
                "dias": pd.to_datetime(f["dias_convencionais"][:].astype("int64"), unit="s"),
                "conv_o": f["convencional_ottobacia_mm_dia"][:]}


def aceitacao(h5: Path) -> dict:
    """A1 a A4 e tabelas, linha a linha como no v06 (sem o relato das 25 maiores horas)."""
    with h5py.File(dl.ESTATICOS / "estaticos_62776800.h5", "r") as f:
        area = f["ottobacia/area_km2"][:].astype(np.float64)
    w = area / area.sum()
    area_total = float(area.sum())
    x = le_h5(h5)
    grade, v2, v1, dias, conv_o = x["grade"], x["v2"], x["v1"], x["dias"], x["conv_o"]
    with h5py.File(dl.FORCANTES / "forcantes_62776800.h5", "r") as f:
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
    p_ano = pd.DataFrame({k: horas[k].groupby(horas[k].index.year).sum(min_count=1) for k in ("V2", "V1")})

    veredito, testes = {}, {}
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
    anual["P_menos_Q_V2"] = p_ano["V2"] - qa_tab.q_mm.reindex(anual.index)
    return {"testes": testes, "veredito_decisivo": {k: ("ACEITA" if v else "RECUSADA") for k, v in veredito.items()},
            "mens": mens, "anual": anual, "js_tab": js_tab, "qa_tab": qa_tab, "p_ano": p_ano, "info_q": info_q,
            "horas": horas, "area_total": area_total}


def normaliza(obj):
    """Ida e volta por JSON (chaves em texto), para comparar com o relatório gravado da etapa 3."""
    return json.loads(json.dumps(obj, ensure_ascii=False, default=str))
