"""Etapa 3, passo v04: QC (R0 a R4), V1 e V2 da JG (critérios 3 e 4 do `../chuva/CRITERIOS_V2_JG.md`).

Usa o `chuva_lib.py`, que reproduziu a V1 e a V2 do Preto com diferença 0,0 (v03, portão 4.7). Entradas: série
horária dos telemétricos (v01), convencionais diários e metadados (v02), ottobacias da etapa 1 (centroides em EPSG
31982, na ordem do `estaticos_62776800.h5`) e IMERG horário da etapa 2. Grade de saída: a da etapa 2.

    ..\\ambiente\\.venv\\Scripts\\python.exe -I v04_v1_v2_jg.py
Saídas em ../chuva/: chuva_v2_62776800.h5, marcacoes_qc_62776800.csv, qc_postos_mes_62776800.csv,
qc_postos_ano_62776800.csv, pares_mesmo_codigo_62776800.csv, convencionais_deixa_um_fora_62776800.csv,
telemetricos_por_ano_62776800.csv e relatorio_v04_v1_v2.json.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geopandas as gpd  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import chuva_lib as cl  # noqa: E402
from chuva_comum import CHUVA, ESTATICOS, FORCANTES, INTER, agora_local, grava_json, inicia_log, sha256  # noqa: E402

EPSG = 31982
POSTOS = CHUVA / "postos"


def carrega_jg() -> dict:
    with h5py.File(ESTATICOS / "estaticos_62776800.h5", "r") as f:
        ordem = [x.decode() if isinstance(x, bytes) else str(x) for x in f["ottobacia/cobacia"][:]]
        area = f["ottobacia/area_km2"][:].astype(np.float64)
    ot = gpd.read_file(ESTATICOS / "ottobacias_62776800.gpkg").to_crs(EPSG)
    colc = next(c for c in ot.columns if c.lower().startswith("cobacia"))
    ot["cob"] = ot[colc].astype(str)
    ot = ot.set_index("cob").loc[ordem]
    cen = ot.geometry.centroid
    c = np.array([[cen[k].x, cen[k].y] for k in ordem])
    with h5py.File(FORCANTES / "forcantes_62776800.h5", "r") as f:
        grade = pd.to_datetime(f["timestamps"][:].astype("int64"), unit="s", utc=True)
        cob_f = [x.decode() if isinstance(x, bytes) else str(x) for x in f["cobacia"][:]]
        imerg = pd.DataFrame(f["imerg"][:].astype(np.float64), index=grade, columns=ordem)
    assert cob_f == ordem, "ordem das ottobacias difere entre forçantes e estáticos"
    ser = pd.read_parquet(POSTOS / "postos_telem_series_62776800.parquet")
    ser["codigo"] = ser.codigo.astype(str).str.zfill(8)
    ser["data_hora"] = pd.to_datetime(ser.data_hora, utc=True)
    cods = sorted(ser.codigo.unique())
    piv = ser.pivot_table(index="data_hora", columns="codigo", values="chuva_mm", aggfunc="sum").reindex(columns=cods)
    meta = pd.read_parquet(POSTOS / "postos_meta_62776800.parquet")
    meta["codigo"] = meta.codigo.astype(str).str.zfill(8)
    meta = meta.set_index("codigo")
    ps = pd.read_parquet(POSTOS / "postos_series_62776800.parquet")
    ps["codigo"] = ps.codigo.astype(str).str.zfill(8)
    ps["data"] = pd.to_datetime(ps.data)
    ps = ps[(ps.data >= "2015-12-01") & (ps.data < "2026-01-08")]
    conv = ps.pivot_table(index="data", columns="codigo", values="chuva_mm", aggfunc="sum")
    return {"c": c, "ordem": ordem, "area": area, "piv": piv, "meta": meta, "conv": conv, "imerg": imerg,
            "grade": grade, "ot": ot}


def pares_mesmo_codigo(piv: pd.DataFrame, conv: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """Telemétrico com série convencional no mesmo código: dia de 7 h a 7 h (20 h ou mais com dado), antes e depois
    do QC, contra o convencional do mesmo dia (critério 6.3)."""
    linhas = []
    for c in [k for k in piv.columns if k in conv.columns]:
        for rot, m in (("bruto", piv[[c]]), ("depois_qc", piv[[c]].mask(mask[[c]].to_numpy(bool)))):
            s = m[c].copy()
            s = s.mask(s > 305.0)
            s.index = s.index.tz_convert(None) - cl.TZ
            dd = s.groupby(cl.dia_convencional(s.index, 0)).sum(min_count=20)
            j = pd.concat([dd.rename("tel"), conv[c].rename("conv")], axis=1, join="inner").dropna()
            if len(j) < 30:
                continue
            linhas.append({"codigo": c, "serie": rot, "dias": int(len(j)), "corr": round(float(j.corr().iloc[0, 1]), 3),
                           "soma_tel": round(float(j.tel.sum()), 1), "soma_conv": round(float(j.conv.sum()), 1),
                           "razao_tel_conv": round(float(j.tel.sum() / max(j.conv.sum(), 1e-9)), 3),
                           "frac_dias_iguais_0p1mm": round(float((np.abs(j.tel - j.conv) <= 0.1).mean()), 3),
                           "frac_dias_iguais_chuvosos": round(float((np.abs(j.tel - j.conv) <= 0.1)[j.conv >= 1].mean()), 3)
                           if (j.conv >= 1).any() else None})
    return pd.DataFrame(linhas)


def deixa_um_fora(conv: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Razão anual de cada convencional contra a IDW dos 8 convencionais mais próximos (sem ele), nos dias em que os
    dois têm valor (critério 6.3; só informativa)."""
    ref = cl.referencia(conv, meta, list(conv.columns), cl.PARAMS, EPSG)
    linhas = []
    for c in conv.columns:
        j = pd.concat([conv[c].rename("p"), ref[c].rename("r")], axis=1).dropna()
        for a, g in j.groupby(j.index.year):
            linhas.append({"codigo": c, "ano": int(a), "dias": int(len(g)), "soma_posto": round(float(g.p.sum()), 1),
                           "soma_ref": round(float(g.r.sum()), 1),
                           "razao": round(float(g.p.sum() / g.r.sum()), 3) if g.r.sum() > 0 else None})
    return pd.DataFrame(linhas)


def main() -> None:
    inicia_log("v04")
    INTER.mkdir(parents=True, exist_ok=True)
    rel = {"inicio": agora_local()}
    d = carrega_jg()
    piv, meta, conv, c, ordem, grade = d["piv"], d["meta"], d["conv"], d["c"], d["ordem"], d["grade"]
    print(f"JG: {len(ordem)} ottobacias, {piv.shape[1]} telemétricos, {piv.shape[0]} horas "
          f"({piv.index.min()} a {piv.index.max()}), {conv.shape[1]} convencionais, {conv.shape[0]} dias")
    rel["entradas"] = {"telemetricos": list(piv.columns), "horas_indice": int(piv.shape[0]),
                       "convencionais_com_serie": list(conv.columns), "dias_conv": int(conv.shape[0])}
    conv_todos = conv
    conv, teste_c1 = cl.c1_convencionais(piv, conv)       # mudança C1 (CRITERIOS, 23:23)
    teste_c1.to_csv(CHUVA / "c1_teste_convencionais_62776800.csv", index=False, float_format="%.4f")
    rel["c1"] = {"teste": teste_c1.round(3).to_dict(orient="records"),
                 "series_retiradas": teste_c1[teste_c1.sai].codigo.tolist(), "convencionais": list(conv.columns)}
    d["conv"] = conv
    print("C1, séries convencionais retiradas:", rel["c1"]["series_retiradas"])
    print(teste_c1.round(3).to_string(index=False))

    mask, tab, res = cl.qc(piv, meta, conv, EPSG)
    ext = res.pop("_extras")
    rel["qc"] = res
    print("convenção de data:", res["convencao_data"])
    if res["convencao_data"]["desloc_dias"] != 0:
        grava_json(CHUVA / "relatorio_v04_v1_v2.json", rel)
        raise SystemExit("PARADA (critério 3.7): a convenção de data no QC deu deslocamento diferente de 0")
    print("marcações:", res["marcacoes"], "| fora pela R4:", res["postos_fora_r4"])
    tab.to_csv(CHUVA / "marcacoes_qc_62776800.csv", index=False, encoding="utf-8")

    # tabelas por posto (testes pareados, critério 6.2)
    tm, rm, cm = ext["tot_m"], ext["ref_m"], ext["cob_m"]

    def derrete(df: pd.DataFrame, nome: str, ind: str) -> pd.DataFrame:
        x = df.copy()
        x.index = x.index.astype(str)
        x.index.name = ind
        x.columns.name = "codigo"
        return x.reset_index().melt(id_vars=ind, var_name="codigo", value_name=nome)

    longo = derrete(tm, "total_mm", "mes").merge(derrete(rm, "referencia_mm", "mes"), on=["mes", "codigo"]).merge(
        derrete(cm, "cobertura", "mes"), on=["mes", "codigo"])
    longo["razao"] = longo.total_mm / longo.referencia_mm
    marc_mes = tab[tab.regra.isin(["R1", "R2"])].assign(mes=lambda x: x.periodo)[["codigo", "mes", "regra"]]
    longo["mes"] = longo.mes.astype(str)
    longo = longo.merge(marc_mes, on=["codigo", "mes"], how="left")
    longo.to_csv(CHUVA / "qc_postos_mes_62776800.csv", index=False, float_format="%.3f")
    ra, ca = ext["razao_a"], ext["cob_a"]
    anual = derrete(ra, "razao_valida", "ano").merge(derrete(ca, "cobertura", "ano"), on=["ano", "codigo"])
    anual["ano"] = anual.ano.astype(int)
    r3 = tab[tab.regra == "R3"].assign(ano=lambda x: pd.to_datetime(x.periodo).dt.year).groupby(["codigo", "ano"]).size()
    anual["horas_r3"] = [int(r3.get((cc, a), 0)) for cc, a in zip(anual.codigo, anual.ano)]
    mm = tab[tab.regra.isin(["R1", "R2"])].assign(ano=lambda x: x.periodo.str[:4].astype(int))
    for regra in ("R1", "R2"):
        g = mm[mm.regra == regra].groupby(["codigo", "ano"]).size()
        anual[f"meses_{regra.lower()}"] = [int(g.get((cc, a), 0)) for cc, a in zip(anual.codigo, anual.ano)]
    anual["fora_r4"] = anual.codigo.isin(res["postos_fora_r4"])
    anual.to_csv(CHUVA / "qc_postos_ano_62776800.csv", index=False, float_format="%.3f")

    # V1 e V2
    px, py = cl.xy(meta, list(piv.columns), EPSG)
    v1, info_v1 = cl.idw(piv, px.to_numpy(), py.to_numpy(), c, ordem, mascara=mask, sem_posto_nan=True)
    idx = cl.indice_completo(piv.index, grade)
    v1c = v1.reindex(idx)
    conv_o, n_conv = cl.convencional_ottobacias(c, conv, meta, EPSG)
    v2, info_v2, padrao = cl.constroi_v2(v1c, conv_o, d["imerg"])
    rel["v1"] = {**info_v1, "horas_sem_posto_no_indice_completo": int(v1c.isna().all(axis=1).sum()),
                 "horas_sem_posto_na_grade": int(v1c.reindex(grade).isna().all(axis=1).sum())}
    rel["v2"] = info_v2
    print("V1:", rel["v1"])
    print("V2:", info_v2)
    v1g = v1c.reindex(grade).to_numpy(np.float32)
    v2g = v2.reindex(grade).to_numpy(np.float32)
    nan_v2 = np.isnan(v2g).all(axis=1)
    rel["v2_grade"] = {"horas": int(len(grade)), "horas_nan": int(nan_v2.sum()),
                       "horas_nan_lista": [str(t) for t in grade[nan_v2][:30]],
                       "horas_otto_nan": int(np.isnan(v2g).sum()),
                       "media_mm_h": float(np.nanmean(v2g)), "max_mm_h": float(np.nanmax(v2g))}
    print("V2 na grade:", {k: v for k, v in rel["v2_grade"].items() if k != "horas_nan_lista"})
    nc = n_conv.reindex(pd.date_range("2016-01-01", "2025-12-31", freq="D"))
    rel["convencionais_por_dia"] = {str(a): {"min": int(g.min()), "mediana": float(g.median()), "max": int(g.max())}
                                    for a, g in nc.groupby(nc.index.year)}

    # contagem dos telemétricos (critério 6.1)
    dentro = meta.reindex(piv.columns).dentro.astype(bool)
    cont = cl.contagem_aprovados(piv, mask, dentro, range(2016, 2026))
    cont.to_csv(CHUVA / "telemetricos_por_ano_62776800.csv", index=False)
    area = float(d["area"].sum())
    por_ano = cont.assign(ok=cont.frac_aprovada >= 0.5, okb=cont.frac_bruta >= 0.5).groupby("ano").apply(
        lambda g: pd.Series({"aprovados_20km": int(g.ok.sum()), "aprovados_dentro": int((g.ok & g.dentro).sum()),
                             "brutos_20km": int(g.okb.sum()), "brutos_dentro": int((g.okb & g.dentro).sum())}))
    por_ano["dens_dentro_por_1000km2"] = por_ano.aprovados_dentro / area * 1000
    rp = json.loads((CHUVA / "relatorio_v03_reproducao_preto.json").read_text(encoding="utf-8"))["preto_contagem"]
    sel = por_ano.loc[2017:2023]
    med_jg, dens_jg = float(sel.aprovados_20km.median()), float(sel.dens_dentro_por_1000km2.median())
    aciona = (med_jg < 0.5 * rp["mediana_aprovados_20km"]) or (dens_jg < rp["mediana_dens_dentro"])
    rel["contagem_telemetricos"] = {"area_km2": round(area, 2), "por_ano": por_ano.to_dict(orient="index"),
                                    "jg_2017_2023_mediana_aprovados_20km": med_jg,
                                    "jg_2017_2023_mediana_dens_dentro": round(dens_jg, 3),
                                    "preto_2021_2025_mediana_aprovados_20km": rp["mediana_aprovados_20km"],
                                    "preto_2021_2025_mediana_dens_dentro": round(rp["mediana_dens_dentro"], 3),
                                    "regra_rede_mais_esparsa_acionada": bool(aciona)}
    print("telemétricos por ano:\n", por_ano.to_string())
    print("regra da rede mais esparsa acionada:", aciona)

    # pares de mesmo código e convencionais deixa-um-fora (relatos)
    pm = pares_mesmo_codigo(piv, conv_todos, mask)
    pm.to_csv(CHUVA / "pares_mesmo_codigo_62776800.csv", index=False)
    duf = deixa_um_fora(conv, meta)
    duf.to_csv(CHUVA / "convencionais_deixa_um_fora_62776800.csv", index=False)
    print("pares de mesmo código:\n", pm.to_string(index=False))

    # sensibilidade: IDW convencional na bacia com e sem os 9 sem marca de pluviômetro (critério 2.2)
    w = d["area"] / d["area"].sum()
    marca = pd.to_numeric(meta.Tipo_Estacao_Pluviometro, errors="coerce")
    sem_marca = [k for k in conv.columns if marca.get(k) != 1]
    conv_o2, _ = cl.convencional_ottobacias(c, conv.drop(columns=sem_marca), meta, EPSG)
    b1 = pd.Series(np.nansum(conv_o.to_numpy() * w[None, :], axis=1), index=conv_o.index)
    b2 = pd.Series(np.nansum(conv_o2.to_numpy() * w[None, :], axis=1), index=conv_o2.index)
    rel["sensibilidade_sem_marca"] = {"codigos": sem_marca,
                                      "anual_com": {int(k): round(float(v), 1) for k, v in b1.groupby(b1.index.year).sum().items()},
                                      "anual_sem": {int(k): round(float(v), 1) for k, v in b2.groupby(b2.index.year).sum().items()}}

    # h5 de saída
    dias = padrao.index
    destino = CHUVA / "chuva_v2_62776800.h5"
    crit = CHUVA / "CRITERIOS_V2_JG.md"
    with h5py.File(destino, "w") as f:
        f.create_dataset("timestamps", data=(grade.as_unit("s").asi8).astype(np.int64))
        f["timestamps"].attrs["descricao"] = "segundos UTC desde 1970, rotulo no inicio da hora (grade da etapa 2)"
        f.create_dataset("precipitation", data=v2g, compression="gzip")
        f["precipitation"].attrs["descricao"] = (
            "V2 (telemqc da JG), mm/h: volume diario (7 h a 7 h local) da IDW (p=2, d>=50 m) dos convencionais, "
            "padrao horario da V1 (telemetria com QC R0-R4), do IMERG ou uniforme; R0 de 305 mm/h reaplicado")
        f.create_dataset("precipitation_v1", data=v1g, compression="gzip")
        f["precipitation_v1"].attrs["descricao"] = ("V1, mm/h: telemetria ANA com QC por regra (R0-R4), IDW(p=2) "
                                                    "dinamica por hora, d>=50 m; NaN = hora sem posto")
        f.create_dataset("cobacia", data=np.array(ordem, dtype="S"))
        f.create_dataset("dias_convencionais", data=(pd.DatetimeIndex(dias).as_unit("s").asi8).astype(np.int64))
        f.create_dataset("padrao_v2", data=padrao.to_numpy(np.int8), compression="gzip")
        f["padrao_v2"].attrs["codigos"] = ("0 sem volume convencional; 1 telemetrico (V1); 2 IMERG; 3 uniforme; "
                                           "4 IMERG por hora sem posto; 5 uniforme por hora sem posto")
        f.create_dataset("convencional_ottobacia_mm_dia",
                         data=conv_o.reindex(dias).to_numpy(np.float32), compression="gzip")
        f.create_dataset("convencionais_no_dia", data=n_conv.reindex(dias).fillna(0).to_numpy(np.int16))
        f.attrs.update({"bacia": "62776800", "epsg_metrico": EPSG, "versao": "telemqc-jg-2026-11-21",
                        "criterios": str(crit), "criterios_sha256": sha256(crit),
                        "qc_params": json.dumps(res["params"]), "postos_fora_r4": ",".join(res["postos_fora_r4"]),
                        "telemetricos": ",".join(piv.columns), "convencionais": ",".join(conv.columns),
                        "cap_mm_h": 305.0, "created": datetime.now().isoformat(timespec="seconds")})
    rel["saida"] = {"arquivo": str(destino), "sha256": sha256(destino)}
    rel["fim"] = agora_local()
    grava_json(CHUVA / "relatorio_v04_v1_v2.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
