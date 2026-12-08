"""Etapa 2 do Preto, f05: IMERG horario das 182 unidades pelo metodo do P1 (poligono simplificado a 1.000 m, reserva
pelo centroide nas unidades de poligono nulo, hora = media das meias horas H:00 e H:30, NaN restante para 0;
conferido no G2) e criterios 4a a 4e do CRITERIOS_ETAPA2.md, como o f05 da JG (copia em origem/jg_f05_imerg_jg.py).
Processa mes a mes.

Saidas: forcantes/_intermediarios/imerg_horario.npz e forcantes/relatorio_f05_imerg_182.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forcantes_lib as fl  # noqa: E402

import json  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
B = fl.BRUTOS / "u182"
B245 = fl.BRUTOS / "p1_245"
INTER = fl.FORC / "_intermediarios"
MESES = fl.meses_entre(2020, 2025)
ANOS = range(2020, 2026)
CORTE_US = int(pd.Timestamp("2026-06-01 00:00", tz="UTC").value // 1000)
MAPA = fl.PRETO / "estaticos" / "mapa_pecas_unidades_58585000.csv"


def metas(base, rota):
    out = []
    for a, m in MESES:
        out += json.loads((base / rota / f"{a}-{m:02d}.json").read_text(encoding="utf-8"))["imagens"]
    d = pd.DataFrame(out)
    d["versao"] = d["versao"].astype("int64")
    return d


def le_mes(base, rota, a, m):
    d = pd.read_parquet(base / rota / f"{a}-{m:02d}.parquet")
    d["cob"] = d["cob"].map(fl.norm_cod)
    return d


def anual_soma(ts_s, serie_h):
    s = pd.Series(serie_h, index=pd.to_datetime(ts_s, unit="s", utc=True))
    return {int(a): float(g.sum()) for a, g in s.groupby(s.index.year)}


def main():
    rel = {"inicio": fl.agora(), "criterios_sha256": fl.el.sha256(fl.FORC / "CRITERIOS_ETAPA2.md"),
           "metodo": "IMERG V07 precipitation; poligono simplificado (build_fc do P1) a 1.000 m; reserva pelo centroide; "
                     "hora = media das meias horas (piso da hora); NaN -> 0"}
    ordem = fl.ordem_jg()   # nesta copia da biblioteca: ottobacia/cobacia do estaticos_58585000.h5
    area = fl.areas_jg()
    w = area / area.sum()
    ts = fl.grade_horaria("2020-01-01 00:00", "2025-12-31 23:00")
    idx = pd.to_datetime(ts, unit="s", utc=True)

    # 4a: completude das meias horas (imagens na colecao)
    im = metas(B, "imerg_area_poligono_1000")
    im_c = metas(B, "imerg_centroide")
    t_img = pd.DatetimeIndex(pd.to_datetime(im["t"], unit="ms", utc=True))
    esperadas = pd.date_range("2020-01-01 00:00", "2025-12-31 23:30", freq="30min", tz="UTC")
    ausentes = esperadas.difference(t_img)
    por_hora = pd.Series(1, index=t_img.floor("h")).groupby(level=0).sum().reindex(idx, fill_value=0)
    rel["4a"] = {"meias_horas_esperadas": int(len(esperadas)), "meias_horas_na_colecao": int(len(im)),
                 "ausentes": [str(x) for x in ausentes[:50]], "n_ausentes": int(len(ausentes)),
                 "horas_com_uma_meia_hora": int((por_hora == 1).sum()), "horas_sem_imagem": int((por_hora == 0).sum()),
                 "mesmas_imagens_nas_duas_rotas": bool(set(im["t"]) == set(im_c["t"])),
                 "indice_igual_ao_inicio": bool((pd.to_datetime(im["indice"], format="%Y%m%d%H%M%S", utc=True) == t_img).all())}

    # brutos mes a mes: pivots horarios (funcoes do P1) e nulos do poligono
    pa, pc, nul, tot = [], [], {}, {}
    pa245 = []
    for a, m in MESES:
        da = le_mes(B, "imerg_area_poligono_1000", a, m)
        dc = le_mes(B, "imerg_centroide", a, m)
        for c, s in da.groupby("cob")["mean"]:
            nul[c] = nul.get(c, 0) + int(s.isna().sum())
            tot[c] = tot.get(c, 0) + int(len(s))
        pa.append(fl.imerg_horario_area_p1(da))
        pc.append(fl.imerg_horario_centroide_p1(dc))
        pa245.append(fl.imerg_horario_area_p1(le_mes(B245, "imerg_area_poligono_1000", a, m)))
    piv_a, piv_c = pd.concat(pa).sort_index(), pd.concat(pc).sort_index()
    piv_a245 = pd.concat(pa245).sort_index()

    # 4b: unidades de poligono nulo
    nulas = sorted(c for c in nul if nul[c] > 0)
    rel["4b"] = {"unidades_com_nulo": {c: {"fracao_nula": round(nul[c] / tot[c], 4), "area_km2": round(float(area[ordem.index(c)]), 4)}
                                       for c in nulas},
                 "area_total_km2": round(float(sum(area[ordem.index(c)] for c in nulas)), 4)}

    sem_area = piv_a.reindex(index=idx, columns=ordem).isna().to_numpy()
    sem_cen = piv_c.reindex(index=idx, columns=ordem).isna().to_numpy()
    fin, mask = fl.imerg_final_p1(piv_a, piv_c, ordem, ts)
    rel["4a"]["horas_unidade_zeradas_por_falta"] = int((sem_area & sem_cen).sum())
    rel["4a"]["nan_final"] = int(np.isnan(fin).sum())
    rel["4a"]["passa"] = bool(rel["4a"]["nan_final"] == 0)  # o resto do 4a e relatado (criterio)
    rel["4b"]["horas_unidade_com_reserva"] = int(mask.sum())
    rel["4b"]["unidades_com_reserva"] = [ordem[i] for i in np.where(mask.any(axis=0))[0]]

    # 4c: unidades de uma peca contra a peca (extracao das 245)
    q245 = np.load(INTER / "imerg_horario_p1_245.npz")
    cob245 = [str(x) for x in q245["cobacia"]]
    assert np.array_equal(q245["timestamps"], ts)
    mp = pd.read_csv(MAPA, dtype=str)
    grp = mp.groupby("cobacia_merged")["cobacia"].agg(list)
    pares = [(u, v[0]) for u, v in grp.items() if len(v) == 1]
    un1 = {u for u, _ in pares}
    pe1 = {p: u for u, p in pares}
    ci = {"n_unidades_de_uma_peca": len(pares), "dif_max_mm_h": 0.0, "pares": 0, "so_unidade": 0, "so_peca": 0}
    for a, m in MESES:
        du = le_mes(B, "imerg_centroide", a, m)
        dp = le_mes(B245, "imerg_centroide", a, m)
        du = du[du["cob"].isin(un1)]
        dp = dp[dp["cob"].isin(pe1)].assign(cob=lambda d: d["cob"].map(pe1))
        mm = du.merge(dp, on=["cob", "t"], how="outer", suffixes=("_u", "_p"), indicator=True)
        ci["so_unidade"] += int((mm["_merge"] == "left_only").sum())
        ci["so_peca"] += int((mm["_merge"] == "right_only").sum())
        amb = mm[mm["_merge"] == "both"]
        d = (amb["mean_u"].fillna(0.0) - amb["mean_p"].fillna(0.0)).abs()
        ci["pares"] += int(len(d))
        ci["dif_max_mm_h"] = max(ci["dif_max_mm_h"], float(d.max()) if len(d) else 0.0)
    ci["passa"] = bool(len(pares) == 143 and ci["dif_max_mm_h"] <= 1e-4 and ci["so_unidade"] == 0 and ci["so_peca"] == 0)
    razs, cors, sem = [], [], 0
    A = piv_a.reindex(index=idx, columns=ordem)
    P = piv_a245.reindex(index=idx, columns=cob245)
    for u, p in pares:
        x, y = A[u].to_numpy(np.float64), P[p].to_numpy(np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 100 or y[ok].sum() <= 0:
            sem += 1
            continue
        razs.append(x[ok].sum() / y[ok].sum())
        cors.append(np.corrcoef(x[ok], y[ok])[0, 1])
    razs, cors = np.array(razs), np.array(cors)
    cii = {"unidades_comparadas": int(len(razs)), "unidades_sem_poligono_valido": sem,
           "razao_total": {"min": float(razs.min()), "p5": float(np.percentile(razs, 5)), "mediana": float(np.median(razs)),
                           "p95": float(np.percentile(razs, 95)), "max": float(razs.max())},
           "correlacao_horaria": {"min": float(cors.min()), "p5": float(np.percentile(cors, 5)), "mediana": float(np.median(cors)),
                                  "p95": float(np.percentile(cors, 95)), "max": float(cors.max())},
           "n_razao_fora_de_0_99_a_1_01": int(((razs < 0.99) | (razs > 1.01)).sum())}
    rel["4c"] = {"i_centroide": ci, "ii_poligono_informativo": cii}

    # 4d: total anual da bacia contra as 245 pecas (mesma extracao) e informativo contra o h5 do IMERG da V2
    with h5py.File(fl.H5_IMERG_V2, "r") as f:
        tsp = np.concatenate([f[f"{s}/timestamps"][:].astype("int64") for s in fl.SPLITS])
        prall = np.concatenate([f[f"{s}/precipitation"][:] for s in fl.SPLITS]).astype(np.float64)
        area_p = f["ottobacia/area_km2"][:].astype(np.float64)
    wp = area_p / area_p.sum()
    bac182 = fin.astype(np.float64) @ w
    bac245 = q245["imerg"].astype(np.float64) @ wp
    an182, an245 = anual_soma(ts, bac182), anual_soma(ts, bac245)
    raz = {a: an182[a] / an245[a] for a in ANOS}
    d4 = {"anual_182_mm": {a: round(an182[a], 1) for a in ANOS}, "anual_245_mm": {a: round(an245[a], 1) for a in ANOS},
          "razao_182_245": {a: round(raz[a], 5) for a in ANOS}, "media_anual_182_mm": round(float(np.mean([an182[a] for a in ANOS])), 1),
          "corr_horaria_bacia_182_245": round(float(np.corrcoef(bac182, bac245)[0, 1]), 6)}
    ok = all(0.99 <= r <= 1.01 for r in raz.values())
    nota = all(0.97 <= r <= 1.03 for r in raz.values())
    d4["resultado"] = "passa" if ok else ("passa com nota" if nota else "investigar")
    sel = np.isin(ts, tsp)
    an182_p = anual_soma(ts[sel], bac182[sel])
    an_p1 = anual_soma(tsp, prall @ wp)
    d4["informativo_vs_h5_imerg_v2_nas_horas_da_grade_p1"] = {
        "anual_182_mm": {a: round(v, 1) for a, v in an182_p.items()}, "anual_h5_mm": {a: round(v, 1) for a, v in an_p1.items()},
        "razao": {a: round(an182_p[a] / an_p1[a], 5) for a in an_p1},
        "corr_horaria_bacia": round(float(np.corrcoef(bac182[sel], prall @ wp)[0, 1]), 6)}
    rel["4d"] = d4

    # 4e: versao e status das imagens
    st = im.assign(mes=t_img.strftime("%Y-%m")).groupby(["mes", "status"]).size().unstack(fill_value=0)
    prov = st[st["provisional"] > 0] if "provisional" in st.columns else st.iloc[0:0]
    v_im = pd.to_datetime(im["versao"], unit="us", utc=True)
    troc = im[im["versao"] >= CORTE_US].sort_values("t")
    rel["4e"] = {"status_total": {str(k): int(v) for k, v in im["status"].value_counts().items()},
                 "meses_com_provisional": {mm_: int(r["provisional"]) for mm_, r in prov.iterrows()},
                 "versao_mais_recente_utc": str(v_im.max()),
                 "imagens_com_versao_de_2026": int((v_im.dt.year >= 2026).sum()),
                 "imagens_trocadas_depois_de_2026_06_01": int(len(troc)),
                 "lista_trocadas": [{"t_utc": str(pd.to_datetime(r.t, unit="ms", utc=True)),
                                     "versao_utc": str(pd.to_datetime(r.versao, unit="us", utc=True)), "status": r.status}
                                    for r in troc.itertuples()][:500]}

    # informativo: ciclo diurno (hora UTC) da media da bacia
    bacia = pd.Series(bac182, index=idx)
    ciclo = bacia.groupby(bacia.index.hour).mean()
    rel["informativo_ciclo_diurno"] = {"pico_hora_utc": int(ciclo.idxmax()), "vale_hora_utc": int(ciclo.idxmin()),
                                       "mm_h_por_hora": [round(float(x), 4) for x in ciclo.values]}

    INTER.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(INTER / "imerg_horario.npz", timestamps=ts, imerg=fin.astype(np.float32), cobacia=np.array(ordem),
                        reserva_centroide=mask.any(axis=0), meias_horas=por_hora.to_numpy().astype(np.int8))
    rel["fim"] = fl.agora()
    fl.grava_json(fl.FORC / "relatorio_f05_imerg_182.json", rel)
    print({k: rel[k] for k in ("4a", "4b", "4c", "4d", "informativo_ciclo_diurno")})
    print({k: v for k, v in rel["4e"].items() if k != "lista_trocadas"})


if __name__ == "__main__":
    main()
