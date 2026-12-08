"""Etapa 2 do Preto, f02: portoes G1 a G3 e informativo I1 do CRITERIOS_ETAPA2.md, nas 245 pecas do P1, com a
extracao do f01 (forcantes/brutos/p1_245). Replica o f01, o f02 e o f02b da JG (copias em origem/jg_*), agora em todo o
periodo de 2021 a 2025 e com a cadeia do P1 aplicada a extracao nova:
- G1: ETP da extracao nova de t2m contra o pet do h5 V2 do P1 (43.801 h x 245), ate 1e-6 mm/h;
- G2: IMERG (i) poligono contra os CSVs imerg_md_area do P1, (ii) reserva e (iii) cadeia completa contra o h5 do
  IMERG da V2, ate 1e-4 mm/h, so nos instantes com system:version anterior a 2026-06-01 00:00 UTC;
- G3: a mesma exclusao para o ERA5-Land (so se o G1 estrito falhar) e o teto de 5% de horas excluidas;
- I1: 2020 contra os CSVs t2m e imerg_md do P1 (informativo).
Processa mes a mes (memoria). Grava as matrizes horarias das 245 pecas na grade de 2020 a 2025 em
forcantes/_intermediarios/ e o relatorio forcantes/relatorio_f02_portoes_245.json.

Sem argumentos, e a primeira rodada (t2m de brutos/p1_245/t2m_centroide, pilha unica por mes). Depois da mudanca das
03:08 do CRITERIOS_ETAPA2.md, a segunda rodada usa o t2m extraido por projecao (f01b):
  --rota-t2m t2m_centroide_por_projecao --relatorio relatorio_f02_portoes_245_r2.json
O IMERG vem sempre de brutos/p1_245/imerg_area_poligono_1000 e imerg_centroide (f01)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forcantes_lib as fl  # noqa: E402

import json  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
B = fl.BRUTOS / "p1_245"
INTER = fl.FORC / "_intermediarios"
MESES = fl.meses_entre(2020, 2025)
CORTE = pd.Timestamp("2026-06-01 00:00", tz="UTC")
CORTE_US = int(CORTE.value // 1000)  # system:version em microssegundos
TETO_EXCLUSAO = 0.05
TOL_PET, TOL_IMERG = 1e-6, 1e-4
CSV_T2M = fl.CSV_P1 / "era5_t2m_md"
CSV_AREA = fl.CSV_P1 / "encruz_precip_imerg_md_area"
CSV_CEN = fl.CSV_P1 / "encruz_precip_imerg_md"


def log(msg):
    print(msg, flush=True)


def metas(rota):
    out = []
    for a, m in MESES:
        out += json.loads((B / rota / f"{a}-{m:02d}.json").read_text(encoding="utf-8"))["imagens"]
    d = pd.DataFrame(out)
    d["versao"] = d["versao"].astype("int64")
    d["t"] = d["t"].astype("int64")
    return d


def le_mes(rota, a, m):
    d = pd.read_parquet(B / rota / f"{a}-{m:02d}.parquet")
    d["cob"] = d["cob"].map(fl.norm_cod)
    return d


def le_csv(p):
    d = pd.read_csv(p)
    d["t"] = d["t"].astype("float64").round().astype("int64")
    d["cob"] = d["cob"].map(fl.norm_cod)
    d["mean"] = pd.to_numeric(d["mean"], errors="coerce").astype("float64")
    return d[["cob", "t", "mean"]]


def meses_de(d):
    t = pd.to_datetime(d["t"], unit="ms", utc=True)
    return sorted({(int(a), int(m)) for a, m in zip(t.dt.year, t.dt.month)})


class Acumula:
    """Acumula a comparacao longa (cob, t) de varios blocos: rep (extracao nova) contra ref (P1)."""

    def __init__(self):
        self.n_ref = self.n_rep = self.so_ref = self.so_rep = self.pares = self.iguais = self.dif_pos = 0
        self.dif_max = 0.0
        self.soma = 0.0
        self.nul_ref, self.nul_rep = set(), set()
        self.t_dif_max = None
        self.t_com_dif = set()

    def add(self, rep, ref, excluir_t=frozenset(), limiar=0.0):
        if excluir_t:
            rep = rep[~rep["t"].isin(excluir_t)]
            ref = ref[~ref["t"].isin(excluir_t)]
        self.n_ref += len(ref)
        self.n_rep += len(rep)
        self.nul_ref |= set(ref.loc[ref["mean"].isna(), "cob"])
        self.nul_rep |= set(rep.loc[rep["mean"].isna(), "cob"])
        mm = ref.merge(rep, on=["cob", "t"], how="outer", suffixes=("_p1", "_rep"), indicator=True)
        self.so_ref += int((mm["_merge"] == "left_only").sum())
        self.so_rep += int((mm["_merge"] == "right_only").sum())
        amb = mm[mm["mean_p1"].notna() & mm["mean_rep"].notna()]
        d = (amb["mean_rep"] - amb["mean_p1"]).abs()
        self.pares += len(d)
        self.iguais += int((d == 0).sum())
        self.dif_pos += int((d > limiar).sum())
        self.soma += float(d.sum())
        self.t_com_dif |= set(amb.loc[d > limiar, "t"].tolist())
        if len(d) and float(d.max()) > self.dif_max:
            self.dif_max = float(d.max())
            self.t_dif_max = str(pd.to_datetime(int(amb.loc[d.idxmax(), "t"]), unit="ms", utc=True))

    def resumo(self):
        return {"linhas_p1": self.n_ref, "linhas_rep": self.n_rep, "so_p1": self.so_ref, "so_rep": self.so_rep,
                "pares_com_valor": self.pares, "dif_max": self.dif_max, "instante_dif_max": self.t_dif_max,
                "dif_media": self.soma / self.pares if self.pares else None,
                "frac_iguais_exatos": self.iguais / self.pares if self.pares else None,
                "pares_acima_do_limiar": self.dif_pos, "instantes_com_dif_acima_do_limiar": len(self.t_com_dif),
                "ottobacias_nulas_p1": sorted(self.nul_ref), "ottobacias_nulas_rep": sorted(self.nul_rep)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rota-t2m", default="t2m_centroide")
    ap.add_argument("--relatorio", default="relatorio_f02_portoes_245.json")
    args = ap.parse_args()
    rel = {"inicio": fl.agora(), "argumentos": vars(args), "criterios_sha256": fl.el.sha256(fl.FORC / "CRITERIOS_ETAPA2.md"),
           "corte_versao_utc": str(CORTE), "teto_exclusao": TETO_EXCLUSAO}
    lat_by_cob, cob_p1 = fl.lat_centroide(fl.GPKG_PRETO)
    assert len(cob_p1) == 245
    with h5py.File(fl.H5_V2, "r") as f:
        ts_h5 = np.concatenate([f[f"{s}/timestamps"][:].astype("int64") for s in fl.SPLITS])
        pet_h5 = np.concatenate([f[f"{s}/pet"][:] for s in fl.SPLITS]).astype(np.float64)
        area_h5 = f["ottobacia/area_km2"][:].astype(np.float64)
    with h5py.File(fl.H5_IMERG_V2, "r") as f:
        ts_im = np.concatenate([f[f"{s}/timestamps"][:].astype("int64") for s in fl.SPLITS])
        pr_h5 = np.concatenate([f[f"{s}/precipitation"][:] for s in fl.SPLITS]).astype(np.float64)
    assert np.array_equal(ts_h5, ts_im)
    gp = fl.gpd.read_file(fl.GPKG_PRETO)
    rel["ordem_245"] = {"n": len(cob_p1), "area_gpkg_vs_h5_dif_max_km2": float(np.abs(gp["area_km2"].to_numpy() - area_h5).max())}
    ts_full = fl.grade_horaria("2020-01-01 00:00", "2025-12-31 23:00")
    idx_h5 = pd.to_datetime(ts_h5, unit="s", utc=True)
    rel["grade_h5"] = [str(idx_h5[0]), str(idx_h5[-1]), int(len(ts_h5))]

    # ------------------------------------------------------------------ versoes das imagens
    m_t2m = metas(args.rota_t2m)
    m_ia = metas("imerg_area_poligono_1000")
    m_ic = metas("imerg_centroide")
    rel["imagens"] = {"t2m": int(len(m_t2m)), "imerg_area": int(len(m_ia)), "imerg_centroide": int(len(m_ic)),
                      "imerg_mesmas_nas_duas_rotas": bool(set(m_ia["t"]) == set(m_ic["t"]))}
    troc_t2m = m_t2m[m_t2m["versao"] >= CORTE_US]
    troc_im = m_ia[m_ia["versao"] >= CORTE_US]
    dias_troc = {int(pd.Timestamp(pd.to_datetime(t, unit="ms", utc=True).floor("D")).value // 10**9) for t in troc_t2m["t"]}
    horas_troc_im = {int(pd.Timestamp(pd.to_datetime(t, unit="ms", utc=True).floor("h")).value // 10**9) for t in troc_im["t"]}
    t_troc_im_ms = frozenset(int(t) for t in troc_im["t"])
    dia_h5 = (ts_h5 // 86400) * 86400
    excl_pet = np.isin(dia_h5, list(dias_troc))
    excl_im = np.isin(ts_h5, list(horas_troc_im))

    def lista(dfv):
        return [{"t_utc": str(pd.to_datetime(r.t, unit="ms", utc=True)), "versao_utc": str(pd.to_datetime(r.versao, unit="us", utc=True)),
                 "status": r.status} for r in dfv.sort_values("t").itertuples()]

    v_t2m = pd.to_datetime(m_t2m["versao"], unit="us", utc=True)
    v_im = pd.to_datetime(m_ia["versao"], unit="us", utc=True)
    rel["versoes"] = {
        "t2m": {"min_utc": str(v_t2m.min()), "max_utc": str(v_t2m.max()), "trocadas_depois_do_corte": int(len(troc_t2m)),
                "trocadas_2021_2025": int((pd.to_datetime(troc_t2m["t"], unit="ms", utc=True).dt.year >= 2021).sum()),
                "lista_trocadas": lista(troc_t2m)[:200]},
        "imerg": {"min_utc": str(v_im.min()), "max_utc": str(v_im.max()), "trocadas_depois_do_corte": int(len(troc_im)),
                  "trocadas_2021_2025": int((pd.to_datetime(troc_im["t"], unit="ms", utc=True).dt.year >= 2021).sum()),
                  "com_versao_de_2026": int((v_im.dt.year >= 2026).sum()),
                  "status": {str(k): int(v) for k, v in m_ia["status"].value_counts().items()},
                  "lista_trocadas": lista(troc_im)[:500]},
    }
    log(f"versoes: t2m trocadas {len(troc_t2m)}, imerg trocadas {len(troc_im)}")

    # ------------------------------------------------------------------ G1 e diagnostico do t2m
    csvs_lidos = {}
    petd_partes, diag_t2m, i1 = [], Acumula(), {}
    for ano in range(2020, 2026):
        df = fl.le_brutos(B / args.rota_t2m, [(ano, m) for m in range(1, 13)])
        df["cob"] = df["cob"].map(fl.norm_cod)
        petd_partes.append(fl.pet_diaria_p1(df, lat_by_cob))
        arq = CSV_T2M / f"t2m_md_otto_{ano}01.csv"
        csvs_lidos[str(arq)] = fl.el.sha256(arq)
        ref = le_csv(arq)
        ref = ref[pd.to_datetime(ref["t"], unit="ms", utc=True).dt.year == ano]
        if ano == 2020:
            a20 = Acumula()
            a20.add(df[["cob", "t", "mean"]], ref)
            petd_csv20 = fl.pet_diaria_p1(ref, lat_by_cob)
            d20 = (petd_partes[-1].reindex_like(petd_csv20) - petd_csv20).abs()
            i1["t2m_2020_vs_csv_p1"] = a20.resumo()
            i1["pet_2020_dif_max_mm_dia"] = float(np.nanmax(d20.to_numpy()))
            i1["pet_2020_dias_ottobacias"] = list(d20.shape)
        else:
            diag_t2m.add(df[["cob", "t", "mean"]], ref)
        log(f"  t2m {ano}: ok")
        del df, ref
    petd = pd.concat(petd_partes).sort_index()
    rel["pet_diaria"] = {"dias": int(petd.shape[0]), "ottobacias": int(petd.shape[1]), "nan": int(petd.isna().sum().sum())}
    peth = fl.pet_horaria_p1(petd, cob_p1, ts_h5).astype(np.float64)
    dif = np.abs(peth - pet_h5)
    g1 = {"forma": list(pet_h5.shape), "dif_max_estrito_mm_h": float(dif.max()), "dif_media_mm_h": float(dif.mean()),
          "frac_iguais_exatos": float((dif == 0).mean()), "dias_sem_pet": int((~pd.DatetimeIndex(idx_h5.floor("D")).isin(petd.index)).sum()),
          "media_h5_mm_dia": float(24 * pet_h5.mean()), "media_nova_mm_dia": float(24 * peth.mean())}
    g1["passa_estrito"] = bool(g1["dif_max_estrito_mm_h"] <= TOL_PET)
    g1["horas_excluidas_g3"] = int(excl_pet.sum())
    g1["frac_horas_excluidas_g3"] = float(excl_pet.mean())
    g1["dif_max_sem_dias_trocados_mm_h"] = float(dif[~excl_pet].max()) if (~excl_pet).any() else None
    g1["passa_com_exclusao_g3"] = bool(g1["dif_max_sem_dias_trocados_mm_h"] is not None and g1["dif_max_sem_dias_trocados_mm_h"] <= TOL_PET
                                       and g1["frac_horas_excluidas_g3"] <= TETO_EXCLUSAO)
    g1["passa"] = bool(g1["passa_estrito"] or g1["passa_com_exclusao_g3"])
    g1["via"] = "estrita" if g1["passa_estrito"] else ("exclusao G3" if g1["passa_com_exclusao_g3"] else "nao passa")
    if not g1["passa_estrito"]:
        lin = np.where(dif.max(axis=1) > TOL_PET)[0]
        g1["horas_acima_do_limiar"] = int(len(lin))
        g1["dias_acima_do_limiar"] = sorted({str(idx_h5[i].floor("D").date()) for i in lin})[:100]
    g1["diagnostico_t2m_vs_csv_p1_2021_2025"] = diag_t2m.resumo()
    rel["G1"] = g1
    log(f"G1: {g1['via']} | dif max estrito {g1['dif_max_estrito_mm_h']:.3g} | t2m dif max {diag_t2m.dif_max:.3g}")
    peth_full = fl.pet_horaria_p1(petd, cob_p1, ts_full)

    # ------------------------------------------------------------------ G2 (i): poligono contra os CSVs por area
    ac_i, ac_i_estrito = Acumula(), Acumula()
    for arq in sorted(CSV_AREA.glob("imerg_md_area_otto_*.csv")):
        csvs_lidos[str(arq)] = fl.el.sha256(arq)
        ref = le_csv(arq)
        rep = pd.concat([le_mes("imerg_area_poligono_1000", a, m) for a, m in meses_de(ref)], ignore_index=True)
        ac_i.add(rep, ref, excluir_t=t_troc_im_ms, limiar=TOL_IMERG)
        ac_i_estrito.add(rep, ref, limiar=TOL_IMERG)
        log(f"  area {arq.name}: dif max ate aqui {ac_i.dif_max:.3g} (estrito {ac_i_estrito.dif_max:.3g})")
    i_ = ac_i.resumo()
    i_["passa"] = bool(i_["dif_max"] <= TOL_IMERG and i_["ottobacias_nulas_p1"] == i_["ottobacias_nulas_rep"] and i_["so_p1"] == 0)
    i_["estrito_sem_exclusao"] = {k: v for k, v in ac_i_estrito.resumo().items() if not k.startswith("ottobacias")}

    # informativo e I1: centroide contra os CSVs imerg_md
    ac_c, ac_c20 = Acumula(), Acumula()
    for arq in sorted(CSV_CEN.glob("imerg_md_otto_*.csv")):
        ano = int(arq.stem.split("_")[-1][:4])
        if ano < 2020:
            continue
        csvs_lidos[str(arq)] = fl.el.sha256(arq)
        ref = le_csv(arq)
        rep = pd.concat([le_mes("imerg_centroide", a, m) for a, m in meses_de(ref) if (a, m) in MESES], ignore_index=True)
        (ac_c20 if ano == 2020 else ac_c).add(rep, ref, excluir_t=t_troc_im_ms, limiar=TOL_IMERG)
        log(f"  centroide {arq.name}: ok")
    inf_c = ac_c.resumo()
    i1["imerg_centroide_2020_vs_csv_p1_sem_trocadas"] = ac_c20.resumo()
    i1["imerg_trocadas_2020"] = int((pd.to_datetime(troc_im["t"], unit="ms", utc=True).dt.year == 2020).sum())
    i1["t2m_trocadas_2020"] = int((pd.to_datetime(troc_t2m["t"], unit="ms", utc=True).dt.year == 2020).sum())

    # ------------------------------------------------------------------ G2 (ii) e (iii): cadeia completa contra o h5
    pa, pc = [], []
    for a, m in MESES:
        pa.append(fl.imerg_horario_area_p1(le_mes("imerg_area_poligono_1000", a, m)))
        pc.append(fl.imerg_horario_centroide_p1(le_mes("imerg_centroide", a, m)))
    piv_a, piv_c = pd.concat(pa).sort_index(), pd.concat(pc).sort_index()
    fin, mask = fl.imerg_final_p1(piv_a, piv_c, cob_p1, ts_h5)
    d3 = np.abs(fin.astype(np.float64) - pr_h5)
    res = mask.any(axis=0)
    ok = ~excl_im
    ii_iii = {"horas": int(len(ts_h5)), "horas_excluidas": int(excl_im.sum()), "frac_horas_excluidas": float(excl_im.mean()),
              "n_ottobacias_reserva": int(res.sum()), "ottobacias_reserva": [cob_p1[i] for i in np.where(res)[0]],
              "dif_max_reserva": float(d3[ok][:, res].max()) if res.any() else None,
              "dif_max_total": float(d3[ok].max()), "dif_media_total": float(d3[ok].mean()),
              "estrito_dif_max_total": float(d3.max()),
              "estrito_horas_acima_do_limiar": int((d3.max(axis=1) > TOL_IMERG).sum())}
    lin = np.where(d3[ok].max(axis=1) > TOL_IMERG)[0]
    ii_iii["horas_nao_excluidas_acima_do_limiar"] = [str(idx_h5[ok][i]) for i in lin[:100]]
    ii_iii["passa_ii"] = bool(ii_iii["dif_max_reserva"] is not None and ii_iii["dif_max_reserva"] <= TOL_IMERG)
    ii_iii["passa_iii"] = bool(ii_iii["dif_max_total"] <= TOL_IMERG)
    g2 = {"i_area": i_, "ii_iii_cadeia_h5": ii_iii, "informativo_centroide_vs_csv_imerg_md_2021_2025": inf_c,
          "teto_exclusao_ok": bool(ii_iii["frac_horas_excluidas"] <= TETO_EXCLUSAO)}
    g2["passa"] = bool(i_["passa"] and ii_iii["passa_ii"] and ii_iii["passa_iii"] and g2["teto_exclusao_ok"])
    rel["G2"] = g2
    rel["G3"] = {"t2m_dias_trocados": len(dias_troc), "t2m_horas_excluidas_na_grade_p1": int(excl_pet.sum()),
                 "t2m_frac": float(excl_pet.mean()), "t2m_exclusao_usada": bool(not g1["passa_estrito"]),
                 "imerg_horas_excluidas_na_grade_p1": int(excl_im.sum()), "imerg_frac": float(excl_im.mean()),
                 "teto": TETO_EXCLUSAO}
    rel["I1"] = i1
    log(f"G2: i {i_['passa']} (dif {i_['dif_max']:.3g}, nulas {len(i_['ottobacias_nulas_rep'])}); "
        f"ii {ii_iii['passa_ii']}; iii {ii_iii['passa_iii']} (dif {ii_iii['dif_max_total']:.3g}); excluidas {ii_iii['horas_excluidas']}")

    # ------------------------------------------------------------------ intermediarios das 245 (grade de 2020 a 2025)
    fin_full, mask_full = fl.imerg_final_p1(piv_a, piv_c, cob_p1, ts_full)
    t_img = pd.DatetimeIndex(pd.to_datetime(m_ia["t"], unit="ms", utc=True))
    por_hora = pd.Series(1, index=t_img.floor("h")).groupby(level=0).sum().reindex(pd.to_datetime(ts_full, unit="s", utc=True), fill_value=0)
    INTER.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(INTER / "pet_horaria_p1_245.npz", timestamps=ts_full, pet=peth_full.astype(np.float32), cobacia=np.array(cob_p1))
    np.savez_compressed(INTER / "imerg_horario_p1_245.npz", timestamps=ts_full, imerg=fin_full.astype(np.float32), cobacia=np.array(cob_p1),
                        reserva_centroide=mask_full.any(axis=0), meias_horas=por_hora.to_numpy().astype(np.int8))
    rel["intermediarios"] = {"pet_horaria_p1_245.npz": list(peth_full.shape), "imerg_horario_p1_245.npz": list(fin_full.shape),
                             "imerg_nan": int(np.isnan(fin_full).sum()), "pet_nan": int(np.isnan(peth_full).sum())}
    rel["csvs_p1_sha256"] = csvs_lidos
    rel["passa_portoes"] = bool(g1["passa"] and g2["passa"])
    rel["fim"] = fl.agora()
    fl.grava_json(fl.FORC / args.relatorio, rel)
    log(json.dumps({"G1": {k: g1[k] for k in ("via", "dif_max_estrito_mm_h", "dif_max_sem_dias_trocados_mm_h", "horas_excluidas_g3")},
                    "G2": {"i": i_["passa"], "ii": ii_iii["passa_ii"], "iii": ii_iii["passa_iii"], "excluidas": ii_iii["horas_excluidas"]},
                    "passa_portoes": rel["passa_portoes"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
