"""Etapa 2, f02b: E1c reavaliado so nas imagens do IMERG com system:version anterior a 2026-06-01 (mudanca das
22:27 no CRITERIOS_ETAPA2), com os mesmos limiares. Usa as extracoes ja gravadas pelo f02 (brutos/preto_reproducao)
e consulta no GEE so a versao de cada imagem. Saida: forcantes/relatorio_f02b_e1c_versoes.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forcantes_lib as fl  # noqa: E402

import h5py
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
MESES = [(2021, 1), (2024, 7)]
DEST = fl.BRUTOS / "preto_reproducao"
CORTE_US = int(pd.Timestamp("2026-06-01", tz="UTC").value // 1000)  # system:version em microssegundos


def versoes():
    ee = fl.ee_init()
    out = []
    for a, m in MESES:
        ini = ee.Date.fromYMD(a, m, 1)
        col = ee.ImageCollection(fl.IMERG[0]).filterDate(ini, ini.advance(1, "month"))
        pares = ee.List(col.iterate(lambda img, acc: ee.List(acc).add(
            [img.get("system:time_start"), img.get("system:version"), img.get("status")]), ee.List([]))).getInfo()
        out += [{"t": int(t), "versao": int(v), "status": s} for t, v, s in pares]
    return pd.DataFrame(out)


def main():
    rel = {"inicio": fl.agora(), "corte_versao": "2026-06-01 UTC"}
    v = versoes()
    trocadas = v[v.versao >= CORTE_US]
    rel["imagens"] = int(len(v))
    rel["imagens_trocadas_depois_do_corte"] = [
        {"t_utc": str(pd.to_datetime(r.t, unit="ms", utc=True)),
         "versao_utc": str(pd.to_datetime(r.versao, unit="us", utc=True)), "status": r.status}
        for r in trocadas.itertuples()]
    t_fora = set(trocadas.t)

    def csv(pasta, prefixo, nomes):
        out = []
        for nome, (a, m) in nomes:
            d = pd.read_csv(fl.CSV_P1 / pasta / f"{prefixo}_{nome}.csv")
            d["t"] = d["t"].astype("float64").round().astype("int64")
            d["cob"] = d["cob"].map(fl.norm_cod)
            t = pd.to_datetime(d["t"], unit="ms", utc=True)
            out.append(d[(t.dt.year == a) & (t.dt.month == m)])
        return pd.concat(out, ignore_index=True)

    ref_area = csv("encruz_precip_imerg_md_area", "imerg_md_area_otto", [("202101", (2021, 1)), ("202407", (2024, 7))])
    rep_area = fl.le_brutos(DEST / "imerg_area_poligono_1000")
    rep_area["cob"] = rep_area["cob"].map(fl.norm_cod)
    rep_cen = fl.le_brutos(DEST / "imerg_centroide")
    mm = ref_area.merge(rep_area, on=["cob", "t"], suffixes=("_p1", "_rep"), how="outer", indicator=True)
    mm = mm[~mm.t.isin(t_fora)]
    amb = mm[mm.mean_p1.notna() & mm.mean_rep.notna()]
    d = (amb.mean_rep - amb.mean_p1).abs()
    nul_p1 = sorted(set(mm.loc[mm.mean_p1.isna(), "cob"]))
    nul_rep = sorted(set(mm.loc[mm.mean_rep.isna(), "cob"]))
    i = {"instantes": int(mm.t.nunique()), "pares": int(len(amb)), "dif_max": float(d.max()),
         "so_p1": int((mm["_merge"] == "left_only").sum()), "so_rep": int((mm["_merge"] == "right_only").sum()),
         "ottobacias_nulas_iguais": nul_p1 == nul_rep, "n_nulas": len(nul_rep)}
    i["passa"] = bool(i["dif_max"] <= 1e-4 and i["ottobacias_nulas_iguais"] and i["so_p1"] == 0)

    with h5py.File(fl.H5_IMERG_V2, "r") as f:
        ts = np.concatenate([f[f"{s}/timestamps"][:].astype("int64") for s in fl.SPLITS])
        pr = np.concatenate([f[f"{s}/precipitation"][:] for s in fl.SPLITS])
    _, cob_ordem = fl.lat_centroide(fl.GPKG_PRETO)
    idx = pd.to_datetime(ts, unit="s", utc=True)
    horas_fora = {int(pd.Timestamp(pd.to_datetime(t, unit="ms", utc=True).floor("h")).value // 10**9) for t in t_fora}
    sel = np.zeros(len(ts), bool)
    for a, m in MESES:
        sel |= (idx.year == a) & (idx.month == m)
    sel &= ~np.isin(ts, list(horas_fora))
    fin, mask = fl.imerg_final_p1(fl.imerg_horario_area_p1(rep_area), fl.imerg_horario_centroide_p1(rep_cen),
                                  cob_ordem, ts[sel])
    dif = np.abs(fin.astype(np.float64) - pr[sel].astype(np.float64))
    res = mask.any(axis=0)
    ii_iii = {"horas": int(sel.sum()), "horas_excluidas": sorted(str(pd.to_datetime(h, unit="s", utc=True)) for h in horas_fora),
              "dif_max_reserva": float(dif[:, res].max()), "dif_max_total": float(dif.max()),
              "n_ottobacias_reserva": int(res.sum())}
    ii_iii["passa_ii"] = bool(ii_iii["dif_max_reserva"] <= 1e-4)
    ii_iii["passa_iii"] = bool(ii_iii["dif_max_total"] <= 1e-4)
    rel["E1c_i"] = i
    rel["E1c_ii_iii"] = ii_iii
    rel["fim"] = fl.agora()
    fl.grava_json(fl.FORC / "relatorio_f02b_e1c_versoes.json", rel)
    print(rel)


if __name__ == "__main__":
    main()
