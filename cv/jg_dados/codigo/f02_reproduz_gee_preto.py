"""Etapa 2, f02: criterios E1b (temperatura) e E1c (IMERG). Extrai no GEE, para o Preto (245 ottobacias do P1),
jan/2021 e jul/2024 pela forma desta etapa (pilhas diarias, reduceRegions por dia, FeatureCollection do build_fc do
P1) e compara com os CSVs do P1 e com o h5 do IMERG que a V2 usa. Saida: forcantes/relatorio_f02_gee_preto.json."""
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


def janela(df, ano, mes):
    t = pd.to_datetime(df["t"], unit="ms", utc=True)
    return df[(t.dt.year == ano) & (t.dt.month == mes)]


def csv_p1(pasta, prefixo, arquivos):
    partes = []
    for nome, (ano, mes) in arquivos:
        d = pd.read_csv(fl.CSV_P1 / pasta / f"{prefixo}_{nome}.csv")
        d["t"] = d["t"].astype("float64").round().astype("int64")
        d["cob"] = d["cob"].map(fl.norm_cod)
        partes.append(janela(d, ano, mes))
    return pd.concat(partes, ignore_index=True)


def compara(rep, ref, rotulo):
    rep = rep.copy()
    rep["cob"] = rep["cob"].map(fl.norm_cod)
    m = ref.merge(rep, on=["cob", "t"], how="outer", suffixes=("_p1", "_rep"), indicator=True)
    ambos = m[m["mean_p1"].notna() & m["mean_rep"].notna()]
    d = (ambos["mean_rep"] - ambos["mean_p1"]).abs()
    nul_p1 = set(m.loc[m["mean_p1"].isna() & (m["_merge"] != "right_only"), "cob"])
    nul_rep = set(m.loc[m["mean_rep"].isna() & (m["_merge"] != "left_only"), "cob"])
    return {"rotulo": rotulo, "linhas_p1": int(len(ref)), "linhas_rep": int(len(rep)),
            "so_p1": int((m["_merge"] == "left_only").sum()), "so_rep": int((m["_merge"] == "right_only").sum()),
            "pares_com_valor": int(len(ambos)), "dif_max": float(d.max()) if len(d) else None,
            "dif_mediana": float(d.median()) if len(d) else None, "dif_media": float(d.mean()) if len(d) else None,
            "frac_iguais_exatos": float((d == 0).mean()) if len(d) else None,
            "ottobacias_nulas_p1": sorted(nul_p1), "ottobacias_nulas_rep": sorted(nul_rep)}


def main():
    rel = {"inicio": fl.agora(), "meses": [f"{a}-{m:02d}" for a, m in MESES]}
    fl.ee_init()
    fc_cen, n = fl.fc_p1(fl.GPKG_PRETO, centroide=True)
    fc_pol, _ = fl.fc_p1(fl.GPKG_PRETO, centroide=False)
    rel["n_ottobacias"] = n
    rotas = {
        "t2m_C1_centroide": (fl.ERA5, fc_cen, fl.ESCALA_NATIVA),
        "t2m_C2_poligono": (fl.ERA5, fc_pol, fl.ESCALA_NATIVA),
        "imerg_area_poligono_1000": (fl.IMERG, fc_pol, fl.ESCALA_AREA),
        "imerg_centroide": (fl.IMERG, fc_cen, fl.ESCALA_NATIVA),
    }
    rel["n_imagens"] = {}
    for nome, (prod, fc, esc) in rotas.items():
        print(nome, flush=True)
        rel["n_imagens"][nome] = fl.extrai_meses(prod, fc, esc, MESES, DEST / nome, workers=2)

    # E1b: temperatura contra os CSVs do P1
    ref_t2m = csv_p1("era5_t2m_md", "t2m_md_otto", [("202101", (2021, 1)), ("202401", (2024, 7))])
    rel["E1b"] = {}
    for nome in ("t2m_C1_centroide", "t2m_C2_poligono"):
        c = compara(fl.le_brutos(DEST / nome), ref_t2m, nome)
        c["passa"] = bool(c["dif_max"] is not None and c["dif_max"] <= 0.01 and c["dif_mediana"] <= 1e-4
                          and c["so_p1"] == 0 and not c["ottobacias_nulas_rep"])
        rel["E1b"][nome] = c
        print(nome, {k: c[k] for k in ("dif_max", "dif_mediana", "so_p1", "so_rep", "passa")}, flush=True)

    # E1c (i): IMERG por area contra os CSVs imerg_md_area do P1
    ref_area = csv_p1("encruz_precip_imerg_md_area", "imerg_md_area_otto", [("202101", (2021, 1)), ("202407", (2024, 7))])
    rep_area = fl.le_brutos(DEST / "imerg_area_poligono_1000")
    c1 = compara(rep_area, ref_area, "imerg_area_poligono_1000")
    c1["passa"] = bool(c1["dif_max"] is not None and c1["dif_max"] <= 1e-4
                       and c1["ottobacias_nulas_p1"] == c1["ottobacias_nulas_rep"])
    # informativo: centroide contra o CSV imerg_md (exportacao do centroide de 01/06)
    ref_cen = csv_p1("encruz_precip_imerg_md", "imerg_md_otto", [("202101", (2021, 1)), ("202407", (2024, 7))])
    rep_cen = fl.le_brutos(DEST / "imerg_centroide")
    c2 = compara(rep_cen, ref_cen, "imerg_centroide_vs_csv_imerg_md")
    # (ii) e (iii): cadeia completa contra o h5 do IMERG da V2
    with h5py.File(fl.H5_IMERG_V2, "r") as f:
        ts = np.concatenate([f[f"{s}/timestamps"][:].astype("int64") for s in fl.SPLITS])
        pr = np.concatenate([f[f"{s}/precipitation"][:] for s in fl.SPLITS])
    _, cob_ordem = fl.lat_centroide(fl.GPKG_PRETO)
    idx = pd.to_datetime(ts, unit="s", utc=True)
    sel = np.zeros(len(ts), bool)
    for a, m in MESES:
        sel |= (idx.year == a) & (idx.month == m)
    piv_a = fl.imerg_horario_area_p1(rep_area)
    piv_c = fl.imerg_horario_centroide_p1(rep_cen)
    fin, mask = fl.imerg_final_p1(piv_a, piv_c, cob_ordem, ts[sel])
    dif = np.abs(fin.astype(np.float64) - pr[sel].astype(np.float64))
    col_res = mask.any(axis=0)
    c3 = {"horas": int(sel.sum()), "dif_max_total": float(dif.max()), "dif_media_total": float(dif.mean()),
          "ottobacias_com_reserva": [cob_ordem[i] for i in np.where(col_res)[0]],
          "dif_max_reserva": float(dif[:, col_res].max()) if col_res.any() else None,
          "dif_max_sem_reserva": float(dif[:, ~col_res].max())}
    c3["passa_ii"] = bool(c3["dif_max_reserva"] is not None and c3["dif_max_reserva"] <= 1e-4)
    c3["passa_iii"] = bool(c3["dif_max_total"] <= 1e-4)
    rel["E1c"] = {"i_area": c1, "informativo_centroide_csv": c2, "ii_iii_cadeia_h5": c3}
    print("E1c i", {k: c1[k] for k in ("dif_max", "dif_mediana", "so_p1", "so_rep", "passa")})
    print("E1c nulas", c1["ottobacias_nulas_p1"], c1["ottobacias_nulas_rep"])
    print("centroide vs csv", {k: c2[k] for k in ("dif_max", "dif_mediana", "so_p1", "so_rep")})
    print("E1c ii/iii", c3)
    rel["fim"] = fl.agora()
    fl.grava_json(fl.FORC / "relatorio_f02_gee_preto.json", rel)


if __name__ == "__main__":
    main()
