"""Etapa 2, f05: IMERG horario da JG pelo metodo do P1 (poligono simplificado a 1.000 m, reserva pelo centroide nas
ottobacias de poligono nulo, hora = media das meias horas H:00 e H:30, NaN restante para 0; conferido no E1c) e
criterios 5a a 5d do CRITERIOS_ETAPA2.md.

Saidas: forcantes/_intermediarios/imerg_horario.npz e forcantes/relatorio_f05_imerg_jg.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forcantes_lib as fl  # noqa: E402

import json

import h5py
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
B = fl.BRUTOS / "jg"
INTER = fl.FORC / "_intermediarios"
MESES = fl.meses_entre(2016, 2025)
CHUVA_REF = 1424.8  # mm, CRHEA-USP, 2005 (Barreto, Wendland e Marcuzzo, 2009)


def metas(rota):
    out = []
    for a, m in MESES:
        out += json.loads((B / rota / f"{a}-{m:02d}.json").read_text(encoding="utf-8"))["imagens"]
    return pd.DataFrame(out)


def main():
    rel = {"inicio": fl.agora(), "metodo": "IMERG V07 precipitation; poligono simplificado (build_fc do P1) a 1.000 m; "
                                         "reserva pelo centroide; hora = media das meias horas (piso da hora); NaN -> 0"}
    ordem = fl.ordem_jg()
    area = fl.areas_jg()
    w = area / area.sum()
    ts = fl.grade_horaria("2016-01-01 00:00", "2025-12-31 23:00")
    idx = pd.to_datetime(ts, unit="s", utc=True)

    # 5a: completude das meias horas (imagens na colecao)
    im = metas("imerg_area_poligono_1000")
    im_c = metas("imerg_centroide")
    t_img = pd.DatetimeIndex(pd.to_datetime(im["t"], unit="ms", utc=True))
    esperadas = pd.date_range("2016-01-01 00:00", "2025-12-31 23:30", freq="30min", tz="UTC")
    ausentes = esperadas.difference(t_img)
    por_hora = pd.Series(1, index=t_img.floor("h")).groupby(level=0).sum().reindex(idx, fill_value=0)
    rel["5a"] = {"meias_horas_esperadas": int(len(esperadas)), "meias_horas_na_colecao": int(len(im)),
                 "ausentes": [str(x) for x in ausentes[:50]], "n_ausentes": int(len(ausentes)),
                 "horas_com_uma_meia_hora": int((por_hora == 1).sum()), "horas_sem_imagem": int((por_hora == 0).sum()),
                 "mesmas_imagens_nas_duas_rotas": bool(set(im["t"]) == set(im_c["t"])),
                 "indice_igual_ao_inicio": bool((pd.to_datetime(im["indice"], format="%Y%m%d%H%M%S", utc=True)
                                                 == t_img).all())}

    rep_area = fl.le_brutos(B / "imerg_area_poligono_1000")
    rep_cen = fl.le_brutos(B / "imerg_centroide")
    rep_area["cob"] = rep_area["cob"].map(fl.norm_cod)
    rep_cen["cob"] = rep_cen["cob"].map(fl.norm_cod)

    # 5b: ottobacias de poligono nulo
    nulos = rep_area.groupby("cob")["mean"].apply(lambda s: float(s.isna().mean()))
    nulas = sorted(nulos[nulos > 0].index)
    rel["5b"] = {"ottobacias_com_nulo": {c: {"fracao_nula": round(nulos[c], 4),
                                            "area_km2": round(float(area[ordem.index(c)]), 4)} for c in nulas},
                 "area_total_km2": round(float(sum(area[ordem.index(c)] for c in nulas)), 4),
                 "nulos_no_centroide": int(rep_cen["mean"].isna().sum())}

    piv_a = fl.imerg_horario_area_p1(rep_area)
    piv_c = fl.imerg_horario_centroide_p1(rep_cen)
    sem_area = piv_a.reindex(index=idx, columns=ordem).isna().to_numpy()
    sem_cen = piv_c.reindex(index=idx, columns=ordem).isna().to_numpy()
    fin, mask = fl.imerg_final_p1(piv_a, piv_c, ordem, ts)
    rel["5a"]["horas_ottobacia_zeradas_por_falta"] = int((sem_area & sem_cen).sum())
    rel["5a"]["nan_final"] = int(np.isnan(fin).sum())
    rel["5a"]["passa"] = bool(rel["5a"]["nan_final"] == 0)
    rel["5b"]["horas_ottobacia_com_reserva"] = int(mask.sum())
    rel["5b"]["ottobacias_com_reserva"] = [ordem[i] for i in np.where(mask.any(axis=0))[0]]

    # 5c: total anual na bacia
    bacia = pd.Series(fin.astype(np.float64) @ w, index=idx)
    anual = bacia.groupby(bacia.index.year).sum()  # mm/h x 1 h
    media = float(anual.mean())
    rel["5c"] = {"anual_mm": {int(k): round(float(v), 1) for k, v in anual.items()}, "media_2016_2025_mm": round(media, 1),
                 "ref_chuva_crhea_2005_mm": CHUVA_REF, "razao": round(media / CHUVA_REF, 3),
                 "faixa_mm": [round(0.7 * CHUVA_REF, 1), round(1.3 * CHUVA_REF, 1)]}
    rel["5c"]["passa"] = bool(0.7 * CHUVA_REF <= media <= 1.3 * CHUVA_REF)
    # diferenca area x centroide (informativo)
    cen_full = np.nan_to_num(piv_c.reindex(index=idx, columns=ordem).to_numpy(np.float64), nan=0.0)
    rel["informativo_area_vs_centroide"] = {
        "total_medio_centroide_mm": round(float(pd.Series(cen_full @ w, index=idx).groupby(idx.year).sum().mean()), 1),
        "corr_horaria_bacia": round(float(np.corrcoef(cen_full @ w, fin.astype(np.float64) @ w)[0, 1]), 4)}

    # 5d: status das imagens
    st = im.assign(mes=t_img.strftime("%Y-%m")).groupby(["mes", "status"]).size().unstack(fill_value=0)
    prov = st[st.get("provisional", 0) > 0] if "provisional" in st.columns else st.iloc[0:0]
    rel["5d"] = {"status_total": {str(k): int(v) for k, v in im["status"].value_counts().items()},
                 "meses_com_provisional": {m: int(r["provisional"]) for m, r in prov.iterrows()},
                 "versao_mais_recente_utc": str(pd.to_datetime(int(max(im["versao"])), unit="us", utc=True)),
                 "imagens_com_versao_de_2026": int((pd.to_datetime(im["versao"].astype("int64"), unit="us", utc=True).dt.year >= 2026).sum())}

    # informativo: ciclo diurno (hora UTC) na JG e no IMERG do Preto (mesma convencao de rotulo)
    ciclo = bacia.groupby(bacia.index.hour).mean()
    with h5py.File(fl.H5_IMERG_V2, "r") as f:
        tsp = np.concatenate([f[f"{s}/timestamps"][:].astype("int64") for s in fl.SPLITS])
        prall = np.concatenate([f[f"{s}/precipitation"][:] for s in fl.SPLITS]).astype(np.float64)
        area_p = f["ottobacia/area_km2"][:].astype(np.float64)
    prp = prall.mean(axis=1)
    cp = pd.Series(prp, index=pd.to_datetime(tsp, unit="s", utc=True))
    ciclo_p = cp.groupby(cp.index.hour).mean()
    # informativo: IMERG anual do Preto (h5 da V2, media ponderada por area; media horaria do ano x horas do ano,
    # porque a grade do P1 para em 2025-12-31 00:00)
    bp = pd.Series(prall @ (area_p / area_p.sum()), index=cp.index)
    rel["informativo_preto_imerg_anual_mm"] = {
        int(a): round(float(g.mean() * 24 * (366 if a % 4 == 0 else 365)), 1) for a, g in bp.groupby(bp.index.year)}
    rel["informativo_ciclo_diurno"] = {"jg_pico_hora_utc": int(ciclo.idxmax()), "jg_vale_hora_utc": int(ciclo.idxmin()),
                                       "preto_pico_hora_utc": int(ciclo_p.idxmax()),
                                       "jg_mm_h_por_hora": [round(float(x), 4) for x in ciclo.values]}

    INTER.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(INTER / "imerg_horario.npz", timestamps=ts, imerg=fin.astype(np.float32),
                        cobacia=np.array(ordem), reserva_centroide=mask.any(axis=0),
                        meias_horas=por_hora.to_numpy().astype(np.int8))
    rel["fim"] = fl.agora()
    fl.grava_json(fl.FORC / "relatorio_f05_imerg_jg.json", rel)
    print({k: rel[k] for k in ("5a", "5b", "5c", "5d", "informativo_area_vs_centroide", "informativo_ciclo_diurno")})


if __name__ == "__main__":
    main()
