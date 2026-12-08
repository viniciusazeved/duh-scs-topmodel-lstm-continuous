"""A1 a A4 (código próprio, o mesmo do b05, em forma de módulo)."""
from pathlib import Path

import numpy as np
import pandas as pd

import comum as C

PORT_H = Path(r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG\dados\derivados\horario.parquet")
CSV_P = Path(r"D:\TTD_SCS_LSTM\data\raw\vazao\58585000-MANUEL DUARTE.csv")
CFG = {
    "JG": dict(meses=("2016-01", "2023-12"), anos=list(range(2016, 2024)), a3_anos=list(range(2016, 2024)),
               a4_anos=list(range(2017, 2024)), a4=(672.0, 1165.0), ultimo_mes={}),
    "Preto": dict(meses=("2021-01", "2025-11"), anos=list(range(2021, 2026)), a3_anos=[2024],
                  a4_anos=list(range(2021, 2026)), a4=(750.0, 1300.0), ultimo_mes={2025: 11}),
}


def mensal_local(ts, serie):
    t = pd.to_datetime(ts, unit="s") - pd.Timedelta(hours=3)
    s = pd.Series(serie, index=t)
    return s.groupby(s.index.to_period("M")).sum(min_count=1)


def grades(b, u, ts):
    import h5py
    a = u.area / u.area.sum()
    with h5py.File(b.forcantes, "r") as f:
        im = f["imerg"][:].astype(np.float64)
    IMm = mensal_local(ts, (im * a[None, :]).sum(1))
    pasta = C.NV / ("jg_dados/chuva/grades" if b.nome == "JG" else "preto_dados/chuva/grades")
    ch = pd.read_csv(pasta / f"chirps_diario_{b.codigo}.csv", index_col=0, parse_dates=True)["p_mm"]
    er = pd.read_csv(pasta / f"era5land_diario_utc_{b.codigo}.csv", index_col=0, parse_dates=True)["p_mm"]
    ms = pd.read_parquet(pasta / f"mswep_horario_bacia_{b.codigo}.parquet")
    mts = ((ms.hora.dt.tz_convert(None) - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).to_numpy()
    G = pd.DataFrame({"chirps": ch.groupby(ch.index.to_period("M")).sum(min_count=1), "imerg": IMm,
                      "era5land": er.groupby(er.index.to_period("M")).sum(min_count=1),
                      "mswep": mensal_local(mts, ms.p_mm_h.to_numpy())})
    G.loc[G.index < pd.Period("2021-01", "M"), "mswep"] = np.nan
    return G


def q_anual(b, area_km2, anos):
    if b.nome == "JG":
        q = pd.read_parquet(PORT_H)
        q = q[q.codigo.astype(str) == "62776800"].sort_values("hora")
        q = q[(q.vazao_m3s > 0) & q.vazao_m3s.notna()]
        q = q[~((q.cota_cm < 80) | (q.cota_cm > 400))]
        loc = q.hora.dt.tz_convert(None) - pd.Timedelta(hours=3)
        q = q[~((loc >= pd.Timestamp("2017-03-12 23:00")) & (loc <= pd.Timestamp("2017-04-05 11:00"))).to_numpy()]
        v = q.vazao_m3s.to_numpy(); h = q.hora.to_numpy()
        g = np.zeros(len(v), int); k = 0
        for i in range(1, len(v)):
            if not (v[i] == v[i - 1] and (h[i] - h[i - 1]) == np.timedelta64(1, "h")):
                k += 1
            g[i] = k
        tam = pd.Series(g).map(pd.Series(g).value_counts()).to_numpy()
        q = q[tam < 168]
        qh = pd.Series(q.vazao_m3s.to_numpy(), index=q.hora.dt.tz_convert(None))
    else:
        df = pd.read_csv(CSV_P, sep=";", encoding="latin-1", dtype=str)
        cq = [c for c in df.columns if c.lower().startswith("vaz")][0]
        t = pd.to_datetime(df["Data"].str.strip() + " " + df["Hora"].str.strip(), format="%d/%m/%Y %H:%M:%S", errors="coerce")
        vv = pd.to_numeric(df[cq].astype(str).str.strip().str.replace(",", "."), errors="coerce")
        s = pd.Series(vv.to_numpy(), index=t + pd.Timedelta(hours=3))
        s = s[np.isfinite(s.to_numpy()) & s.index.notna()]
        qh = s.groupby(s.index.floor("h")).mean()
    loc = qh.index - pd.Timedelta(hours=3)
    out = {}
    for y in anos:
        m = loc.year == y
        horas = (pd.Timestamp(f"{y + 1}-01-01") - pd.Timestamp(f"{y}-01-01")) / pd.Timedelta(hours=1)
        n = int(m.sum())
        out[y] = {"cob": n / horas, "q_mm": float(qh[m].mean()) * horas * 3600 / (area_km2 * 1e6) * 1000 if n else np.nan}
    return out


def testes(b, u, ts, P, G, Q):
    cfg = CFG[b.nome]
    a = u.area / u.area.sum()
    pb = np.nansum(P * a[None, :], axis=1)
    G = G.copy()
    G["v2"] = mensal_local(ts, pb)
    G["mediana"] = G[["chirps", "imerg", "era5land", "mswep"]].median(axis=1, skipna=True)
    G["razao"] = G.v2 / G.mediana
    p0, p1 = pd.Period(cfg["meses"][0], "M"), pd.Period(cfg["meses"][1], "M")
    Gd = G[(G.index >= p0) & (G.index <= p1) & (G.mediana >= 20)]
    a1 = {str(k): round(float(v), 4) for k, v in Gd.razao.items() if v < 0.5 or v > 2.0}
    a2, a3, a4 = {}, {}, {}
    pbs = pd.Series(pb, index=pd.to_datetime(ts, unit="s") - pd.Timedelta(hours=3))
    for y in cfg["anos"]:
        um = cfg["ultimo_mes"].get(y, 12)
        sel = G[(G.index.year == y) & (G.index.month <= um)]
        tot = sel[["chirps", "imerg", "era5land", "mswep"]].sum(min_count=1)
        if y < 2021:
            tot["mswep"] = np.nan
        a2[y] = round(float(sel.v2.sum() / np.nanmedian(tot.to_numpy(float))), 4)
        sj = G[(G.index.year == y) & (G.index.month >= 6) & (G.index.month <= 9)]
        tj = sj[["chirps", "imerg", "era5land", "mswep"]].sum(min_count=1)
        if y < 2021:
            tj["mswep"] = np.nan
        if y in cfg["a3_anos"]:
            a3[y] = (round(float(sj.v2.sum()), 2), round(float(1.3 * np.nanmax(tj.to_numpy(float))), 2))
        if y in cfg["a4_anos"] and Q[y]["cob"] >= 0.95:
            a4[y] = round(float(pbs[pbs.index.year == y].sum() - Q[y]["q_mm"]), 1)
    falhas = {"A1": a1, "A2": {y: v for y, v in a2.items() if not (0.8 <= v <= 1.2)},
              "A3": {y: v for y, v in a3.items() if v[0] > v[1]},
              "A4": {y: v for y, v in a4.items() if not (cfg["a4"][0] <= v <= cfg["a4"][1])}}
    return {"A1_fora": a1, "A2": a2, "A3": a3, "A4": a4, "falhas": falhas}
