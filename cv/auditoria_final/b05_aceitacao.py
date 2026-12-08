"""b05: item (e). A1 a A4 recalculados com os limites de cada bacia (código próprio)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import numpy as np
import pandas as pd
import comum as C

PORT_H = Path(r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG\dados\derivados\horario.parquet")
CSV_P = Path(r"D:\TTD_SCS_LSTM\data\raw\vazao\58585000-MANUEL DUARTE.csv")

CFG = {
    "JG": dict(meses=("2016-01", "2023-12"), anos=list(range(2016, 2024)), a3_anos=list(range(2016, 2024)),
               a4_anos=list(range(2017, 2024)), a4=(672.0, 1165.0), a2_ultimo_mes={}),
    "Preto": dict(meses=("2021-01", "2025-11"), anos=list(range(2021, 2026)), a3_anos=[2024],
                  a4_anos=list(range(2021, 2026)), a4=(750.0, 1300.0), a2_ultimo_mes={2025: 11}),
}


def mensal_local(ts, serie):
    t = pd.to_datetime(ts, unit="s") - pd.Timedelta(hours=3)
    s = pd.Series(serie, index=t)
    return s.groupby(s.index.to_period("M")).sum(min_count=1)


def vazao_jg():
    q = pd.read_parquet(PORT_H)
    q = q[q.codigo.astype(str) == "62776800"].copy()
    q = q.sort_values("hora")
    q = q[(q.vazao_m3s > 0) & q.vazao_m3s.notna()]
    q = q[~((q.cota_cm < 80) | (q.cota_cm > 400))]
    loc = q.hora.dt.tz_convert(None) - pd.Timedelta(hours=3)
    defeito = (loc >= pd.Timestamp("2017-03-12 23:00")) & (loc <= pd.Timestamp("2017-04-05 11:00"))
    q = q[~defeito.to_numpy()]
    # trechos de vazão constante de 168 h ou mais (horas consecutivas da série)
    v = q.vazao_m3s.to_numpy()
    h = q.hora.to_numpy()
    grupo = np.zeros(len(v), int)
    g = 0
    for i in range(1, len(v)):
        if not (v[i] == v[i - 1] and (h[i] - h[i - 1]) == np.timedelta64(1, "h")):
            g += 1
        grupo[i] = g
    tam = pd.Series(grupo).map(pd.Series(grupo).value_counts())
    q = q[(tam < 168).to_numpy()]
    return pd.Series(q.vazao_m3s.to_numpy(), index=q.hora.dt.tz_convert(None))


def vazao_preto():
    df = pd.read_csv(CSV_P, sep=";", encoding="latin-1", dtype=str)
    cols = list(df.columns)
    cq = [c for c in cols if c.lower().startswith("vaz")][0]
    t = pd.to_datetime(df["Data"].str.strip() + " " + df["Hora"].str.strip(), format="%d/%m/%Y %H:%M:%S", errors="coerce")
    v = pd.to_numeric(df[cq].astype(str).str.strip().str.replace(",", "."), errors="coerce")
    s = pd.Series(v.to_numpy(), index=t + pd.Timedelta(hours=3))
    s = s[np.isfinite(s.to_numpy()) & s.index.notna()]
    return s.groupby(s.index.floor("h")).mean()


def q_anual(qh: pd.Series, area_km2: float, anos):
    loc = qh.index - pd.Timedelta(hours=3)
    out = {}
    for y in anos:
        m = loc.year == y
        horas = (pd.Timestamp(f"{y + 1}-01-01") - pd.Timestamp(f"{y}-01-01")) / pd.Timedelta(hours=1)
        n = int(m.sum())
        qm = float(qh[m].mean()) if n else np.nan
        out[y] = {"horas": int(horas), "validas": n, "cob": n / horas,
                  "q_mm": qm * horas * 3600 / (area_km2 * 1e6) * 1000 if n else np.nan}
    return out


resumo = {}
for b in (C.bacia_jg(), C.bacia_preto()):
    print("=" * 90)
    print(b.nome)
    cfg = CFG[b.nome]
    u = C.le_unidades(b)
    a = u.area / u.area.sum()
    with h5py.File(b.h5, "r") as f:
        ts = f["timestamps"][:]
        P = f["precipitation"][:].astype(np.float64)
    with h5py.File(b.forcantes, "r") as f:
        im = f["imerg"][:].astype(np.float64)
    pb = np.nansum(P * a[None, :], axis=1)
    pb[np.isnan(P).all(axis=1)] = np.nan
    imb = (im * a[None, :]).sum(1)
    V2m = mensal_local(ts, pb)
    IMm = mensal_local(ts, imb)
    nm = b.codigo
    pasta = C.NV / ("jg_dados/chuva/grades" if b.nome == "JG" else "preto_dados/chuva/grades")
    ch = pd.read_csv(pasta / f"chirps_diario_{nm}.csv", index_col=0, parse_dates=True)["p_mm"]
    er = pd.read_csv(pasta / f"era5land_diario_utc_{nm}.csv", index_col=0, parse_dates=True)["p_mm"]
    ms = pd.read_parquet(pasta / f"mswep_horario_bacia_{nm}.parquet")
    CHm = ch.groupby(ch.index.to_period("M")).sum(min_count=1)
    ERm = er.groupby(er.index.to_period("M")).sum(min_count=1)
    mts = (ms.hora.dt.tz_convert(None) - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    MSm = mensal_local(mts.to_numpy(), ms.p_mm_h.to_numpy())
    G = pd.DataFrame({"chirps": CHm, "imerg": IMm, "era5land": ERm, "mswep": MSm})
    G.loc[G.index < pd.Period("2021-01", "M"), "mswep"] = np.nan
    G["v2"] = V2m
    G["mediana"] = G[["chirps", "imerg", "era5land", "mswep"]].median(axis=1, skipna=True)
    G["n_grades"] = G[["chirps", "imerg", "era5land", "mswep"]].notna().sum(axis=1)
    G["razao"] = G.v2 / G.mediana
    p0, p1 = pd.Period(cfg["meses"][0], "M"), pd.Period(cfg["meses"][1], "M")
    Gd = G[(G.index >= p0) & (G.index <= p1)]
    a1 = Gd[(Gd.mediana >= 20)]
    a1_f = a1[(a1.razao < 0.5) | (a1.razao > 2.0)]
    print(f"A1: {len(a1)} meses avaliados, razão de {a1.razao.min():.3f} a {a1.razao.max():.3f}; fora: ",
          {str(k): round(v, 3) for k, v in a1_f.razao.items()})
    # A2
    l2 = []
    for y in cfg["anos"] + ([2024, 2025] if b.nome == "JG" else [2020]):
        um = cfg["a2_ultimo_mes"].get(y, 12)
        sel = G[(G.index.year == y) & (G.index.month <= um)]
        if len(sel) == 0:
            continue
        tot = sel[["chirps", "imerg", "era5land", "mswep"]].sum(min_count=1)
        if y < 2021:
            tot["mswep"] = np.nan
        med = float(np.nanmedian(tot.to_numpy(dtype=float)))
        v = float(sel.v2.sum())
        l2.append({"ano": y, "v2": v, "mediana_grades": med, "razao": v / med, "decisivo": y in cfg["anos"],
                   **{f"tot_{k}": float(tot[k]) for k in tot.index}})
    A2 = pd.DataFrame(l2)
    A2["passa"] = (A2.razao >= 0.8) & (A2.razao <= 1.2)
    print("A2:"); print(A2[["ano", "v2", "mediana_grades", "razao", "passa", "decisivo"]].round(3).to_string())
    # A3
    l3 = []
    for y in sorted(set(G.index.year)):
        sel = G[(G.index.year == y) & (G.index.month >= 6) & (G.index.month <= 9)]
        if len(sel) < 4:
            continue
        tot = sel[["chirps", "imerg", "era5land", "mswep"]].sum(min_count=1)
        if y < 2021:
            tot["mswep"] = np.nan
        mx = float(np.nanmax(tot.to_numpy(dtype=float)))
        v = float(sel.v2.sum())
        l3.append({"ano": y, "v2_jun_set": v, "maior_grade": mx, "limite": 1.3 * mx, "grade_max": tot.idxmax(),
                   "passa": v <= 1.3 * mx, "decisivo": y in cfg["a3_anos"]})
    A3 = pd.DataFrame(l3)
    print("A3:"); print(A3.round(1).to_string())
    # A4
    qh = vazao_jg() if b.nome == "JG" else vazao_preto()
    qa = q_anual(qh, u.area.sum(), sorted(set(cfg["a4_anos"]) | {min(cfg["a4_anos"]) - 1}))
    l4 = []
    pbs = pd.Series(pb, index=pd.to_datetime(ts, unit="s") - pd.Timedelta(hours=3))
    for y, d in qa.items():
        P_ano = float(pbs[pbs.index.year == y].sum())
        l4.append({"ano": y, "P": P_ano, **d, "P_menos_Q": P_ano - d["q_mm"], "testado": (d["cob"] >= 0.95) and y in cfg["a4_anos"]})
    A4 = pd.DataFrame(l4)
    lo, hi = cfg["a4"]
    A4["passa"] = np.where(A4.testado, (A4.P_menos_Q >= lo) & (A4.P_menos_Q <= hi), np.nan)
    print("A4:"); print(A4.round(3).to_string())
    C.salva(f"e_mensal_{b.nome}.csv", G.reset_index().rename(columns={"index": "mes"}).astype({"mes": str}))
    C.salva(f"e_A2_{b.nome}.csv", A2); C.salva(f"e_A3_{b.nome}.csv", A3); C.salva(f"e_A4_{b.nome}.csv", A4)
    # comparação com os CSV do projeto
    if b.nome == "JG":
        pm = pd.read_csv(C.NV / "jg_dados/chuva/v2c3/aceitacao_mensal_v2c3_62776800.csv")
        pa = pd.read_csv(C.NV / "jg_dados/chuva/v2c3/aceitacao_anual_v2c3_62776800.csv")
        pj = pd.read_csv(C.NV / "jg_dados/chuva/v2c3/aceitacao_jun_set_v2c3_62776800.csv")
        qv = pd.read_csv(C.NV / "jg_dados/chuva/vazao_anual_62776800.csv")
    else:
        pm = pd.read_csv(C.NV / "preto_dados/chuva_v2c/aceitacao_mensal_v2c_58585000.csv")
        pa = pd.read_csv(C.NV / "preto_dados/chuva_v2c/aceitacao_anual_v2c_58585000.csv")
        pj = pd.read_csv(C.NV / "preto_dados/chuva_v2c/aceitacao_jun_set_v2c_58585000.csv")
        qv = pd.read_csv(C.NV / "preto_dados/chuva_v2c/vazao_anual_v2c_58585000.csv")
    print("projeto mensal, colunas:", pm.columns.tolist()[:12])
    print(pm.head(3).to_string())
    print("projeto anual:"); print(pa.to_string())
    print("projeto jun-set:"); print(pj.to_string())
    print("projeto vazão:"); print(qv.to_string())
    resumo[b.nome] = {"A1_fora": {str(k): float(v) for k, v in a1_f.razao.items()},
                      "A2": A2[["ano", "razao", "passa"]].to_dict("records"),
                      "A3": A3[["ano", "v2_jun_set", "limite", "passa", "decisivo"]].to_dict("records"),
                      "A4": A4[["ano", "P_menos_Q", "cob", "testado", "passa"]].to_dict("records")}
C.salva("b05_resumo.json", resumo)
