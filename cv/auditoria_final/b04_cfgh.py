"""b04: itens (c), (f), (g) e (h) na rede final das duas bacias."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from pyproj import Geod
import comum as C

GEOD = Geod(ellps="GRS80")
INV_REST = Path(r"<CABRA_H_ROOT>\data\raw\rest_inventario_por_uf")
INV_PORT = Path(r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG\dados\inventario\inventario_SP_PR.parquet")


def runs(mask: np.ndarray):
    """Início e fim (inclusive) das sequências True."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    ini = np.where(d == 1)[0]
    fim = np.where(d == -1)[0] - 1
    return list(zip(ini, fim))


def le_rest(ufs):
    regs = []
    for uf in ufs:
        d = json.loads((INV_REST / f"ana_rest_inventario_{uf}.json").read_text(encoding="utf-8"))
        regs.extend(d)
    df = pd.DataFrame(regs)
    df["codigo"] = df["codigoestacao"].astype(str).str.zfill(8)
    df["lat_rest"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["lon_rest"] = pd.to_numeric(df["Longitude"], errors="coerce")
    return df.drop_duplicates("codigo").set_index("codigo")


def km(lat1, lon1, lat2, lon2):
    _, _, d = GEOD.inv(lon1, lat1, lon2, lat2)
    return np.asarray(d) / 1000.0


out = {}
for b in (C.bacia_jg(), C.bacia_preto()):
    print("=" * 90)
    print(b.nome)
    rede = C.le_rede(b.rede_final)
    cols = list(rede.columns)
    pxy = C.xy(b, cols)
    u = C.le_unidades(b)
    uni = pd.read_csv(C.SAIDA / f"unidade_do_posto_{b.nome}.csv", dtype={"codigo": str, "unidade": str})
    iu = {c: u.cobacia.index(x) for c, x in zip(uni.codigo, uni.unidade)}
    z = np.load(C.SAIDA / f"somas_diarias_{b.nome}.npz")
    dias_s = pd.DatetimeIndex(z["dias"].astype("datetime64[D]").astype("datetime64[ns]"))
    Sv1 = pd.DataFrame(z["v1"], index=dias_s)
    Sim = pd.DataFrame(z["im"], index=dias_s)
    zp = np.load(C.SAIDA / f"pesos_bacia_{b.nome}.npz")
    Wb = pd.DataFrame(zp["W"], index=rede.index, columns=cols)
    anos = set(b.anos)
    usados = rede.index.year.isin(list(anos))
    R = rede.to_numpy()
    dist = np.hypot(pxy[:, None, 0] - pxy[None, :, 0], pxy[:, None, 1] - pxy[None, :, 1])
    w_pp = 1.0 / np.maximum(dist, 50.0) ** 2
    np.fill_diagonal(w_pp, 0.0)
    ok = np.isfinite(R)
    Rv = np.where(ok, R, 0.0)
    # IDW dos outros convencionais no ponto de cada posto (deixa um fora), por dia
    num = Rv @ w_pp.T
    den = ok.astype(float) @ w_pp.T
    n_out = ok.sum(1)[:, None] - ok.astype(int)
    with np.errstate(invalid="ignore", divide="ignore"):
        loo = num / den
    loo[n_out < 3] = np.nan
    LOO = pd.DataFrame(loo, index=rede.index, columns=cols)
    # volume diário da bacia (média por área da IDW nas unidades)
    Wu = C.pesos_idw(u, pxy)
    A = u.area.sum()

    def vol_bacia(okm, Rvm):
        nm = Rvm @ Wu.T
        dm = okm.astype(float) @ Wu.T
        with np.errstate(invalid="ignore", divide="ignore"):
            v = nm / dm
        v[okm.sum(1) < 3] = np.nan
        return (v * u.area[None, :]).sum(1) / A

    vb = pd.Series(vol_bacia(ok, Rv), index=rede.index)
    vb_ano = vb.groupby(vb.index.year).sum()

    # ---------------- item (c) ----------------
    lc = []
    for j, c in enumerate(cols):
        s = rede[c]
        v = s.to_numpy()
        # constante não nula por 7 dias ou mais
        same = np.zeros(len(v), bool)
        same[1:] = (v[1:] == v[:-1]) & (v[1:] > 0)
        # sequência de dias iguais: um run de 'same' de comprimento L dá L+1 dias
        for i0, i1 in runs(same):
            ini, fim = i0 - 1, i1
            L = fim - ini + 1
            if L >= 7:
                dd = rede.index[ini:fim + 1]
                if not any(y in anos for y in dd.year):
                    continue
                lc.append({"tipo": "constante_nao_nula", "codigo": c, "inicio": str(dd[0].date()), "fim": str(dd[-1].date()),
                           "dias": int(L), "valor": float(v[ini]), "anos": ",".join(str(y) for y in sorted(set(dd.year)))})
        # 60 dias seguidos de zero entre outubro e março
        estacao = rede.index.month.isin([10, 11, 12, 1, 2, 3])
        zero = (v == 0) & estacao
        for i0, i1 in runs(zero):
            L = i1 - i0 + 1
            dd = rede.index[i0:i1 + 1]
            if L >= 60 and any(y in anos for y in dd.year):
                lc.append({"tipo": "zero_60d_out_mar", "codigo": c, "inicio": str(dd[0].date()), "fim": str(dd[-1].date()),
                           "dias": int(L), "valor": 0.0, "anos": ",".join(str(y) for y in sorted(set(dd.year)))})
        # variante: zeros com lacunas NaN no meio (relato)
        sv = s[estacao & s.notna()]
        if len(sv):
            # agrupar por estação (out a mar), contar a maior sequência de zeros entre valores presentes
            est_id = np.where(sv.index.month >= 10, sv.index.year, sv.index.year - 1)
            for e in np.unique(est_id):
                x = sv[est_id == e]
                for i0, i1 in runs((x.to_numpy() == 0)):
                    L = i1 - i0 + 1
                    span = (x.index[i1] - x.index[i0]).days + 1
                    if L >= 60 and span > L and any(y in anos for y in x.index[i0:i1 + 1].year):
                        lc.append({"tipo": "zero_60_presentes_com_lacunas", "codigo": c, "inicio": str(x.index[i0].date()),
                                   "fim": str(x.index[i1].date()), "dias": int(L), "valor": 0.0,
                                   "anos": ",".join(str(y) for y in sorted(set(x.index[i0:i1 + 1].year))), "span_dias": int(span)})
    Cc = pd.DataFrame(lc)
    # contexto de cada achado: chuva dos outros (IDW deixa um fora), V1 e IMERG na unidade, efeito no volume da bacia
    ctx = []
    for _, r in Cc.iterrows() if len(Cc) else []:
        dd = pd.date_range(r.inicio, r.fim, freq="D")
        j = cols.index(r.codigo)
        o = iu[r.codigo]
        loo_sum = float(LOO.loc[dd, r.codigo].sum(skipna=True))
        loo_n = int(LOO.loc[dd, r.codigo].notna().sum())
        posto_sum = float(rede.loc[dd, r.codigo].sum(skipna=True))
        v1s = float(Sv1.reindex(dd)[o].sum(skipna=True))
        ims = float(Sim.reindex(dd)[o].sum(skipna=True))
        # efeito: volume da bacia sem o posto nesses dias
        ii = rede.index.get_indexer(dd)
        ok2 = ok[ii].copy(); Rv2 = Rv[ii].copy()
        ok2[:, j] = False; Rv2[:, j] = 0.0
        v_sem = vol_bacia(ok2, Rv2)
        v_com = vb.iloc[ii].to_numpy()
        dif = np.nansum(v_sem - v_com)
        anos_r = sorted(set(dd.year))
        frac = {int(y): float(np.nansum((v_sem - v_com)[dd.year == y]) / vb_ano.get(y, np.nan)) for y in anos_r}
        peso_med = float(Wb.loc[dd, r.codigo].mean(skipna=True))
        ctx.append({"soma_posto": posto_sum, "soma_outros_idw": loo_sum, "dias_com_ref": loo_n, "soma_v1_unidade": v1s,
                    "soma_imerg_unidade": ims, "peso_medio_bacia": peso_med, "efeito_bacia_mm_se_tirasse": float(dif),
                    "efeito_frac_volume_ano": json.dumps(frac)})
    if len(Cc):
        Cc = pd.concat([Cc.reset_index(drop=True), pd.DataFrame(ctx)], axis=1)
    C.salva(f"c_constantes_zeros_{b.nome}.csv", Cc)
    print("item (c):", len(Cc), "achados")
    if len(Cc):
        with pd.option_context("display.width", 300, "display.max_columns", 30):
            print(Cc.round(3).to_string())

    # ---------------- item (f) ----------------
    Ru = rede[usados]
    lf = []
    lfa = []
    lfl = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a = Ru[cols[i]].to_numpy(); bb = Ru[cols[j]].to_numpy()
            m = np.isfinite(a) & np.isfinite(bb)
            if m.sum() == 0:
                continue
            ar = np.round(a[m], 1); br = np.round(bb[m], 1)
            chuv = (ar > 0) | (br > 0)
            eq = (ar == br) & chuv
            nch = int(chuv.sum())
            fr = eq.sum() / nch if nch else np.nan
            lf.append({"a": cols[i], "b": cols[j], "dias_comuns": int(m.sum()), "dias_chuvosos": nch, "iguais": int(eq.sum()),
                       "frac_iguais": fr, "dist_km": dist[i, j] / 1000})
            # por ano
            yy = Ru.index.year.to_numpy()[m]
            for y in np.unique(yy):
                k = yy == y
                n2 = int(chuv[k].sum())
                if n2 >= 20:
                    f2 = eq[k].sum() / n2
                    if f2 >= 0.95:
                        lfa.append({"a": cols[i], "b": cols[j], "ano": int(y), "dias_chuvosos": n2, "frac_iguais": f2})
            # deslocamento de um dia (relato extra)
            for lag in (-1, 1):
                a2 = Ru[cols[i]].to_numpy(); b2 = Ru[cols[j]].shift(lag).to_numpy()
                m2 = np.isfinite(a2) & np.isfinite(b2)
                if m2.sum():
                    a3 = np.round(a2[m2], 1); b3 = np.round(b2[m2], 1)
                    ch3 = (a3 > 0) | (b3 > 0)
                    if ch3.sum() >= 20:
                        f3 = ((a3 == b3) & ch3).sum() / ch3.sum()
                        lfl.append({"a": cols[i], "b": cols[j], "lag": lag, "dias_chuvosos": int(ch3.sum()), "frac_iguais": f3})
    F = pd.DataFrame(lf).sort_values("frac_iguais", ascending=False)
    FA = pd.DataFrame(lfa)
    FL = pd.DataFrame(lfl).sort_values("frac_iguais", ascending=False)
    C.salva(f"f_pares_{b.nome}.csv", F)
    C.salva(f"f_pares_ano_{b.nome}.csv", FA)
    C.salva(f"f_pares_lag_{b.nome}.csv", FL)
    print("item (f): pares com 95% ou mais (período usado):", int((F.frac_iguais >= 0.95).sum()))
    print(F.head(5).round(3).to_string())
    print("  pares por ano com 95% ou mais (20+ dias chuvosos):", len(FA))
    if len(FA):
        print(FA.round(3).to_string())
    print("  maior fração com 1 dia de deslocamento:", FL.head(3).round(3).to_string())

    # ---------------- item (g) ----------------
    lg = []
    if b.nome == "JG":
        rest = le_rest(["SP"])
        port = pd.read_parquet(INV_PORT)
        port["codigo"] = port["codigo"].astype(str)
        port = port.drop_duplicates("codigo").set_index("codigo")
        fonte = pd.read_csv(C.NV / "jg_dados/chuva/v2c3/fonte_por_coluna_62776800.csv", dtype=str)
        usib = pd.read_csv(C.NV / "jg_dados/chuva/degrau1/universo_sibh_62776800.csv", dtype={"prefixo": str})
        usib = usib.drop_duplicates("prefixo").set_index("prefixo")
        for _, f in fonte.iterrows():
            c = f.coluna
            lat_u, lon_u = b.coords.loc[c, "lat"], b.coords.loc[c, "lon"]
            row = {"coluna": c, "fonte": f.fonte, "lat_usada": lat_u, "lon_usada": lon_u}
            if isinstance(f.prefixo_sibh, str) and f.prefixo_sibh in usib.index:
                s = usib.loc[f.prefixo_sibh]
                row["prefixo"] = f.prefixo_sibh
                row["km_usada_sibh"] = float(km(lat_u, lon_u, s.lat, s.lon))
            if c in port.index:
                row["km_usada_inv_portao"] = float(km(lat_u, lon_u, port.loc[c, "lat"], port.loc[c, "lon"]))
                row["cod_adic_portao"] = port.loc[c, "Codigo_Adicional"]
            if c in rest.index:
                row["km_usada_rest_cabrah"] = float(km(lat_u, lon_u, rest.loc[c, "lat_rest"], rest.loc[c, "lon_rest"]))
            if c.startswith("SIBH_"):
                pref = c.replace("SIBH_", "")
                cand = port[port["Codigo_Adicional"].astype(str).str.upper().str.rstrip("RMT") == pref]
                row["ana_mesmo_prefixo"] = ";".join(cand.index) if len(cand) else ""
                dd = km(np.full(len(port), lat_u), np.full(len(port), lon_u), port["lat"].to_numpy(), port["lon"].to_numpy())
                row["km_ana_mais_proxima"] = float(np.nanmin(dd))
                row["ana_mais_proxima"] = port.index[int(np.nanargmin(dd))]
            lg.append(row)
    else:
        rest = le_rest(["RJ", "MG", "SP"])
        tese = pd.read_parquet(Path(r"D:\Tese\experimentos\chuva_qc\dados_origem\postos_md\postos_meta.parquet"))
        tese["codigo"] = tese["codigo"].astype(str)
        tese = tese.drop_duplicates("codigo").set_index("codigo")
        for c in cols:
            lat_u, lon_u = b.coords.loc[c, "lat"], b.coords.loc[c, "lon"]
            row = {"coluna": c, "lat_usada": lat_u, "lon_usada": lon_u}
            if c in tese.index:
                row["km_usada_postos_meta_tese"] = float(km(lat_u, lon_u, tese.loc[c, "lat"], tese.loc[c, "lon"]))
            if c in rest.index:
                row["km_usada_rest_cabrah"] = float(km(lat_u, lon_u, rest.loc[c, "lat_rest"], rest.loc[c, "lon_rest"]))
                row["uf_rest"] = rest.loc[c, "UF_Estacao"]
            lg.append(row)
    G = pd.DataFrame(lg)
    C.salva(f"g_coordenadas_{b.nome}.csv", G)
    dcols = [x for x in G.columns if x.startswith("km_usada")]
    print("item (g): máximos por base:", {x: round(float(G[x].max()), 3) for x in dcols})
    acima = G[(G[dcols] > 5).any(axis=1)]
    print("  colunas com mais de 5 km:", len(acima))
    if len(acima):
        print(acima.to_string())
    print(G.sort_values(dcols[0], ascending=False).head(6).round(3).to_string())

    # ---------------- item (h) ----------------
    lh = []
    for c in cols:
        for y in sorted(anos):
            m = (rede.index.year == y) & rede[c].notna() & LOO[c].notna()
            n = int(m.sum())
            if n == 0:
                continue
            sp = float(rede.loc[m, c].sum()); sr = float(LOO.loc[m, c].sum())
            lh.append({"codigo": c, "ano": y, "dias": n, "soma_posto": sp, "soma_idw_vizinhos": sr,
                       "razao": sp / sr if sr > 0 else np.nan})
    Hh = pd.DataFrame(lh)
    C.salva(f"h_razao_anual_{b.nome}.csv", Hh)
    Hh2 = Hh[Hh.dias >= 200]
    print("item (h): posto-anos", len(Hh), "| com 200 dias ou mais", len(Hh2),
          "| razão fora de 0,5 a 2,0 (200+ dias):", int(((Hh2.razao < 0.5) | (Hh2.razao > 2.0)).sum()),
          "| fora de 0,7 a 1,4 (200+ dias):", int(((Hh2.razao < 0.7) | (Hh2.razao > 1.4)).sum()))
    print("  quantis da razão (200+ dias):", Hh2.razao.quantile([0, 0.05, 0.5, 0.95, 1]).round(3).to_dict())
    ext = Hh[(Hh.razao < 0.6) | (Hh.razao > 1.6)].sort_values("razao")
    print(ext.round(3).to_string())
    out[b.nome] = {"c": len(Cc), "f95": int((F.frac_iguais >= 0.95).sum()), "f_ano95": len(FA),
                   "g_acima_5km": len(acima), "h_n": len(Hh)}
C.salva("b04_resumo.json", out)
