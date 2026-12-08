"""b03: itens (a) e (b). Valores diários acima de 100 mm que restam e horas da V2 acima de 100 mm/h.
Também refaz a C3 na rede antes da C3, de forma independente, e compara com a lista do projeto."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import numpy as np
import pandas as pd
import comum as C

resumo = {}


def avalia(rede: pd.DataFrame, b, pxy, iu, Sv1, Sim, anos=None, limiar=100.0):
    cols = list(rede.columns)
    R = rede.to_numpy()
    dist = np.hypot(pxy[:, None, 0] - pxy[None, :, 0], pxy[:, None, 1] - pxy[None, :, 1])
    linhas = []
    idx = rede.index
    pos = {d: i for i, d in enumerate(idx)}
    for i, j in np.argwhere(np.nan_to_num(R, nan=-1) > limiar):
        D = idx[i]
        if anos is not None and D.year not in anos:
            continue
        s = cols[j]
        V = R[i, j]
        com = [q for q in range(len(cols)) if q != j and np.isfinite(R[i, q])]
        ordem = sorted(com, key=lambda q: (dist[j, q], cols[q]))[:3]
        row = {"codigo": s, "dia": str(D.date()), "ano": D.year, "V": V, "postos_com_valor_no_dia": int(np.isfinite(R[i]).sum())}
        cond_a = len(ordem) == 3
        maxviz = []
        for n, q in enumerate(ordem, 1):
            vals = []
            for dd in (-1, 0, 1):
                ii = pos.get(D + pd.Timedelta(days=dd))
                vals.append(R[ii, q] if ii is not None else np.nan)
            mx = np.nanmax(vals) if np.isfinite(vals).any() else np.nan
            row[f"viz{n}"] = cols[q]
            row[f"viz{n}_km"] = round(dist[j, q] / 1000, 2)
            row[f"viz{n}_D-1"], row[f"viz{n}_D"], row[f"viz{n}_D+1"] = vals
            row[f"viz{n}_max_V"] = mx / V
            maxviz.append(mx / V)
            if not (mx < 0.20 * V):
                cond_a = False
        row["maior_viz_V"] = max(maxviz) if maxviz else np.nan
        row["cond_a"] = cond_a
        o = iu[s]
        row["unidade"] = b_unid[o]
        for nome, S in (("v1", Sv1), ("im", Sim)):
            vals = [S.at[D + pd.Timedelta(days=dd), o] if (D + pd.Timedelta(days=dd)) in S.index else np.nan for dd in (-1, 0, 1)]
            row[f"{nome}_D-1"], row[f"{nome}_D"], row[f"{nome}_D+1"] = vals
            okD = np.isfinite(vals[1])
            mx = np.nanmax(vals) if np.isfinite(vals).any() else np.nan
            row[f"{nome}_max_V"] = mx / V
            row[f"cond_{'b' if nome == 'v1' else 'c'}"] = bool(okD and mx < V / 3)
        row["sai_pela_C3"] = bool(row["cond_a"] and row["cond_b"] and row["cond_c"])
        falhas = [x for x, ok in (("a", row["cond_a"]), ("b", row["cond_b"]), ("c", row["cond_c"])) if not ok]
        row["falha_em"] = "".join(falhas)
        linhas.append(row)
    return pd.DataFrame(linhas)


for b in (C.bacia_jg(), C.bacia_preto()):
    print("=" * 90)
    print(b.nome)
    rede = C.le_rede(b.rede_final)
    pre = C.le_rede(b.rede_pre_c3)
    cols = list(rede.columns)
    pxy = C.xy(b, cols)
    u = C.le_unidades(b)
    b_unid = u.cobacia
    uni = pd.read_csv(C.SAIDA / f"unidade_do_posto_{b.nome}.csv", dtype={"codigo": str, "unidade": str})
    iu = {c: u.cobacia.index(x) for c, x in zip(uni.codigo, uni.unidade)}
    z = np.load(C.SAIDA / f"somas_diarias_{b.nome}.npz")
    dias = pd.DatetimeIndex(z["dias"].astype("datetime64[D]").astype("datetime64[ns]"))
    Sv1 = pd.DataFrame(z["v1"], index=dias)
    Sim = pd.DataFrame(z["im"], index=dias)
    # C3 refeita na rede antes da C3, todos os dias
    c3 = avalia(pre, b, pxy, iu, Sv1, Sim)
    C.salva(f"c3_refeita_{b.nome}.csv", c3)
    sai = c3[c3.sai_pela_C3]
    print("C3 refeita: candidatos", len(c3), "saem", len(sai))
    print(sai[["codigo", "dia", "V", "maior_viz_V", "v1_max_V", "im_max_V"]].round(3).to_string())
    proj = pd.read_csv(C.NV / ("jg_dados/chuva/v2c3/c3_candidatos.csv" if b.nome == "JG" else "preto_dados/chuva_v2c/c3_candidatos_58585000.csv"),
                       dtype={"codigo": str})
    pc = set(zip(proj.codigo, proj.dia))
    mc = set(zip(c3.codigo, c3.dia))
    print("candidatos iguais ao projeto:", pc == mc, "| só meu:", sorted(mc - pc), "| só projeto:", sorted(pc - mc))
    ps = set(zip(proj[proj.sai.astype(str) == "True"].codigo, proj[proj.sai.astype(str) == "True"].dia))
    print("retirados iguais ao projeto:", ps == set(zip(sai.codigo, sai.dia)))
    # item (a): valores > 100 mm que restam na rede final, anos usados
    a = avalia(rede, b, pxy, iu, Sv1, Sim, anos=set(b.anos))
    C.salva(f"a_valores_acima_100_{b.nome}.csv", a)
    print("item (a): valores > 100 mm na rede final, anos", b.anos[0], "a", b.anos[-1], ":", len(a))
    print("  por ano:", a.groupby("ano").size().to_dict())
    print("  falha em (contagem):", a.falha_em.value_counts().to_dict())
    print("  algum satisfaz as três condições na rede final?", int(a.sai_pela_C3.sum()))
    # sem 3 vizinhos ou sem dia D válido
    semviz = a[a.viz3.isna()] if "viz3" in a else a.iloc[0:0]
    print("  sem 3 vizinhos:", len(semviz), "| V1 dia D inválido:", int(a["v1_D"].isna().sum()), "| IMERG dia D inválido:", int(a["im_D"].isna().sum()))
    # valores apoiados só pelos vizinhos (V1 e IMERG abaixo de V/3)
    so_viz = a[(a.v1_max_V < 1 / 3) & (a.im_max_V < 1 / 3)]
    print("  V1 e IMERG abaixo de V/3 (fica só pelos vizinhos):", len(so_viz))
    print(so_viz[["codigo", "dia", "V", "maior_viz_V", "v1_max_V", "im_max_V"]].round(3).to_string())
    # comparar a(rede final) com a(c3 refeita, sem os retirados) nas mesmas chaves
    k = c3[~c3.sai_pela_C3 & c3.ano.isin(b.anos)][["codigo", "dia", "maior_viz_V", "falha_em"]]
    m = a.merge(k, on=["codigo", "dia"], how="outer", suffixes=("", "_preC3"), indicator=True)
    print("  chaves (a) x candidatos que ficam:", m["_merge"].value_counts().to_dict())
    mm = m[(m["_merge"] == "both") & ((m.maior_viz_V - m.maior_viz_V_preC3).abs() > 1e-12)]
    if len(mm):
        print("  vizinhos mudam com a C3 em:", mm[["codigo", "dia", "maior_viz_V", "maior_viz_V_preC3"]].to_string())
    # item (b): horas da V2 acima de 100 mm/h
    with h5py.File(b.h5, "r") as f:
        ts = f["timestamps"][:]
        P = f["precipitation"][:]
        v1h = f["precipitation_v1"][:]
        pad = f["padrao_v2"][:]
        vol = f["convencional_ottobacia_mm_dia"][:]
        dconv = pd.to_datetime(f["dias_convencionais"][:], unit="s")
    with h5py.File(b.forcantes, "r") as f:
        imh = f["imerg"][:]
    dch = C.dia_conv_de_hora(ts)
    dpos = {d: i for i, d in enumerate(dconv)}
    W = C.pesos_idw(u, pxy)
    lh = []
    for t, o in np.argwhere(np.nan_to_num(P, nan=0) > 100.0):
        D = pd.Timestamp(np.datetime64(int(dch[t]), "D"))
        di = dpos[D]
        horas = np.where(dch == dch[t])[0]
        v1d = float(np.nansum(v1h[horas, o]))
        imd = float(np.nansum(imh[horas, o]))
        ok = np.isfinite(rede.loc[D].to_numpy()) if D in rede.index else np.zeros(len(cols), bool)
        w = W[o] * ok
        w = w / w.sum()
        top = np.argsort(-w)[:3]
        lh.append({"hora_utc": str(pd.to_datetime(ts[t], unit="s")), "dia_conv": str(D.date()), "unidade": u.cobacia[o],
                   "mm_h": float(P[t, o]), "padrao": int(pad[di, o]), "volume_dia": float(vol[di, o]), "v1_dia": v1d,
                   "f": float(vol[di, o]) / v1d if v1d > 0 else np.inf, "imerg_dia": imd,
                   "imerg_hora": float(imh[t, o]), "frac_imerg_hora": float(imh[t, o]) / imd if imd > 0 else np.nan,
                   "postos_top3": "; ".join(f"{cols[q]} w={w[q]:.3f} v={rede.at[D, cols[q]]:.1f}" for q in top)})
    H = pd.DataFrame(lh)
    C.salva(f"b_horas_acima_100_{b.nome}.csv", H)
    print("item (b): horas-unidade acima de 100 mm/h:", len(H), "| máximo da grade:", float(np.nanmax(P)))
    if len(H):
        with pd.option_context("display.width", 300, "display.max_colwidth", 200):
            print(H.to_string())
    # maior hora por ano (hora local)
    loc_ano = pd.to_datetime(ts - 3 * 3600, unit="s").year
    mx = {int(y): float(np.nanmax(P[loc_ano == y])) for y in sorted(set(loc_ano))}
    print("maior hora por ano local:", {k: round(v, 1) for k, v in mx.items()})
    # parcela do volume do dia que vem de valores > 100 mm (relato do efeito)
    resumo[b.nome] = {"c3_candidatos": len(c3), "c3_saem": len(sai), "a_n": len(a), "b_n": len(H),
                      "maior_hora_ano_local": mx}
C.salva("b03_resumo.json", resumo)
