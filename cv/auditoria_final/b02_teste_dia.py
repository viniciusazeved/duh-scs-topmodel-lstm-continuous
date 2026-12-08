"""b02: item (d). Teste do dia (V1 e IMERG) na rede final, classes e pesos por ano, sustentação (0,102)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import numpy as np
import pandas as pd
import comum as C

LIM = 0.102
saida_resumo = {}
for b in (C.bacia_jg(), C.bacia_preto()):
    print("=" * 90)
    print(b.nome)
    rede = C.le_rede(b.rede_final)
    cols = list(rede.columns)
    pxy = C.xy(b, cols)
    u = C.le_unidades(b)
    uni = pd.read_csv(C.SAIDA / f"unidade_do_posto_{b.nome}.csv", dtype={"codigo": str, "unidade": str})
    iu = {c: u.cobacia.index(x) for c, x in zip(uni.codigo, uni.unidade)}
    with h5py.File(b.h5, "r") as f:
        ts = f["timestamps"][:]
        v1 = f["precipitation_v1"][:].astype(np.float64)
    with h5py.File(b.forcantes, "r") as f:
        ts_f = f["timestamps"][:]
        im = f["imerg"][:].astype(np.float64)
        cob_f = [c.decode() if isinstance(c, bytes) else str(c) for c in f["cobacia"][:]]
    assert np.array_equal(ts, ts_f) and cob_f == u.cobacia
    dias_v1, S_v1, _ = C.soma_diaria(ts, v1)
    dias_im, S_im, _ = C.soma_diaria(ts, im)
    assert dias_v1.equals(dias_im)
    full = pd.date_range(rede.index.min() - pd.Timedelta(days=2), rede.index.max() + pd.Timedelta(days=2), freq="D")
    Sv1 = pd.DataFrame(S_v1, index=dias_v1).reindex(full)
    Sim = pd.DataFrame(S_im, index=dias_im).reindex(full)
    # guarda somas diárias para outros scripts
    np.savez_compressed(C.SAIDA / f"somas_diarias_{b.nome}.npz", dias=full.values.astype("datetime64[D]").astype(np.int64),
                        v1=Sv1.to_numpy(), im=Sim.to_numpy(), cob=np.array(u.cobacia))
    linhas = []
    anos_rede = sorted(set(rede.index.year))
    for j, c in enumerate(cols):
        o = iu[c]
        g = rede[c]
        for Y in anos_rede:
            gy = g[g.index.year == Y].dropna()
            row = {"codigo": c, "ano": Y, "unidade": u.cobacia[o], "dias_conv": int(gy.size)}
            for nome, S in (("v1", Sv1), ("im", Sim)):
                r = {}; n = {}
                for k in (-1, 0, 1):
                    ref = S.reindex(gy.index - pd.Timedelta(days=k))[o].to_numpy()
                    m = np.isfinite(ref)
                    n[k] = int(m.sum())
                    r[k] = C.pearson(gy.to_numpy()[m], ref[m]) if n[k] >= 2 else np.nan
                cl, kk = C.classifica(r, n)
                for k in (-1, 0, 1):
                    row[f"n_{k:+d}_{nome}"] = n[k]
                    row[f"r_{k:+d}_{nome}"] = r[k]
                row[f"classe_{nome}"] = cl
                row[f"k_{nome}"] = kk
                lado = max(r[-1], r[1]) if all(np.isfinite([r[-1], r[1]])) else np.nan
                row[f"margem_{nome}"] = lado - r[0] if np.isfinite(lado) and np.isfinite(r[0]) else np.nan
            linhas.append(row)
    T = pd.DataFrame(linhas)
    C.salva(f"d_teste_dia_posto_ano_{b.nome}.csv", T)
    # pesos IDW na bacia
    W = C.pesos_idw(u, pxy)  # nu x np
    R = rede.to_numpy()
    ok = np.isfinite(R).astype(float)
    nok = ok.sum(1)
    den = ok @ W.T  # nd x nu
    with np.errstate(invalid="ignore", divide="ignore"):
        A = u.area.sum()
        Wb = ok * ((u.area[None, :] / den) @ W) / A  # nd x np
    Wb[nok < 3, :] = np.nan
    Wdf = pd.DataFrame(Wb, index=rede.index, columns=cols)
    np.savez_compressed(C.SAIDA / f"pesos_bacia_{b.nome}.npz", dias=rede.index.values.astype("datetime64[D]").astype(np.int64),
                        W=Wb, cols=np.array(cols))
    res = []
    for Y in b.anos:
        Wy = Wdf[Wdf.index.year == Y].dropna(how="all")
        nd = len(Wy)
        Ty = T[T.ano == Y].set_index("codigo")
        for nome in ("v1", "im"):
            lin = {"ano": Y, "teste": nome, "dias_com_3": nd}
            for cl in ("alinhado", "deslocado", "indefinido", "sem teste"):
                ps = [c for c in cols if Ty.loc[c, f"classe_{nome}"] == cl]
                lin[f"n_{cl}"] = len(ps)
                lin[f"peso_{cl}"] = float(Wy[ps].sum(axis=1).mean()) if ps else 0.0
                lin[f"postos_{cl}"] = ";".join(ps) if cl != "alinhado" else ""
            lin["nao_alinhado"] = 1.0 - lin["peso_alinhado"]
            lin["soma_pesos"] = lin["peso_alinhado"] + lin["peso_deslocado"] + lin["peso_indefinido"] + lin["peso_sem teste"]
            lin["passa_limite"] = bool(lin["nao_alinhado"] > LIM) if nome == "v1" else None
            res.append(lin)
    Rr = pd.DataFrame(res)
    C.salva(f"d_teste_dia_por_ano_{b.nome}.csv", Rr)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(Rr[["ano", "teste", "dias_com_3", "n_alinhado", "n_deslocado", "n_indefinido", "n_sem teste",
                  "peso_alinhado", "peso_deslocado", "peso_indefinido", "peso_sem teste", "nao_alinhado", "passa_limite"]].round(4).to_string())
    # deslocados em pelo menos um teste nos anos usados
    Tu = T[T.ano.isin(b.anos)]
    desl = Tu[(Tu.classe_v1 == "deslocado") | (Tu.classe_im == "deslocado")]
    print("deslocados em pelo menos um teste:")
    print(desl[["codigo", "ano", "r_-1_v1", "r_+0_v1", "r_+1_v1", "classe_v1", "r_-1_im", "r_+0_im", "r_+1_im", "classe_im"]].round(3).to_string())
    # comparação com o CSV do projeto
    if b.nome == "JG":
        proj = pd.read_csv(C.NV / "jg_dados/chuva/v2c3/teste_dia_rede_final.csv", dtype={"codigo": str, "ottobacia": str})
    else:
        proj = pd.read_csv(C.NV / "preto_dados/chuva_v2c/teste_dia_rede_final_58585000.csv", dtype={"codigo": str, "ottobacia": str})
    M = T.merge(proj, on=["codigo", "ano"], how="outer", suffixes=("", "_p"), indicator=True)
    print("merge:", M["_merge"].value_counts().to_dict())
    Mb = M[M["_merge"] == "both"]
    dif_cl = Mb[(Mb.classe_v1 != Mb["classe_v1_p"]) | (Mb.classe_im != Mb["classe_im_p"])]
    print("posto-anos com classe diferente do projeto:", len(dif_cl))
    if len(dif_cl):
        print(dif_cl[["codigo", "ano", "classe_v1", "classe_v1_p", "classe_im", "classe_im_p"]].to_string())
    maxr = 0.0
    for nome, sp in (("v1", "v1"), ("im", "im")):
        for k, kp in ((-1, "k-1"), (0, "k+0"), (1, "k+1")):
            a = Mb[f"r_{k:+d}_{nome}"].to_numpy(float); p = Mb[f"r_{kp}_{sp}"].to_numpy(float)
            m = np.isfinite(a) & np.isfinite(p)
            maxr = max(maxr, float(np.max(np.abs(a[m] - p[m]))) if m.any() else 0.0)
            nn = (Mb[f"n_{k:+d}_{nome}"].to_numpy() != Mb[f"n_{kp}_{sp}"].to_numpy()).sum()
            if nn:
                print(f"  n diferente em {nome} k={k}: {nn}")
    print("max |r - r_proj| =", maxr)
    unid_dif = Mb[Mb.unidade != Mb.ottobacia]
    print("unidade diferente da do projeto:", unid_dif[["codigo", "unidade", "ottobacia"]].drop_duplicates().to_string() if len(unid_dif) else 0)
    saida_resumo[b.nome] = {"classe_diferente": int(len(dif_cl)), "max_dif_r": maxr,
                            "unidade_diferente": int(len(unid_dif))}
C.salva("b02_resumo.json", saida_resumo)
