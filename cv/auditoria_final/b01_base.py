"""b01: base da auditoria. Hashes, rede final x pre-C3, unidade do posto e reprodução do volume IDW."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import numpy as np
import pandas as pd
import comum as C

res = {}
for b in (C.bacia_jg(), C.bacia_preto()):
    r = {}
    print("=" * 90)
    print(b.nome)
    r["sha256_h5"] = C.sha256(b.h5)
    print("sha256 h5:", r["sha256_h5"])
    rede = C.le_rede(b.rede_final)
    pre = C.le_rede(b.rede_pre_c3)
    with h5py.File(b.h5, "r") as f:
        conv_attr = str(f.attrs["convencionais"]).split(",")
        ts = f["timestamps"][:]
        dias = f["dias_convencionais"][:]
        vol = f["convencional_ottobacia_mm_dia"][:].astype(np.float64)
        ncd = f["convencionais_no_dia"][:]
        c3attr = str(f.attrs["c3_retirados_codigo_dia_mm"])
    r["colunas_iguais_attr"] = list(rede.columns) == conv_attr
    print("colunas == attr convencionais:", r["colunas_iguais_attr"], len(rede.columns))
    # rede final x pre-C3
    assert list(pre.columns) == list(rede.columns) and pre.index.equals(rede.index)
    a = pre.to_numpy(); c = rede.to_numpy()
    dif = ~((a == c) | (np.isnan(a) & np.isnan(c)))
    pos = np.argwhere(dif)
    lst = []
    for i, j in pos:
        lst.append((rede.columns[j], str(rede.index[i].date()), a[i, j], c[i, j]))
    r["diferencas_pre_c3_final"] = lst
    print("diferenças rede pre-C3 x final:", lst)
    print("attr c3:", c3attr)
    # coordenadas
    falta = [cc for cc in rede.columns if cc not in b.coords.index]
    r["sem_coord"] = falta
    print("colunas sem coordenada:", falta)
    pxy = C.xy(b, rede.columns)
    u = C.le_unidades(b)
    uni = []
    for j, cc in enumerate(rede.columns):
        i, cont, dcen = C.unidade_do_posto(u, pxy[j])
        uni.append((cc, u.cobacia[i], cont, round(dcen, 1)))
    dfu = pd.DataFrame(uni, columns=["codigo", "unidade", "contem", "dist_centroide_m"])
    C.salva(f"unidade_do_posto_{b.nome}.csv", dfu)
    # dias convencionais do h5
    print("dias_convencionais[0:3]:", dias[:3], dias[-3:])
    # reprodução do volume IDW (rede final)
    if dias.max() > 1e12:
        dd = pd.to_datetime(dias, unit="ns")
    elif dias.max() > 1e8:
        dd = pd.to_datetime(dias, unit="s")
    else:
        dd = pd.to_datetime(dias, unit="D")
    dd = pd.DatetimeIndex(dd).normalize()
    print("dias h5:", dd[0], dd[-1], len(dd))
    W = C.pesos_idw(u, pxy)  # (nu, np)
    R = rede.reindex(dd).to_numpy()
    ok = np.isfinite(R)
    n_ok = ok.sum(1)
    Rv = np.where(ok, R, 0.0)
    num = Rv @ W.T          # (nd, nu)
    den = ok.astype(float) @ W.T
    meu = num / den
    meu[n_ok < 3, :] = np.nan
    diffv = np.abs(meu - vol)
    nan_igual = np.array_equal(np.isnan(meu), np.isnan(vol))
    r["volume_idw_maxdif"] = float(np.nanmax(diffv))
    r["volume_idw_nan_igual"] = bool(nan_igual)
    r["convencionais_no_dia_igual"] = bool(np.array_equal(n_ok, ncd))
    print("volume IDW: max |dif| =", r["volume_idw_maxdif"], "NaN iguais:", nan_igual,
          "contagem igual:", r["convencionais_no_dia_igual"])
    if not nan_igual:
        m1 = np.isnan(meu) & ~np.isnan(vol); m2 = ~np.isnan(meu) & np.isnan(vol)
        print("  NaN só meu:", m1.sum(), "NaN só h5:", m2.sum())
    if not r["convencionais_no_dia_igual"]:
        k = np.where(n_ok != ncd)[0]
        print("  dias com contagem diferente:", len(k), [(str(dd[i].date()), n_ok[i], ncd[i]) for i in k[:10]])
    res[b.nome] = r
C.salva("b01_base.json", res)
