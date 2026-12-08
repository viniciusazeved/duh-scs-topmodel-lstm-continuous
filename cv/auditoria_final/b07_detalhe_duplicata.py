"""b07: detalhe da coluna duplicada da JG (02147059 x SIBH_C4-092) e efeito no volume."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py
import numpy as np
import pandas as pd
import comum as C

b = C.bacia_jg()
rede = C.le_rede(b.rede_final)
cols = list(rede.columns)
A_, B_ = "02147059", "SIBH_C4-092"
a = rede[A_]; s = rede[B_]
print("cobertura por ano (dias com valor):")
cob = pd.DataFrame({A_: a.notna().groupby(a.index.year).sum(), B_: s.notna().groupby(s.index.year).sum()})
m = a.notna() & s.notna()
cob["comuns"] = m.groupby(m.index.year).sum()
iguais = (np.round(a, 1) == np.round(s, 1)) & m
cob["iguais"] = iguais.groupby(iguais.index.year).sum()
print(cob.to_string())
dif = m & ~iguais
print("dias comuns com valor diferente:", int(dif.sum()))
if dif.any():
    print(pd.DataFrame({A_: a[dif], B_: s[dif]}).head(20).to_string())
print("primeiro e último dia comum:", a[m].index.min(), a[m].index.max())
print("soma nos dias comuns:", float(a[m].sum()), float(s[m].sum()))
print("dias de cada coluna fora da sobreposição, por ano:")
print(pd.DataFrame({A_ + "_so": (a.notna() & s.isna()).groupby(a.index.year).sum(),
                    B_ + "_so": (s.notna() & a.isna()).groupby(s.index.year).sum()}).to_string())
# metadados
meta = pd.read_parquet(C.NV / "jg_dados/chuva/v2c3/meta_rede_v2c_62776800.parquet")
print(meta[meta.codigo.isin([A_, B_])].T.to_string())
usib = pd.read_csv(C.NV / "jg_dados/chuva/degrau1/universo_sibh_62776800.csv", dtype=str)
print(usib[usib.prefixo.isin(["C4-092"])].T.to_string())
cand = usib[usib.nome.str.upper().str.contains("CAP", na=False) | usib.nome.str.upper().str.contains("BARRA", na=False)]
print("SIBH com 'CAP' ou 'BARRA' no nome:"); print(cand[["prefixo", "nome", "lat", "lon", "classe", "coluna", "casados", "d_ana_mais_prox_m", "ana_mais_prox", "status", "ultima_medicao_meta"]].to_string())
port = pd.read_parquet(Path(r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG\dados\inventario\inventario_SP_PR.parquet"))
print(port[port.codigo.astype(str) == A_][["codigo", "Estacao_Nome", "Codigo_Adicional", "Operadora_Sigla", "lat", "lon", "Data_Periodo_Pluviometro_Inicio", "Data_Periodo_Pluviometro_Fim", "Operando"]].T.to_string())
rest = json.loads(Path(r"<CABRA_H_ROOT>\data\raw\rest_inventario_por_uf\ana_rest_inventario_SP.json").read_text(encoding="utf-8"))
for r in rest:
    if str(r["codigoestacao"]).zfill(8) == A_:
        print({k: r[k] for k in ["Estacao_Nome", "Codigo_Adicional", "Operadora_Sigla", "Latitude", "Longitude", "Municipio_Nome", "Data_Periodo_Pluviometro_Inicio", "Data_Periodo_Pluviometro_Fim", "Operando"]})
# a série da ANA do 02147059 na etapa 3 e a do SIBH do C4-092 no degrau 1
ana = pd.read_parquet(C.NV / "jg_dados/chuva/postos/postos_series_62776800.parquet")
print("postos_series colunas:", ana.columns.tolist()[:10], ana.shape)
# efeito no volume: tirar uma das duas cópias nos dias comuns
pxy = C.xy(b, cols)
u = C.le_unidades(b)
W = C.pesos_idw(u, pxy)
R = rede.to_numpy(); ok = np.isfinite(R); Rv = np.where(ok, R, 0.0)
Atot = u.area.sum()


def vol(okm, Rvm):
    nm = Rvm @ W.T; dm = okm.astype(float) @ W.T
    with np.errstate(invalid="ignore", divide="ignore"):
        v = nm / dm
    v[okm.sum(1) < 3] = np.nan
    return v


v0 = vol(ok, Rv)
vb0 = (v0 * u.area[None, :]).sum(1) / Atot
out = {}
for tira in (A_, B_):
    j = cols.index(tira)
    ok2 = ok.copy(); Rv2 = Rv.copy()
    ok2[m.to_numpy(), j] = False; Rv2[m.to_numpy(), j] = 0.0
    v1 = vol(ok2, Rv2)
    vb1 = (v1 * u.area[None, :]).sum(1) / Atot
    d = pd.Series(vb1 - vb0, index=rede.index)
    tot = pd.Series(vb0, index=rede.index)
    ano = {}
    for y in sorted(set(rede.index[m].year)):
        k = rede.index.year == y
        ano[int(y)] = {"dif_mm": float(np.nansum(d[k])), "abs_dif_mm": float(np.nansum(np.abs(d[k]))),
                       "volume_ano_mm": float(np.nansum(tot[k])), "frac": float(np.nansum(d[k]) / np.nansum(tot[k])),
                       "frac_abs": float(np.nansum(np.abs(d[k])) / np.nansum(tot[k]))}
    du = (v1 - v0)[m.to_numpy()]
    # por unidade e ano
    vy = {}
    for y in sorted(set(rede.index[m].year)):
        k = (rede.index.year == y)
        km_ = k & m.to_numpy()
        tot_u = np.nansum(v0[k], axis=0)
        dif_u = np.nansum((v1 - v0)[km_], axis=0)
        vy[int(y)] = {"max_frac_unidade": float(np.nanmax(np.abs(dif_u) / tot_u)),
                      "unidade": u.cobacia[int(np.nanargmax(np.abs(dif_u) / tot_u))],
                      "max_abs_dia_unidade_mm": float(np.nanmax(np.abs((v1 - v0)[km_])))}
    out[tira] = {"ano": ano, "unidade": vy}
    print(f"tirando {tira} nos dias comuns:", json.dumps(ano, indent=0))
    print("   por unidade:", json.dumps(vy))
# peso das duas colunas na bacia nos dias comuns
zp = np.load(C.SAIDA / "pesos_bacia_JG.npz")
Wb = pd.DataFrame(zp["W"], index=rede.index, columns=cols)
pw = (Wb[A_] + Wb[B_])[m]
print("peso somado das duas na bacia nos dias comuns: média", float(pw.mean()), "máximo", float(pw.max()))
print("peso médio de cada uma:", float(Wb[A_][m].mean()), float(Wb[B_][m].mean()))
# distância entre elas e à bacia
d_ab = float(np.hypot(*(pxy[cols.index(A_)] - pxy[cols.index(B_)])))
print("distância entre as duas (km):", d_ab / 1000)
C.salva("b07_duplicata_JG.json", {"cobertura": cob.reset_index().to_dict("records"), "efeito": out,
                                   "peso_medio_somado": float(pw.mean()), "dist_km": d_ab / 1000,
                                   "dias_comuns": int(m.sum()), "dias_comuns_diferentes": int(dif.sum())})
