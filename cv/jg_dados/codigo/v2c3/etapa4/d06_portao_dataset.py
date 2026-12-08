"""d06: portão do dataset da JG (critério 3.5 de CRITERIOS_ETAPA4.md) e comparação de chaves e tipos com o Preto.

a) grade; b) igualdade bit a bit com os insumos; c) vazão em exatamente um split por fold; d) regra dos anos;
e) NaN da chuva e da ETP; f) janelas válidas para lookback de 240, 720, 1.440 e 2.160 h (horizonte 1).
Saída: ../dataset/relatorio_d06_portao.json.

Cópia para a V2c (critério 8.1 do chuva/v2c/CRITERIOS_V2C.md): --chuva e --saida viram parâmetros (o h5 base, os folds
e o relatório ficam em --saida); a vazão e a máscara de pulsos seguem lidas da pasta da etapa 4; --log dá o sufixo do log.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dataset_lib as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--convencao", default="utc", choices=["utc", "p1_literal"])
ap.add_argument("--chuva", required=True)
ap.add_argument("--saida", required=True)
ap.add_argument("--log", default="")
args = ap.parse_args()
suf = "" if args.convencao == "utc" else "_p1_literal"
L.configura(Path(args.chuva), Path(args.saida))
L.inicia_log("d06" + suf + args.log)
rel = {"script": "d06_portao_dataset.py", "rodado_em": L.agora_local(), "convencao": args.convencao,
       "criterios_sha256": L.sha_criterios()}
LOOKBACKS = [240, 720, 1440, 2160]

ts = L.grade_epoch()
grade = L.grade_utc()
ano = grade.year.to_numpy()
with h5py.File(L.CHUVA_H5, "r") as f:
    P_in = f["precipitation"][:]
with h5py.File(L.FORCANTES_H5, "r") as f:
    E_in = f["pet"][:]
with h5py.File(L.ESTATICOS_H5, "r") as f:
    S_in = {k: f[f"ottobacia/{k}"][:] for k in ("area_km2", "cn_2022", "tc_base_h", "tc_manning_h",
                                                "twi_dist", "twi_centers", "twi_mean")}
    cob_in = [x.decode() if isinstance(x, bytes) else str(x) for x in f["ottobacia/cobacia"][:]]
alvo = pd.read_csv(L.DATASET / f"vazao_62776800_horaria{suf}.csv", index_col=0)
Q_in = alvo.vazao_m3s.to_numpy().astype(np.float32)
M_in = pd.read_csv(L.PULSOS_JG / f"pulsos_mascara_62776800{suf}.csv", index_col=0).pulse_mask.to_numpy().astype(np.uint8)


def igual_nan(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True))


def janelas_ok(q: np.ndarray, p: np.ndarray, lb: int) -> tuple[int, int]:
    nan_h = np.isnan(p).any(axis=1).astype(np.int64)
    cs = np.concatenate([[0], np.cumsum(nan_h)])
    t = np.arange(lb, len(q))
    ok = np.isfinite(q[t]) & ((cs[t] - cs[t - lb]) == 0)
    return int(ok.sum()), int(np.isfinite(q).sum())


# ---- chaves e tipos do Preto (o h5 V2 copiado)
def chaves(arq: Path) -> dict:
    out = {}
    with h5py.File(arq, "r") as f:
        f.visititems(lambda n, o: out.__setitem__(n, str(o.dtype)) if isinstance(o, h5py.Dataset) else None)
    return out


ch_preto = chaves(L.PRETO_H5)
ch_jg = chaves(L.SAIDA / f"dataset_62776800_v2{suf}.h5")
falta = sorted(set(ch_preto) - set(ch_jg))
tipo_dif = {k: (ch_preto[k], ch_jg[k]) for k in ch_preto if k in ch_jg and ch_preto[k] != ch_jg[k]}
rel["chaves_vs_preto"] = {"chaves_do_preto_ausentes_na_jg": falta, "tipos_diferentes": tipo_dif,
                          "chaves_extras_na_jg": sorted(set(ch_jg) - set(ch_preto)),
                          "passa": not falta and not tipo_dif}
print("chaves vs Preto:", rel["chaves_vs_preto"])

# ---- h5 base
base = L.SAIDA / f"dataset_62776800_v2{suf}.h5"
with h5py.File(base, "r") as f:
    cat = {k: np.concatenate([f[f"{s}/{k}"][:] for s in ("train", "val", "test")])
           for k in ("precipitation", "pet", "streamflow", "timestamps", "pulse_mask")}
    S_b = {k: f[f"ottobacia/{k}"][:] for k in S_in}
    cob_b = [x.decode() for x in f["ottobacia/cobacia"][:]]
rb = {"grade": bool(np.array_equal(cat["timestamps"], ts) and len(ts) == 87672 and ts[0] == 1451606400
                    and ts[-1] == 1767222000 and (np.diff(ts) == 3600).all()),
      "precipitacao_igual": igual_nan(cat["precipitation"], P_in), "etp_igual": igual_nan(cat["pet"], E_in),
      "vazao_igual": igual_nan(cat["streamflow"], Q_in), "pulsos_iguais": igual_nan(cat["pulse_mask"], M_in),
      "estaticos_iguais": all(igual_nan(S_b[k], S_in[k]) for k in S_in), "cobacia_igual": cob_b == cob_in}
rb["passa"] = all(rb.values())
rel["base"] = rb
print("base:", rb)

# ---- folds
rel["folds"] = {}
teste_de, val_de = {}, {}
for y in L.ANOS_VAZAO:
    arq = L.SAIDA / f"folds{suf}" / f"fold_{y}.h5"
    r = {}
    with h5py.File(arq, "r") as f:
        y_te, y_va = int(f.attrs["cv_ano_teste"]), int(f.attrs["cv_ano_validacao"])
        y_tr = [int(a) for a in str(f.attrs["cv_anos_treino"]).split(",")]
        teste_de.setdefault(y_te, []).append(y)
        val_de.setdefault(y_va, []).append(y)
        r["anos"] = {"teste": y_te, "validacao": y_va, "treino": y_tr,
                     "passa": bool(y_te == y and y_va == (y + 1 if y < 2023 else 2017)
                                   and sorted(y_tr + [y_te, y_va]) == L.ANOS_VAZAO
                                   and y_te not in y_tr and y_va not in y_tr)}
        cont = np.zeros(len(ts), np.int64)
        uniao = np.full(len(ts), np.nan, np.float32)
        r["splits"] = {}
        for s, anos_s in (("test", [y_te]), ("val", [y_va]), ("train", y_tr)):
            g = f[s]
            p, e, q, t = g["precipitation"][:], g["pet"][:], g["streamflow"][:], g["timestamps"][:]
            mk, sm = g["pulse_mask"][:], g["split_mask"][:]
            esperado_q = np.where(np.isin(ano, anos_s), Q_in, np.float32(np.nan)).astype(np.float32)
            d = {"grade": bool(np.array_equal(t, ts)), "precipitacao_igual": igual_nan(p, P_in),
                 "etp_igual": igual_nan(e, E_in), "vazao_igual_ao_esperado": igual_nan(q, esperado_q),
                 "pulsos_iguais": igual_nan(mk, M_in),
                 "split_mask_igual": bool(np.array_equal(sm.astype(bool), np.isin(ano, anos_s)))}
            ok = np.isfinite(q)
            cont += ok
            uniao[ok] = q[ok]
            d["janelas"] = {}
            for lb in LOOKBACKS:
                nj, nq = janelas_ok(q, p, lb)
                d["janelas"][str(lb)] = {"janelas_validas": nj, "horas_com_vazao": nq, "todas": nj == nq}
            d["passa"] = bool(all(v for k, v in d.items() if k not in ("janelas", "passa"))
                              and all(v["todas"] for v in d["janelas"].values()))
            r["splits"][s] = d
        with_flow = np.isfinite(Q_in)
        r["vazao_em_exatamente_um_split"] = bool((cont[with_flow] == 1).all() and (cont[~with_flow] == 0).all())
        r["uniao_igual_a_serie"] = igual_nan(uniao, Q_in)
        S_f = {k: f[f"ottobacia/{k}"][:] for k in S_in}
        r["estaticos_iguais"] = all(igual_nan(S_f[k], S_in[k]) for k in S_in)
    r["passa"] = bool(r["anos"]["passa"] and all(v["passa"] for v in r["splits"].values())
                      and r["vazao_em_exatamente_um_split"] and r["uniao_igual_a_serie"] and r["estaticos_iguais"])
    rel["folds"][str(y)] = r
    print(f"fold {y}: passa {r['passa']} | janelas teste {r['splits']['test']['janelas']['2160']}")

rel["cada_ano_teste_e_validacao_uma_vez"] = bool(all(len(teste_de.get(a, [])) == 1 and len(val_de.get(a, [])) == 1
                                                     for a in L.ANOS_VAZAO))
fora = (grade < L.T0_VAZAO) | (grade > L.T1_VAZAO)
rel["vazao_fora_2017_2023"] = int(np.isfinite(Q_in[fora]).sum())
nan_p_h = np.isnan(P_in).any(axis=1)
horas_nan = grade[nan_p_h]
rel["nan_chuva"] = {"horas": int(nan_p_h.sum()), "valores": int(np.isnan(P_in).sum()),
                    "primeira": str(horas_nan.min()) if len(horas_nan) else None,
                    "ultima": str(horas_nan.max()) if len(horas_nan) else None,
                    "so_em_2025_12_31": bool(len(horas_nan) == 14 and (horas_nan.normalize() == pd.Timestamp("2025-12-31")).all())}
rel["nan_etp"] = int(np.isnan(E_in).sum())
rel["passa"] = bool(rel["chaves_vs_preto"]["passa"] and rb["passa"] and all(v["passa"] for v in rel["folds"].values())
                    and rel["cada_ano_teste_e_validacao_uma_vez"] and rel["vazao_fora_2017_2023"] == 0
                    and rel["nan_chuva"]["so_em_2025_12_31"] and rel["nan_etp"] == 0)
print("nan chuva:", rel["nan_chuva"], "| nan etp:", rel["nan_etp"], "| vazao fora:", rel["vazao_fora_2017_2023"])
L.grava_json(L.SAIDA / f"relatorio_d06_portao{suf}.json", rel)
print("passa geral:", rel["passa"])
