"""d06: portão do dataset do Preto (critério 3.6 de ../dataset/CRITERIOS_ETAPA4.md).
Base: jg_dados/codigo/d06_portao_dataset.py (cópia em origem/jg_d06_portao_dataset.py).

a) grade; b) igualdade bit a bit com os insumos; c) vazão em exatamente um split por fold; d) regra dos anos;
e) NaN da chuva e da ETP; f) janelas válidas para lookback de 240, 720, 1.440 e 2.160 h (horizonte 1), mais o maior
lookback em que toda hora com vazão ainda é janela válida (descritivo); g) chaves e tipos contra o h5 base e o
fold_2017 da JG e contra o h5 do P1 (todos só leitura).
Saída: ../dataset/relatorio_d06_portao.json.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B d06_portao_dataset.py

Cópia para a V2c_P (codigo/v2c/etapa4/, critério 1.3 de ../../../chuva_v2c/CRITERIOS_V2C_P.md): --chuva e --saida
viram parâmetros (o h5 base, os folds e o relatório ficam em --saida); a vazão e a máscara de pulsos seguem lidas
de ../dataset/; --log dá o sufixo do log.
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

ap = argparse.ArgumentParser()                    # V2c_P
ap.add_argument("--chuva", required=True)
ap.add_argument("--saida", required=True)
ap.add_argument("--log", default="")
args = ap.parse_args()
L.configura(Path(args.chuva), Path(args.saida))
L.inicia_log("d06" + args.log)
rel = {"script": "d06_portao_dataset.py", "rodado_em": L.agora_local(), "convencao": "utc",
       "criterios_sha256": L.sha_criterios()}
LOOKBACKS = [240, 720, 1440, 2160]
N_HORAS, T_INI, T_FIM = 52608, 1577836800, 1767222000

ts = L.grade_epoch()
grade = L.grade_utc()
ano = grade.year.to_numpy()
with h5py.File(L.CHUVA_H5, "r") as f:
    P_in = f["precipitation"][:]
    ts_chuva = f["timestamps"][:]
with h5py.File(L.FORCANTES_H5, "r") as f:
    E_in = f["pet"][:]
    ts_forc = f["timestamps"][:]
with h5py.File(L.ESTATICOS_H5, "r") as f:
    S_in = {k: f[f"ottobacia/{k}"][:] for k in ("area_km2", "cn_2022", "tc_base_h", "tc_manning_h",
                                                "twi_dist", "twi_centers", "twi_mean")}
    cob_in = [x.decode() if isinstance(x, bytes) else str(x) for x in f["ottobacia/cobacia"][:]]
alvo = pd.read_csv(L.DATASET / "vazao_58585000_horaria.csv", index_col=0)
Q_in = alvo.vazao_m3s.to_numpy().astype(np.float32)
M_in = pd.read_csv(L.PULSOS_PRETO / "pulsos_mascara_58585000.csv", index_col=0).pulse_mask.to_numpy().astype(np.uint8)


def igual_nan(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True))


def janelas_ok(q: np.ndarray, p: np.ndarray, lb: int) -> tuple[int, int]:
    nan_h = np.isnan(p).any(axis=1).astype(np.int64)
    cs = np.concatenate([[0], np.cumsum(nan_h)])
    t = np.arange(lb, len(q))
    ok = np.isfinite(q[t]) & ((cs[t] - cs[t - lb]) == 0)
    return int(ok.sum()), int(np.isfinite(q).sum())


def maior_lookback(q: np.ndarray, p: np.ndarray) -> int:
    """Maior lookback em que toda hora com vazão é janela válida: para cada alvo t, as horas desde o último NaN da
    chuva antes de t (ou desde o início da grade); o mínimo sobre os alvos."""
    nan_h = np.isnan(p).any(axis=1)
    ult = np.where(nan_h, np.arange(len(q)), -1)
    ult = np.maximum.accumulate(ult)                   # último índice com NaN até a hora i, inclusive
    t = np.flatnonzero(np.isfinite(q))
    antes = np.where(t > 0, ult[np.maximum(t - 1, 0)], -1)
    return int((t - antes - 1).min())


def chaves(arq: Path) -> dict:
    out = {}
    with h5py.File(arq, "r") as f:
        f.visititems(lambda n, o: out.__setitem__(n, str(o.dtype)) if isinstance(o, h5py.Dataset) else None)
    return out


def compara_chaves(ref: dict, meu: dict) -> dict:
    return {"ausentes": sorted(set(ref) - set(meu)), "extras": sorted(set(meu) - set(ref)),
            "tipos_diferentes": {k: (ref[k], meu[k]) for k in ref if k in meu and ref[k] != meu[k]}}


# ---- g) chaves e tipos: JG (h5 base e fold_2017) e P1
base = L.SAIDA / "dataset_58585000_v2.h5"
ch_base = chaves(base)
cmp_jg_base = compara_chaves(chaves(L.JG_DATASET / "dataset_62776800_v2.h5"), ch_base)
ch_fold_jg = chaves(L.JG_DATASET / "folds" / "fold_2017.h5")
cmp_jg_folds = {}
for y in L.ANOS_VAZAO:
    cmp_jg_folds[str(y)] = compara_chaves(ch_fold_jg, chaves(L.FOLDS / f"fold_{y}.h5"))
so_cobacia = {"ottobacia/cobacia": ("|S8", "|S9")}


def ok_jg(c: dict) -> bool:
    return not c["ausentes"] and not c["extras"] and c["tipos_diferentes"] == so_cobacia


ch_p1 = chaves(L.PRETO_H5)
cmp_p1 = compara_chaves(ch_p1, ch_base)
rel["chaves"] = {"vs_jg_base": cmp_jg_base, "vs_jg_fold_2017": cmp_jg_folds,
                 "vs_p1": {"chaves_do_p1_ausentes": cmp_p1["ausentes"], "tipos_diferentes": cmp_p1["tipos_diferentes"],
                           "extras": cmp_p1["extras"]},
                 "unica_diferenca_de_tipo_esperada": {k: list(v) for k, v in so_cobacia.items()}}
rel["chaves"]["passa"] = bool(ok_jg(cmp_jg_base) and all(ok_jg(c) for c in cmp_jg_folds.values())
                              and not cmp_p1["ausentes"] and not cmp_p1["tipos_diferentes"])
print("chaves:", {"jg_base": cmp_jg_base["tipos_diferentes"], "jg_folds_ok": all(ok_jg(c) for c in cmp_jg_folds.values()),
                  "p1_ausentes": cmp_p1["ausentes"], "p1_tipos": cmp_p1["tipos_diferentes"],
                  "passa": rel["chaves"]["passa"]})

# ---- a) e b) h5 base
with h5py.File(base, "r") as f:
    cat = {k: np.concatenate([f[f"{s}/{k}"][:] for s in ("train", "val", "test")])
           for k in ("precipitation", "pet", "streamflow", "timestamps", "pulse_mask")}
    S_b = {k: f[f"ottobacia/{k}"][:] for k in S_in}
    cob_b = [x.decode() for x in f["ottobacia/cobacia"][:]]
    anos_b = {s: f[s].attrs["anos_vazao"] for s in ("train", "val", "test")}
grade_ok = bool(len(ts) == N_HORAS and ts[0] == T_INI and ts[-1] == T_FIM and (np.diff(ts) == 3600).all()
                and np.array_equal(ts_chuva, ts) and np.array_equal(ts_forc, ts))
rb = {"grade": bool(grade_ok and np.array_equal(cat["timestamps"], ts)),
      "precipitacao_igual": igual_nan(cat["precipitation"], P_in), "etp_igual": igual_nan(cat["pet"], E_in),
      "vazao_igual": igual_nan(cat["streamflow"], Q_in), "pulsos_iguais": igual_nan(cat["pulse_mask"], M_in),
      "estaticos_iguais": all(igual_nan(S_b[k], S_in[k]) for k in S_in), "cobacia_igual": cob_b == cob_in}
rb["passa"] = all(rb.values())
rb["anos_vazao_por_split"] = anos_b
rel["base"] = rb
print("base:", rb)

# ---- folds
rel["folds"] = {}
teste_de, val_de = {}, {}
for y in L.ANOS_VAZAO:
    arq = L.FOLDS / f"fold_{y}.h5"
    r = {}
    with h5py.File(arq, "r") as f:
        y_te, y_va = int(f.attrs["cv_ano_teste"]), int(f.attrs["cv_ano_validacao"])
        y_tr = [int(a) for a in str(f.attrs["cv_anos_treino"]).split(",")]
        teste_de.setdefault(y_te, []).append(y)
        val_de.setdefault(y_va, []).append(y)
        r["anos"] = {"teste": y_te, "validacao": y_va, "treino": y_tr,
                     "passa": bool(y_te == y and y_va == (y + 1 if y < 2025 else 2021)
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
            d["maior_lookback_com_todas_as_horas_validas"] = maior_lookback(q, p)
            d["passa"] = bool(all(v for k, v in d.items() if k not in ("janelas", "passa",
                                                                       "maior_lookback_com_todas_as_horas_validas"))
                              and all(v["todas"] for v in d["janelas"].values()))
            r["splits"][s] = d
        with_flow = np.isfinite(Q_in)
        r["vazao_em_exatamente_um_split"] = bool((cont[with_flow] == 1).all() and (cont[~with_flow] == 0).all())
        r["uniao_igual_a_serie"] = igual_nan(uniao, Q_in)
        S_f = {k: f[f"ottobacia/{k}"][:] for k in S_in}
        r["estaticos_iguais"] = all(igual_nan(S_f[k], S_in[k]) for k in S_in)
        r["cobacia_igual"] = [x.decode() for x in f["ottobacia/cobacia"][:]] == cob_in
    r["passa"] = bool(r["anos"]["passa"] and all(v["passa"] for v in r["splits"].values())
                      and r["vazao_em_exatamente_um_split"] and r["uniao_igual_a_serie"] and r["estaticos_iguais"]
                      and r["cobacia_igual"])
    rel["folds"][str(y)] = r
    print(f"fold {y}: passa {r['passa']} | janelas 2160 (teste, validacao, treino): "
          f"{[r['splits'][s]['janelas']['2160']['janelas_validas'] for s in ('test', 'val', 'train')]} | maior lookback: "
          f"{[r['splits'][s]['maior_lookback_com_todas_as_horas_validas'] for s in ('test', 'val', 'train')]}")

rel["cada_ano_teste_e_validacao_uma_vez"] = bool(all(len(teste_de.get(a, [])) == 1 and len(val_de.get(a, [])) == 1
                                                     for a in L.ANOS_VAZAO))
fora = (grade < L.T0_VAZAO) | (grade > L.T1_VAZAO)
rel["vazao_fora_2021_2025"] = int(np.isfinite(Q_in[fora]).sum())
nan_p_h = np.isnan(P_in).any(axis=1)
horas_nan = grade[nan_p_h]
rel["nan_chuva"] = {"horas": int(nan_p_h.sum()), "valores": int(np.isnan(P_in).sum()),
                    "primeira": str(horas_nan.min()) if len(horas_nan) else None,
                    "ultima": str(horas_nan.max()) if len(horas_nan) else None,
                    "so_em_2025_12_31_10_a_23": bool(len(horas_nan) == 14 and horas_nan.min() == pd.Timestamp("2025-12-31 10:00")
                                                     and horas_nan.max() == pd.Timestamp("2025-12-31 23:00"))}
rel["nan_etp"] = int(np.isnan(E_in).sum())
rel["ultima_hora_com_vazao"] = str(grade[np.isfinite(Q_in)].max())
rel["passa"] = bool(rel["chaves"]["passa"] and rb["passa"] and all(v["passa"] for v in rel["folds"].values())
                    and rel["cada_ano_teste_e_validacao_uma_vez"] and rel["vazao_fora_2021_2025"] == 0
                    and rel["nan_chuva"]["so_em_2025_12_31_10_a_23"] and rel["nan_etp"] == 0)
print("nan chuva:", rel["nan_chuva"], "| nan etp:", rel["nan_etp"], "| vazao fora:", rel["vazao_fora_2021_2025"],
      "| ultima hora com vazao:", rel["ultima_hora_com_vazao"])
L.grava_json(L.SAIDA / "relatorio_d06_portao.json", rel)
print("passa geral:", rel["passa"])
