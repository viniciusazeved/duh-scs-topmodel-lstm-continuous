"""d01: vazão-alvo horária do Preto (58585000) em UTC, na grade da forçante (critérios 1.1 a 1.4 de
../dataset/CRITERIOS_ETAPA4.md). Base: jg_dados/codigo/d01_vazao_jg.py (cópia em origem/jg_d01_vazao_jg.py).

Do CSV de 15 min (lido como no P1), pela vazao_horaria_bruta da JG (carimbo como UTC-3 fixo, média das leituras válidas
da hora UTC, rótulo no início da hora), de 2021-01-01 00:00 a 2025-12-31 23:00 UTC; fora disso, NaN. Conferências: a
vazão nova no rótulo t+3 h contra a do h5 do P1 no rótulo t, hora a hora; bordas; horas válidas; cobertura por ano.
Saídas: ../dataset/vazao_58585000_horaria.csv (hora UTC, epoch, vazão, número de leituras) e
../dataset/relatorio_d01_vazao.json. Não há caminho p1_literal (ADENDO, item 1).

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B d01_vazao_preto.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dataset_lib as L  # noqa: E402

L.inicia_log("d01")
sha_orig = (L.DATASET / "CRITERIOS_ETAPA4.sha256").read_text(encoding="utf-8").split()[0]
rel = {"script": "d01_vazao_preto.py", "rodado_em": L.agora_local(), "convencao": "utc",
       "criterios_sha256": L.sha_criterios(), "criterios_sha256_texto_original": sha_orig,
       "entrada": {"arquivo": str(L.CSV_VAZAO), "sha256": L.sha256(L.CSV_VAZAO)}}
COB_P1 = {2021: 0.921, 2022: 0.963, 2023: 0.764, 2024: 0.996, 2025: 0.96}   # P1 em hora local (critério 1.4 d)

alvo, info = L.vazao_alvo("utc")
rel.update(info)
d = L.leituras_15min()
print("leituras:", info["leituras"], "| com vazao:", info["leituras_com_vazao"], "| repetidas:", info["repetidos_removidos"])
q = alvo.vazao_m3s
grade = alvo.index
assert (grade == L.grade_utc()).all()
ano = grade.year

# ---------------------------------------------------------------- 1.4 a) contra o h5 do P1, hora a hora
with h5py.File(L.PRETO_H5, "r") as f:
    qp = np.concatenate([f[f"{s}/streamflow"][:] for s in ("train", "val", "test")])
    tp = np.concatenate([f[f"{s}/timestamps"][:] for s in ("train", "val", "test")])
assert len(np.unique(tp)) == len(tp) and (np.diff(tp) == 3600).all()
idx_p = pd.to_datetime(tp, unit="s")
nova_t3 = q.reindex(idx_p + pd.Timedelta(hours=L.LOCAL_UTC_H)).to_numpy().astype(np.float32)
fp, fn = np.isfinite(qp), np.isfinite(nova_t3)
ambos = fp & fn
dif = np.abs(nova_t3[ambos] - qp[ambos])
c14a = {"horas_p1": int(len(qp)), "rotulo_p1_inicio": str(idx_p[0]), "rotulo_p1_fim": str(idx_p[-1]),
        "horas_com_dado_nos_dois": int(ambos.sum()), "horas_iguais_float32": int((dif == 0).sum()),
        "dif_max_m3s": float(dif.max()) if ambos.any() else None, "mesmo_padrao_nan": bool((fp == fn).all()),
        "so_no_p1": int((fp & ~fn).sum()), "so_na_nova": int((~fp & fn).sum())}
c14a["passa"] = bool(c14a["mesmo_padrao_nan"] and c14a["horas_iguais_float32"] == c14a["horas_com_dado_nos_dois"])
rel["criterio_1_4a"] = c14a
print("1.4a:", c14a)

# ---------------------------------------------------------------- 1.4 b) bordas
ini = pd.date_range(L.T0_VAZAO, periods=3, freq="h")
borda_ini = []
for t in ini:
    sel = (d.t_utc >= t) & (d.t_utc < t + pd.Timedelta(hours=1)) & np.isfinite(d.q)
    borda_ini.append({"hora_utc": str(t), "vazao_m3s": None if pd.isna(q[t]) else round(float(q[t]), 6),
                      "n_leituras": int(alvo.n_leituras[t]),
                      "carimbos_locais": [str(x) for x in d.t_loc[sel]], "valores": [float(x) for x in d.q[sel]],
                      "coberta_pelo_h5_do_p1": bool(((idx_p + pd.Timedelta(hours=L.LOCAL_UTC_H)) == t).any())})
fim_dia = pd.date_range("2025-12-31 00:00", L.T1_VAZAO, freq="h")
borda_fim = {"horas_utc_2025_12_31": [{"hora_utc": str(t), "vazao_m3s": None if pd.isna(q[t]) else round(float(q[t]), 6),
                                       "n_leituras": int(alvo.n_leituras[t])} for t in fim_dia],
             "ultima_hora_utc_com_vazao": str(q.dropna().index.max()),
             "ultima_leitura_local_do_csv": str(d.t_loc.max()),
             "horas_sem_leitura_de_2025_12_31_04_a_23_utc": int((alvo.n_leituras["2025-12-31 04:00":L.T1_VAZAO] == 0).sum()),
             "tres_ultimas_horas_de_2025": {str(t): (None if pd.isna(q[t]) else float(q[t]))
                                            for t in pd.date_range("2025-12-31 21:00", L.T1_VAZAO, freq="h")}}
rel["criterio_1_4b"] = {"tres_primeiras_horas_utc_de_2021": borda_ini, "fim_de_2025": borda_fim,
                        "primeira_hora_utc_no_h5_do_p1_equivalente": str(idx_p[0] + pd.Timedelta(hours=L.LOCAL_UTC_H))}
print("1.4b inicio:", [(b["hora_utc"], b["vazao_m3s"], b["n_leituras"]) for b in borda_ini])
print("1.4b fim:", borda_fim["ultima_hora_utc_com_vazao"], "| sem leitura de 04 a 23 UTC:",
      borda_fim["horas_sem_leitura_de_2025_12_31_04_a_23_utc"], "| 3 ultimas:", borda_fim["tres_ultimas_horas_de_2025"])

# ---------------------------------------------------------------- 1.4 c) e d)
n_val = int(q.notna().sum())
rel["criterio_1_4c"] = {"horas_validas_2021_2025": n_val, "esperado": 40334, "passa": n_val == 40334}
cob = {}
for a in L.ANOS_VAZAO:
    sel = ano == a
    cob[str(a)] = {"horas": int(sel.sum()), "validas": int(q[sel].notna().sum()),
                   "cobertura": round(float(q[sel].notna().mean()), 4), "cobertura_p1_hora_local": COB_P1[a],
                   "q_media_m3s": round(float(q[sel].mean()), 3)}
rel["criterio_1_4d_cobertura_por_ano"] = cob
rel["vazao_fora_2021_2025"] = int(q[(grade < L.T0_VAZAO) | (grade > L.T1_VAZAO)].notna().sum())
print("1.4c:", rel["criterio_1_4c"])
print("1.4d:", {k: (v["cobertura"], v["cobertura_p1_hora_local"], v["q_media_m3s"]) for k, v in cob.items()})

out = alvo.copy()
out.insert(0, "timestamp_s", L.para_epoch(out.index))
out.index.name = "hora_utc"
arq = L.DATASET / "vazao_58585000_horaria.csv"
out.to_csv(arq, float_format="%.6f")
rel["saida"] = {"arquivo": arq.name, "sha256": L.sha256(arq), "linhas": len(out)}
rel["passa"] = bool(c14a["passa"] and rel["criterio_1_4c"]["passa"] and rel["vazao_fora_2021_2025"] == 0)
L.grava_json(L.DATASET / "relatorio_d01_vazao.json", rel)
print("passa:", rel["passa"], "| ok", arq)
