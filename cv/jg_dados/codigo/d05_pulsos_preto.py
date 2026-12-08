"""d05: máscara de pulsos do Preto (58585000) com o mesmo detector da JG (critérios 5.1 e 5.2 de CRITERIOS_ETAPA4.md).

Série: a vazão horária do P1 em preto_dados/dataset_58585000_telemqc.h5 (cópia sem alteração do h5 V2), com train,
val e test concatenados (43.801 h). Sem corte prévio. Detector: origem/37_pulsos_comum.py (FATOR 1,5, J 3, margem 1).
A máscara sai alinhada aos timestamps do P1 e com a hora UTC real ao lado (rótulo do P1 mais 3 h: a vazão do P1 está em
hora local com rótulo de UTC, fato 4 dos critérios).
Saídas em ../../preto_dados/pulsos/: pulsos_mascara_58585000.csv, pulsos_eventos_58585000.csv, pulse_mask_58585000.h5
e relatorio_d05_pulsos_preto.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dataset_lib as L  # noqa: E402

L.inicia_log("d05")
rel = {"script": "d05_pulsos_preto.py", "rodado_em": L.agora_local(), "criterios_sha256": L.sha_criterios(),
       "entrada": {"arquivo": str(L.PRETO_H5), "sha256": L.sha256(L.PRETO_H5)},
       "detector": {"arquivo": "origem/37_pulsos_comum.py", "sha256": L.sha256(L.COD / "origem" / "37_pulsos_comum.py"),
                    "FATOR": L.FATOR, "J": L.J, "MARGEM": L.MARGEM}}

partes, nomes = [], []
with h5py.File(L.PRETO_H5, "r") as f:
    for s in ("train", "val", "test"):
        q = f[f"{s}/streamflow"][:].astype(float)
        t = f[f"{s}/timestamps"][:]
        partes.append((s, t, q))
ts = np.concatenate([p[1] for p in partes])
qv = np.concatenate([p[2] for p in partes])
split = np.concatenate([[p[0]] * len(p[1]) for p in partes])
assert len(np.unique(ts)) == len(ts), "timestamps repetidos no h5 do Preto"
assert (np.diff(ts) == 3600).all(), "serie do Preto nao e horaria continua"
idx = pd.to_datetime(ts, unit="s")
q = pd.Series(qv, index=idx)
rel["serie"] = {"horas": int(len(q)), "inicio_rotulo_p1": str(idx[0]), "fim_rotulo_p1": str(idx[-1]),
                "horas_com_vazao": int(q.notna().sum())}
print("serie:", rel["serie"])

m, ev = L.mascara_pulsos(q)
anos = sorted(set(idx.year))
rel["resumo"] = L.resumo_mascara(q, m, ev, anos)


def excursoes(serie: pd.Series) -> dict:
    """Descritivo, sem limiar: a maior excursão de dois lados que a regra mede (subida e volta; queda e volta)."""
    nc = L.carrega_detector().nucleos(serie, L.J)
    pico = np.fmin(nc.sobe, nc.desce)          # pulso: precisa subir E descer por FATOR
    vale = np.fmax(nc.cai, nc.volta)           # vale: precisa cair E voltar por FATOR
    return {"maior_fator_de_pulso": float(np.nanmax(pico)), "hora_do_maior_pulso": str(pico.idxmax()),
            "maior_fator_de_vale": float(1 / np.nanmin(vale)), "hora_do_maior_vale": str(vale.idxmin()),
            "horas_com_fator_de_pulso_ou_vale_acima_de_1_3": int(((pico >= 1.3) | (vale <= 1 / 1.3)).sum()),
            "horas_com_fator_acima_de_1_2": int(((pico >= 1.2) | (vale <= 1 / 1.2)).sum())}


rel["excursoes_descritivo"] = excursoes(q)
print("excursoes (descritivo):", rel["excursoes_descritivo"])
print("eventos:", len(ev), "| horas marcadas:", int(m.sum()), f"({100 * m.sum() / q.notna().sum():.2f}% das validas)")
print("por ano:", {a: v["horas_marcadas"] for a, v in rel["resumo"]["por_ano"].items()})

desloc = pd.Timedelta(hours=L.LOCAL_UTC_H)
L.PULSOS_PRETO.mkdir(parents=True, exist_ok=True)
saida = pd.DataFrame({"timestamp_s_p1": ts, "hora_rotulo_p1": idx, "hora_utc_real": idx + desloc,
                      "split_p1": split, "vazao_m3s": qv, "pulse_mask": m.astype(np.uint8)})
arq_m = L.PULSOS_PRETO / "pulsos_mascara_58585000.csv"
saida.to_csv(arq_m, index=False, float_format="%.6f")
evs = ev.drop(columns=[c for c in ("i0", "i1", "m0", "m1") if c in ev.columns]).copy() if len(ev) else ev
if len(evs):
    for c in ("inicio_pico", "fim_pico", "inicio_mascara", "fim_mascara"):
        evs[c + "_utc_real"] = pd.DatetimeIndex(evs[c]) + desloc
    qmed = []
    for a, b in zip(ev.m0.astype(int), ev.m1.astype(int)):
        w = q.iloc[max(a - 6, 0):a]
        qmed.append(float(w.median()) if w.notna().any() else np.nan)
    evs["q_base_mediana_6h_antes_m3s"] = qmed
arq_e = L.PULSOS_PRETO / "pulsos_eventos_58585000.csv"
evs.to_csv(arq_e, index_label="evento")

arq_h = L.PULSOS_PRETO / "pulse_mask_58585000.h5"
with h5py.File(arq_h, "w") as g:
    g.attrs["descricao"] = ("mascara de pulsos do 58585000 alinhada aos splits e timestamps do h5 do P1 "
                            "(dataset_58585000_telemqc.h5); 1 = hora em evento (fator 1,5, J 3 h, margem 1 h)")
    g.attrs["fonte_vazao"] = str(L.PRETO_H5)
    g.attrs["fonte_vazao_sha256"] = rel["entrada"]["sha256"]
    g.attrs["fuso"] = ("timestamps no rotulo do P1; a vazao do P1 esta em hora local (UTC-3) com rotulo de UTC, entao "
                       "a hora UTC real de cada valor e o timestamp mais 10800 s")
    g.attrs["criterios_sha256"] = L.sha_criterios()
    i = 0
    for s, t, qq in partes:
        n = len(t)
        g.create_dataset(f"{s}/pulse_mask", data=m[i:i + n].astype(np.uint8), compression="gzip", compression_opts=4)
        g.create_dataset(f"{s}/timestamps", data=t)
        i += n
rel["saidas"] = {p.name: L.sha256(p) for p in (arq_m, arq_e, arq_h)}

# comparação descritiva com a JG
jg = L.DATASET / "relatorio_d02_pulsos.json"
if jg.exists():
    import json
    rj = json.loads(jg.read_text(encoding="utf-8"))["resumo"]
    rel["comparacao_jg"] = {"jg_eventos": rj["eventos"], "jg_horas": rj["horas_marcadas"],
                            "jg_frac": rj["frac_horas_marcadas_sobre_validas"],
                            "preto_eventos": rel["resumo"]["eventos"], "preto_horas": rel["resumo"]["horas_marcadas"],
                            "preto_frac": rel["resumo"]["frac_horas_marcadas_sobre_validas"]}
L.grava_json(L.PULSOS_PRETO / "relatorio_d05_pulsos_preto.json", rel)
print("ok")
