"""Dois testes complementares no alvo, 2017 a 2023, com a vazão horária média:

1. Os pulsos mudam o volume do dia? Razão diária alvo / 62776580 (montante, 2.170 km²) no dia do evento contra a
   mediana dessa razão nos 3 dias antes e 3 depois sem evento; a mesma estatística em todos os dias sem evento serve
   de referência. Dia com pelo menos 20 h válidas nos dois postos.
2. Há ciclo diário? Nos dias de vazão baixa (média diária até o percentil 30, com pelo menos 22 h válidas), média de
   Q(h)/Q(dia) por hora local; amplitude do ciclo médio. Autocorrelação de dQ em 12 e 24 h. Mesmo ciclo médio na cota
   do barramento da CGH Gavião Peixoto (62776750), em cm.

Saídas: saida/pulsos_razao_diaria.csv, saida/ciclo_diario.csv e impressão dos números.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from series import SAIDA, cota_barramento_gp, horaria_portao  # noqa: E402

q = horaria_portao("62776800").vazao_m3s
q5 = horaria_portao("62776580").vazao_m3s
ev = pd.read_csv(SAIDA / "pulsos_eventos_media_horaria.csv", parse_dates=["inicio_pico_local"])
dias_ev = set(pd.to_datetime(ev.dia_local).dt.normalize())


def diaria(s: pd.Series, minimo: int) -> pd.Series:
    g = s.groupby(s.index.normalize())
    m = g.mean()
    return m[g.count() >= minimo]


da, d5 = diaria(q, 20), diaria(q5, 20)
r = (da / d5).dropna()
linhas = []
for d, v in r.items():
    viz = [d + pd.Timedelta(days=k) for k in (-3, -2, -1, 1, 2, 3)]
    ref = r.reindex([x for x in viz if x not in dias_ev]).dropna()
    if len(ref) < 3:
        continue
    linhas.append({"dia": d.date(), "evento": d in dias_ev, "razao": v, "razao_ref": float(ref.median()),
                   "desvio_pct": float(100 * (v / ref.median() - 1))})
rd = pd.DataFrame(linhas)
rd.to_csv(SAIDA / "pulsos_razao_diaria.csv", index=False, encoding="utf-8")
res = {}
for nome, g in rd.groupby("evento"):
    res["dias_com_evento" if nome else "dias_sem_evento"] = {
        "n": len(g), "desvio_abs_mediano_pct": round(float(g.desvio_pct.abs().median()), 2),
        "desvio_abs_p90_pct": round(float(g.desvio_pct.abs().quantile(0.9)), 2),
        "desvio_mediano_pct": round(float(g.desvio_pct.median()), 2)}

# ciclo diário
dd = q.groupby(q.index.normalize()).agg(["mean", "count"])
bons = dd[(dd["count"] >= 22)]
baixos = bons[bons["mean"] <= bons["mean"].quantile(0.3)].index
sel = q[q.index.normalize().isin(baixos)]
rel = sel / sel.index.normalize().map(dd["mean"]).to_numpy()
ciclo = rel.groupby(rel.index.hour).mean()
dq = q.diff()
cb = cota_barramento_gp()
cbd = cb.groupby(cb.index.normalize()).agg(["mean", "count"])
selb = cb[cb.index.normalize().isin(baixos)]
relb = selb - selb.index.normalize().map(cbd["mean"]).to_numpy()
ciclob = relb.groupby(relb.index.hour).mean()
pd.DataFrame({"hora_local": range(24), "q_relativa_media": ciclo.reindex(range(24)).values,
              "cota_barramento_desvio_cm": ciclob.reindex(range(24)).values}).round(4).to_csv(
    SAIDA / "ciclo_diario.csv", index=False, encoding="utf-8")
res["ciclo_diario"] = {
    "dias_baixos": len(baixos), "q_dia_limite_m3s": round(float(bons["mean"].quantile(0.3)), 2),
    "amplitude_ciclo_medio_pct": round(float(100 * (ciclo.max() - ciclo.min())), 2),
    "hora_max": int(ciclo.idxmax()), "hora_min": int(ciclo.idxmin()),
    "acf_dq_24h": round(float(dq.autocorr(24)), 3), "acf_dq_12h": round(float(dq.autocorr(12)), 3),
    "amplitude_ciclo_medio_barramento_cm": round(float(ciclob.max() - ciclob.min()), 2),
}
print(json.dumps(res, ensure_ascii=False, indent=1))
(SAIDA / "pulsos_diario_diel.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
print((100 * (ciclo - 1)).round(2).to_string())
