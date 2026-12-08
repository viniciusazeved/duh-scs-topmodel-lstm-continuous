"""Números finais citados no LEIA-ME, recalculados das saídas (saida/resumo_numeros.csv)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from series import SAIDA, horaria_portao  # noqa: E402

ev = pd.read_csv(SAIDA / "pulsos_eventos_media_horaria.csv")
mk = pd.read_csv(SAIDA / "pulsos_mascara_horaria.csv", parse_dates=["hora_local"])
q = mk.set_index("hora_local").vazao_m3s
qi = mk.set_index("hora_local").vazao_interpolada_m3s
m_all = mk.mascara_todos.to_numpy()
m_sem = mk.mascara_sem_chuva.to_numpy()


def nse(o: pd.Series, s: pd.Series) -> float:
    ok = o.notna() & s.notna()
    return float(1 - ((o[ok] - s[ok]) ** 2).sum() / ((o[ok] - o[ok].mean()) ** 2).sum())


qi_sem = q.copy()
qi_sem[m_sem] = qi[m_sem]
perda_todos = 1 - nse(q, qi)
perda_sem = 1 - nse(q, qi_sem)

hor = pd.read_parquet(SAIDA.parent.parent / "dados" / "derivados" / "horario.parquet")
g = hor[hor.codigo == "62776800"].copy()
g["t"] = (g.hora - pd.Timedelta(hours=3)).dt.tz_localize(None)
g = g.set_index("t").sort_index()
jan = g.loc["2017-03-12 23:00":"2017-04-05 11:00"]
regra_portao = int(((jan.cota_cm < 80) | (jan.cota_cm > 400)).sum())
fora_regra = int(((jan.cota_cm >= 80) & (jan.cota_cm <= 400)).sum())

# cauda baixa da curva de permanência: quanto dela é vale de manobra (o FLV usa o mínimo observado do trecho baixo)
qv = q[q.notna()]
mv = pd.Series(m_all, index=q.index)[q.notna()]
cauda = {}
for p in (0.001, 0.01, 0.05):
    lim = qv.quantile(p)
    sel = qv <= lim
    cauda[f"pct_horas_em_mascara_abaixo_do_percentil_{p * 100:g}"] = round(100 * float(mv[sel].mean()), 1)
minimos = []
for a in range(2017, 2024):
    qa = qv[qv.index.year == a]
    t = qa.idxmin()
    minimos.append({"ano": a, "q_min": float(qa.min()), "hora": t, "em_mascara": bool(mv[t])})
mins = pd.DataFrame(minimos)
mins.to_csv(SAIDA / "minimos_anuais_e_mascara.csv", index=False, encoding="utf-8")
print(mins.to_string())
qs = qv[~mv]
print("mínimo anual sem as horas de máscara:", qs.groupby(qs.index.year).min().round(2).to_dict())

linhas = {
    **cauda,
    "anos_com_minimo_em_mascara": int(mins.em_mascara.sum()),
    "eventos_media_horaria": len(ev),
    "eventos_sem_chuva_1mm": int(ev.sem_chuva_1mm.sum()),
    "eventos_sem_chuva_5mm": int(ev.sem_chuva_5mm.sum()),
    "dias_com_evento": int(ev.dia_local.nunique()),
    "horas_validas_2017_2023": int(q.notna().sum()),
    "horas_mascara_todos": int((m_all & q.notna().to_numpy()).sum()),
    "horas_mascara_sem_chuva": int((m_sem & q.notna().to_numpy()).sum()),
    "eventos_manobra": int((ev.classe == "manobra").sum()),
    "eventos_indefinido": int((ev.classe == "indefinido").sum()),
    "eventos_sensor": int((ev.classe == "sensor").sum()),
    "eventos_set_a_dez": int(ev.mes.between(9, 12).sum()),
    "eventos_7h_18h": int(ev.hora_local.between(7, 18).sum()),
    "perda_nse_todos_os_pulsos": round(perda_todos, 5),
    "perda_nse_so_sem_chuva": round(perda_sem, 5),
    "fracao_da_perda_nos_eventos_com_chuva_pct": round(100 * (perda_todos - perda_sem) / perda_todos, 1),
    "volume_liquido_total_eventos_hm3": round(float(ev.volume_liquido_m3.sum()) / 1e6, 3),
    "volume_total_alvo_2017_2023_hm3": round(float(q.sum() * 3600 / 1e6), 1),
    "janela_defeito_2017_horas": len(jan),
    "janela_defeito_2017_regra_portao": regra_portao,
    "janela_defeito_2017_horas_que_a_regra_deixa": fora_regra,
    "q_media_alvo_2017_2023_m3s": round(float(q.mean()), 2),
}
pd.Series(linhas).to_csv(SAIDA / "resumo_numeros.csv", header=["valor"], encoding="utf-8")
print(json.dumps(linhas, ensure_ascii=False, indent=1))
