"""Pulsos rápidos no 62776800 de 2017 a 2023: detecção, chuva, confirmação nos vizinhos, volume diário e máscara.

Série principal: vazão horária média do portão (média das leituras de 15 min na hora). Para comparação, a mesma regra
na vazão instantânea da hora cheia (HH:00, como no CaBRA_H). Detector e parâmetros em pulsos_comum.py.

Regras de leitura de cada evento (fixadas antes de rodar):
- chuva: soma de chuva telemétrica de cada posto aprovado em u10 de 48 h antes do início da máscara ao fim dela;
  chuva areal convencional dos dias (7 h a 7 h) que cruzam essa janela. Evento sem chuva: maior soma telemétrica
  abaixo de 1 mm e maior areal diária abaixo de 1 mm. Sensibilidade: 5 mm.
- confirmação no 62776780 (jusante da CGH, a 280 m), primeira versão, escrita antes de rodar: excursão no mesmo
  sentido de pelo menos 25% (razão >= 1,25 no pulso ou <= 0,80 no vale) entre a vazão do 62776780 na máscara e a
  mediana dele nas 6 h antes. O 62776780 saiu da escala no portão, mas o tempo dos pulsos dele continua informativo.
- segunda versão, acrescentada depois da primeira rodada (registrado no LEIA-ME): na leitura de 15 min de set/2019 o
  sensor do 62776780 fica preso em 113 cm (15,5 m³/s) nos vales, o que corta a amplitude e fazia vales confirmados no
  tempo caírem como "sensor". A confirmação passa a ser pelo tempo: correlação de Pearson >= 0,7 entre as vazões
  horárias do alvo e do 62776780 na máscara com 2 h de folga de cada lado (pelo menos 5 pares).
- barramento (62776750): amplitude da cota na máscara com 2 h de folga de cada lado; manobra se >= 10 cm.
- classe: manobra, se o barramento varia 10 cm ou mais ou se o 62776780 acompanha (correlação >= 0,7); sensor, se o
  62776780 tem pelo menos 5 pares e correlação abaixo de 0,3 e o barramento varia menos de 5 cm (ou está sem dado);
  indefinido, nos outros casos. A classe da primeira versão fica na coluna classe_v1.
- montante: evento detectado pela mesma regra no 62776580 de 12 h antes do início da máscara ao fim dela; jusante:
  evento no 62780700 do início da máscara a 24 h depois do fim.
- volume: vazão da máscara trocada pela interpolação linear entre as horas válidas logo antes e logo depois;
  diferença de volume do evento e da média do dia local.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pulsos_comum import eventos, nucleos  # noqa: E402
from series import (SAIDA, chuva_conv_areal, chuva_tel_horaria, cota_barramento_gp, horaria_portao,  # noqa: E402
                    horaria_publica, instantanea, quinze_min)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 300)

J, MARGEM = 3, 1
LIM_CHUVA = 1.0


def mascara_de(ev: pd.DataFrame, n: int) -> np.ndarray:
    m = np.zeros(n, bool)
    for a, b in zip(ev.m0, ev.m1):
        m[a:b + 1] = True
    return m


def interpola(q: pd.Series, mask: np.ndarray) -> pd.Series:
    qi = q.copy()
    qi[mask] = np.nan
    return qi.interpolate(method="time", limit_area="inside").where(mask, q)


def excursao(s: pd.Series, a: int, b: int, sentido: str) -> float:
    base = s.iloc[max(a - 6, 0):a].median()
    w = s.iloc[a:b + 1]
    if not np.isfinite(base) or base <= 0 or w.notna().sum() == 0:
        return np.nan
    return float(w.max() / base) if sentido == "pos" else float(w.min() / base)


def janela_tem_evento(evs: pd.DataFrame, a: int, b: int) -> bool:
    if evs is None or len(evs) == 0:
        return False
    return bool(((evs.m1 >= a) & (evs.m0 <= b)).any())


def le_eventos(nome: str, q: pd.Series, viz: dict, chuva_tel: pd.DataFrame, conv: pd.DataFrame,
               cota_b: pd.Series) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    nc = nucleos(q, J)
    ev = eventos(nc, J, MARGEM)
    n = len(q)
    mask = mascara_de(ev, n)
    qi = interpola(q, mask)
    idx = q.index
    linhas = []
    for k, r in ev.reset_index(drop=True).iterrows():
        a, b, m0, m1 = int(r.i0), int(r.i1), int(r.m0), int(r.m1)
        w = q.iloc[m0:m1 + 1]
        base = q.iloc[max(m0 - 6, 0):m0].median()
        tipo = "pulso e vale" if (r.n_pos and r.n_neg) else ("pulso" if r.n_pos else "vale")
        t_a, t_m0, t_m1 = idx[a], idx[m0], idx[m1]
        # chuva
        j0, j1 = t_m0 - pd.Timedelta(hours=48), t_m1 + pd.Timedelta(hours=1)
        ct = chuva_tel.loc[(chuva_tel.index > j0) & (chuva_tel.index <= j1)]
        cont = ct.notna().sum()
        somas = ct.sum(min_count=1)[cont >= 0.8 * len(ct)] if len(ct) else pd.Series(dtype=float)
        p_tel_max = float(somas.max()) if len(somas) else np.nan
        p_tel_med = float(somas.mean()) if len(somas) else np.nan
        d0 = (j0 - pd.Timedelta(hours=7)).normalize() + pd.Timedelta(days=1)
        d1 = (j1 - pd.Timedelta(hours=7)).normalize() + pd.Timedelta(days=1)
        cv = conv.loc[(conv.index >= d0) & (conv.index <= d1)]
        p_conv_max = float(cv.p_areal_mm.max()) if len(cv) else np.nan
        p_conv_posto = float(cv.p_max_posto_mm.max()) if len(cv) else np.nan
        tel_ok = np.isfinite(p_tel_max)
        sem1 = (np.isfinite(p_conv_max) and p_conv_max < LIM_CHUVA) and ((not tel_ok) or p_tel_max < LIM_CHUVA)
        sem5 = (np.isfinite(p_conv_max) and p_conv_max < 5) and ((not tel_ok) or p_tel_max < 5)
        # vizinhos
        sentido = "pos" if r.n_pos >= r.n_neg else "neg"
        e780 = excursao(viz["62776780"], m0, m1, sentido)
        conf780 = bool(np.isfinite(e780) and ((sentido == "pos" and e780 >= 1.25) or
                                               (sentido == "neg" and e780 <= 0.80)))
        quieto780 = bool(np.isfinite(e780) and 0.90 <= e780 <= 1.10)
        cb = cota_b.iloc[max(m0 - 2, 0):m1 + 3]
        amp_b = float(cb.max() - cb.min()) if cb.notna().sum() >= 2 else np.nan
        manobra_b = bool(np.isfinite(amp_b) and amp_b >= 10)
        if manobra_b or conf780:
            classe_v1 = "manobra"
        elif quieto780 and (not np.isfinite(amp_b) or amp_b < 5):
            classe_v1 = "sensor"
        else:
            classe_v1 = "indefinido"
        par = pd.DataFrame({"a": q.iloc[max(m0 - 2, 0):m1 + 3], "b": viz["62776780"].iloc[max(m0 - 2, 0):m1 + 3]})
        par = par.dropna()
        r780 = float(par.a.corr(par.b)) if len(par) >= 5 and par.b.std() > 0 and par.a.std() > 0 else np.nan
        if len(par) >= 5 and par.b.std() == 0:
            r780 = 0.0
        acompanha = bool(np.isfinite(r780) and r780 >= 0.7)
        if manobra_b or acompanha:
            classe = "manobra"
        elif len(par) >= 5 and np.isfinite(r780) and r780 < 0.3 and (not np.isfinite(amp_b) or amp_b < 5):
            classe = "sensor"
        else:
            classe = "indefinido"
        mont = janela_tem_evento(viz["ev_62776580"], m0 - 12, m1)
        jus = janela_tem_evento(viz["ev_62780700"], m0, m1 + 24)
        mont_cgh = {c: janela_tem_evento(viz[f"ev_{c}"], m0 - 48, m1) for c in ("62776450", "62761250", "62760044")}
        # volume
        dv = (w - qi.iloc[m0:m1 + 1]) * 3600
        dia = t_a.normalize()
        sel = (idx >= dia) & (idx < dia + pd.Timedelta(days=1))
        qd_obs = q[sel].mean()
        qd_int = qi[sel].mean()
        linhas.append({
            "evento": k + 1, "serie": nome, "inicio_pico_local": t_a, "fim_pico_local": idx[b],
            "inicio_mascara_local": t_m0, "fim_mascara_local": t_m1,
            "horas_mascara": int(w.notna().sum()), "tipo": tipo, "n_horas_pico": int(r.n_pos),
            "n_horas_vale": int(r.n_neg), "q_base_m3s": base, "q_max_m3s": float(w.max()), "q_min_m3s": float(w.min()),
            "fator": float(max(w.max() / base, base / w.min())) if base and np.isfinite(base) else np.nan,
            "ano": t_a.year, "mes": t_a.month, "hora_local": t_a.hour, "dia_semana": t_a.day_of_week,
            "chuva_tel_max_48h_mm": p_tel_max, "chuva_tel_media_48h_mm": p_tel_med,
            "postos_tel": int((cont >= 0.8 * len(ct)).sum()) if len(ct) else 0,
            "chuva_conv_areal_max_mm": p_conv_max, "chuva_conv_posto_max_mm": p_conv_posto,
            "sem_chuva_1mm": bool(sem1), "sem_chuva_5mm": bool(sem5),
            "razao_62776780": e780, "confirma_62776780_v1": conf780, "correlacao_62776780": r780,
            "pares_62776780": len(par), "acompanha_62776780": acompanha, "amplitude_barramento_cm": amp_b,
            "manobra_barramento": manobra_b, "classe_v1": classe_v1, "classe": classe,
            "evento_62776580_12h_antes": mont, "evento_62780700_24h_depois": jus,
            **{f"evento_{c}_48h_antes": v for c, v in mont_cgh.items()},
            "volume_liquido_m3": float(dv.sum()), "volume_acima_m3": float(dv[dv > 0].sum()),
            "volume_abaixo_m3": float(dv[dv < 0].sum()), "dia_local": dia.date(),
            "q_dia_obs_m3s": qd_obs, "q_dia_interp_m3s": qd_int,
            "dq_dia_pct": float(100 * (qd_obs - qd_int) / qd_int) if qd_int else np.nan,
        })
    return pd.DataFrame(linhas), mask, qi


def nse(obs: pd.Series, sim: pd.Series) -> float:
    ok = obs.notna() & sim.notna()
    o, s = obs[ok], sim[ok]
    return float(1 - ((o - s) ** 2).sum() / ((o - o.mean()) ** 2).sum())


def main() -> None:
    hm = horaria_portao("62776800").vazao_m3s
    hi = instantanea("62776800")
    viz = {"62776780": horaria_portao("62776780").vazao_m3s}
    contagem = []
    for c in ("62776580", "62780700", "62776780"):
        s = horaria_portao(c).vazao_m3s
        viz[f"ev_{c}"] = eventos(nucleos(s, J), J, MARGEM)
        contagem.append({"codigo": c, "fonte": "portão (média horária)", "horas_validas": int(s.notna().sum()),
                         "eventos": len(viz[f"ev_{c}"])})
    for c in ("62776450", "62761250", "62760044"):
        s = horaria_publica(c)
        viz[f"ev_{c}"] = eventos(nucleos(s, J), J, MARGEM)
        contagem.append({"codigo": c, "fonte": "serviço público (média horária)", "horas_validas": int(s.notna().sum()),
                         "eventos": len(viz[f"ev_{c}"])})
    ct = chuva_tel_horaria()
    conv = chuva_conv_areal()
    cb = cota_barramento_gp()

    resultados = {}
    for nome, q in (("media_horaria", hm), ("instantanea", hi)):
        ev, mask, qi = le_eventos(nome, q, viz, ct, conv, cb)
        ev.to_csv(SAIDA / f"pulsos_eventos_{nome}.csv", index=False, encoding="utf-8")
        contagem.append({"codigo": "62776800", "fonte": f"alvo, {nome}", "horas_validas": int(q.notna().sum()),
                         "eventos": len(ev)})
        sem = ev[ev.sem_chuva_1mm]
        mask_sem = mascara_de(sem.rename(columns={}).assign(
            m0=[q.index.get_loc(t) for t in sem.inicio_mascara_local],
            m1=[q.index.get_loc(t) for t in sem.fim_mascara_local]), len(q)) if len(sem) else np.zeros(len(q), bool)
        valid = q.notna().to_numpy()
        qi_sem = interpola(q, mask_sem)
        r = {
            "eventos": len(ev), "eventos_sem_chuva_1mm": int(ev.sem_chuva_1mm.sum()),
            "eventos_sem_chuva_5mm": int(ev.sem_chuva_5mm.sum()),
            "horas_validas": int(valid.sum()), "horas_mascara": int((mask & valid).sum()),
            "horas_mascara_sem_chuva": int((mask_sem & valid).sum()),
            "pct_horas_mascara": round(100 * (mask & valid).sum() / valid.sum(), 3),
            "pct_horas_mascara_sem_chuva": round(100 * (mask_sem & valid).sum() / valid.sum(), 3),
            "classe": ev.classe.value_counts().to_dict(),
            "classe_sem_chuva": sem.classe.value_counts().to_dict(),
            "classe_v1": ev.classe_v1.value_counts().to_dict(),
            "tipo": ev.tipo.value_counts().to_dict(),
            "confirma_62776780_v1": int(ev.confirma_62776780_v1.sum()),
            "razao_62776780_com_dado": int(ev.razao_62776780.notna().sum()),
            "acompanha_62776780": int(ev.acompanha_62776780.sum()),
            "correlacao_62776780_com_dado": int(ev.correlacao_62776780.notna().sum()),
            "volume_liquido_total_hm3": round(float(ev.volume_liquido_m3.sum()) / 1e6, 4),
            "volume_acima_total_hm3": round(float(ev.volume_acima_m3.sum()) / 1e6, 4),
            "pct_eventos_7h_18h": round(100 * float(ev.hora_local.between(7, 18).mean()), 1),
            "manobra_barramento": int(ev.manobra_barramento.sum()),
            "barramento_com_dado": int(ev.amplitude_barramento_cm.notna().sum()),
            "evento_62776580_12h_antes": int(ev.evento_62776580_12h_antes.sum()),
            "evento_62780700_24h_depois": int(ev.evento_62780700_24h_depois.sum()),
            "evento_cgh_montante_48h_antes": {c: int(ev[f"evento_{c}_48h_antes"].sum())
                                              for c in ("62776450", "62761250", "62760044")},
            "dq_dia_pct_abs_mediana": round(float(ev.dq_dia_pct.abs().median()), 2),
            "dq_dia_pct_abs_p90": round(float(ev.dq_dia_pct.abs().quantile(0.9)), 2),
            "dq_dia_pct_abs_max": round(float(ev.dq_dia_pct.abs().max()), 2),
            "volume_liquido_mediano_m3": round(float(ev.volume_liquido_m3.median()), 0),
            "volume_acima_mediano_m3": round(float(ev.volume_acima_m3.median()), 0),
            "nse_teto_sem_mascara": round(nse(q, qi), 4),
            "nse_teto_sem_mascara_so_sem_chuva": round(nse(q, qi_sem), 4),
            "nse_teto_por_ano": {int(a): round(nse(q[q.index.year == a], qi[qi.index.year == a]), 4)
                                 for a in range(2017, 2024)},
        }
        resultados[nome] = r
        # máscara horária e resumos (só da série principal)
        if nome == "media_horaria":
            mk = pd.DataFrame({"hora_local": q.index, "hora_utc": q.index + pd.Timedelta(hours=3),
                               "vazao_m3s": q.values, "vazao_interpolada_m3s": qi.values,
                               "mascara_todos": mask & valid, "mascara_sem_chuva": mask_sem & valid})
            mk.to_csv(SAIDA / "pulsos_mascara_horaria.csv", index=False, encoding="utf-8")
            anos = pd.DataFrame({"ano": q.index.year, "valida": valid, "m": mask & valid, "ms": mask_sem & valid})
            ra = anos.groupby("ano").agg(horas_validas=("valida", "sum"), horas_mascara=("m", "sum"),
                                         horas_mascara_sem_chuva=("ms", "sum"))
            ra["eventos"] = ev.groupby("ano").size()
            ra["eventos_sem_chuva"] = sem.groupby("ano").size()
            ra["manobra"] = ev[ev.classe == "manobra"].groupby("ano").size()
            ra["pct_horas_mascara_sem_chuva"] = (100 * ra.horas_mascara_sem_chuva / ra.horas_validas).round(3)
            ra.fillna(0).astype({"eventos": int, "eventos_sem_chuva": int, "manobra": int}).to_csv(
                SAIDA / "pulsos_resumo_ano.csv", encoding="utf-8")
            rm = pd.DataFrame({"eventos": ev.groupby("mes").size(), "eventos_sem_chuva": sem.groupby("mes").size()})
            rm.reindex(range(1, 13)).fillna(0).astype(int).to_csv(SAIDA / "pulsos_resumo_mes.csv", encoding="utf-8")
            rh = pd.DataFrame({"eventos": ev.groupby("hora_local").size(),
                               "eventos_sem_chuva": sem.groupby("hora_local").size()})
            rh.reindex(range(24)).fillna(0).astype(int).to_csv(SAIDA / "pulsos_resumo_hora.csv", encoding="utf-8")
            print(ra.fillna(0).to_string())
            print(rm.reindex(range(1, 13)).fillna(0).astype(int).T.to_string())
            print(rh.reindex(range(24)).fillna(0).astype(int).T.to_string())
    # 15 min, só contagem
    q15 = quinze_min("62776800")
    e15 = eventos(nucleos(q15, 12), 12, 4)
    e15["ano"] = q15.index[e15.i0].year
    resultados["quinze_min"] = {"eventos": len(e15), "por_ano": e15.groupby("ano").size().to_dict(),
                                "leituras_validas": int(q15.notna().sum())}
    contagem.append({"codigo": "62776800", "fonte": "alvo, 15 min", "horas_validas": int(q15.notna().sum()) / 4,
                     "eventos": len(e15)})
    # variância de alta frequência: instantânea contra média horária
    ok = hm.notna() & hi.notna()
    resultados["nse_instantanea_vs_media"] = round(nse(hi[ok], hm[ok]), 4)
    pd.DataFrame(contagem).to_csv(SAIDA / "pulsos_postos_contagem.csv", index=False, encoding="utf-8")
    (SAIDA / "pulsos_resumo.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=1, default=str),
                                              "utf-8")
    print(json.dumps(resultados, ensure_ascii=False, indent=1, default=str))
    print(pd.DataFrame(contagem).to_string())


if __name__ == "__main__":
    main()
