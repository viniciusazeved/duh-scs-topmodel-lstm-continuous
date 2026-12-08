"""Numeros descritivos da secao 2 (Dados) da nova versao do P1.

Le os h5 novos (Preto V2c_P em UTC, 182 unidades; Jacare-Guacu V2c3 em UTC, 137 unidades) e, antes,
reproduz no h5 do P1 submetido (245 unidades, vazao em hora local com rotulo de UTC) os numeros do
texto submetido (02_study_area_data.tex do commit 298ff44), para conferir que cada definicao foi
entendida. Grava ../numeros_dados.json com a origem de cada numero.

Definicoes (as do texto submetido, conferidas aqui na reproducao):
- Vazao: so as horas dos anos de estudo com vazao finita; na JG, as horas da mascara de pulsos de
  manobra (pulse_mask = 1) ficam fora de todas as estatisticas de vazao (media, mediana, Q95, pico,
  tempo de resposta, estiagem). Disponibilidade = horas com vazao finita / horas do calendario.
- Q95 = vazao excedida em 95% do tempo (percentil 5 das horas validas); Q90 = percentil 10.
- Vazao especifica = vazao media / area total (L s-1 km-2).
- Chuva da bacia por hora = media das unidades ponderada pela area (como o g35_totais_anuais.py que
  conferiu a errata A4); total anual = soma no ano civil em UTC; fracao de outubro a marco agregada =
  soma de out-mar / soma dos totais nos anos de estudo.
- ETP media = media, nas horas dos anos de estudo, da ETP ponderada pela area, vezes 24.
- CN, Tc e TWI medios = medias ponderadas pela area das unidades; S = 25400/CN - 254 (mm) do CN medio.
- Tempo de resposta da maior cheia: ver tempo_de_resposta(); varias leituras, para achar a que
  reproduz as "approximately eight hours" do texto submetido.

Uso: python -B descritivos_dados.py   (CPU; leitura leve dos h5)
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

NV = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
H5_PRETO = NV / "preto_dados" / "dataset_v2c" / "dataset_58585000_v2.h5"
H5_JG = NV / "jg_dados" / "dataset_v2c3" / "dataset_62776800_v2.h5"
H5_P1 = Path(r"D:\TTD_SCS_LSTM\ablacao_skill\data\dataset_58585000_telem.h5")
FOLDS_PRETO = NV / "preto_dados" / "dataset_v2c" / "folds" / "folds.json"
FOLDS_JG = NV / "jg_dados" / "dataset_v2c3" / "folds" / "folds.json"
SAIDA = NV / "texto_2026-12" / "numeros_dados.json"

OUT_MAR = [10, 11, 12, 1, 2, 3]


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 22), b""):
            h.update(bloco)
    return h.hexdigest()


def num(valor, origem: str, **extra):
    """Numero com a origem (arquivo, chave e conta)."""
    if isinstance(valor, (np.floating, np.integer)):
        valor = valor.item()
    d = {"valor": valor, "origem": origem}
    d.update(extra)
    return d


def carrega(caminho: Path) -> dict:
    """Junta train, val e test em ordem de tempo; medias ponderadas pela area ja por hora."""
    with h5py.File(caminho, "r") as f:
        area = f["ottobacia/area_km2"][:].astype(np.float64)
        w = area / area.sum()
        partes = []
        for split in ("train", "val", "test"):
            ts = f[f"{split}/timestamps"][:].astype(np.int64)
            q = f[f"{split}/streamflow"][:].astype(np.float64)
            p = f[f"{split}/precipitation"][:]
            pet = f[f"{split}/pet"][:]
            pm = f[f"{split}/pulse_mask"][:] if f"{split}/pulse_mask" in f else np.zeros(len(ts), np.uint8)
            p_bacia = p.astype(np.float64) @ w
            vazia = np.isnan(p).all(axis=1)
            p_max_unid = np.where(vazia, np.nan, np.nanmax(np.where(vazia[:, None], 0.0, p), axis=1)).astype(np.float64)
            pet_bacia = pet.astype(np.float64) @ w
            partes.append((ts, q, p_bacia, p_max_unid, pet_bacia, pm.astype(bool)))
            del p, pet
        est = {
            "area": area,
            "cn": f["ottobacia/cn_2022"][:].astype(np.float64),
            "tc": f["ottobacia/tc_base_h"][:].astype(np.float64),
            "tc_manning": f["ottobacia/tc_manning_h"][:].astype(np.float64),
            "twi_mean": f["ottobacia/twi_mean"][:].astype(np.float64) if "ottobacia/twi_mean" in f else None,
            "twi_dist": f["ottobacia/twi_dist"][:].astype(np.float64) if "ottobacia/twi_dist" in f else None,
            "twi_centers": f["ottobacia/twi_centers"][:].astype(np.float64) if "ottobacia/twi_centers" in f else None,
            "attrs": {k: (v.item() if hasattr(v, "item") else str(v)) for k, v in f.attrs.items()},
        }
    ts = np.concatenate([x[0] for x in partes])
    ordem = np.argsort(ts, kind="stable")
    d = {
        "ts": ts[ordem],
        "q": np.concatenate([x[1] for x in partes])[ordem],
        "p": np.concatenate([x[2] for x in partes])[ordem],
        "p_max_unid": np.concatenate([x[3] for x in partes])[ordem],
        "pet": np.concatenate([x[4] for x in partes])[ordem],
        "pulso": np.concatenate([x[5] for x in partes])[ordem],
    }
    passos = np.diff(d["ts"])
    d["grade_ok"] = bool(np.all(passos == 3600))
    d["dt"] = pd.to_datetime(d["ts"], unit="s", utc=True)
    d.update(est)
    return d


def horas_no_ano(a: int) -> int:
    return (366 if (a % 4 == 0 and (a % 100 != 0 or a % 400 == 0)) else 365) * 24


def tempo_de_resposta(dt, p, q, ok, janela_h=72, lim=0.1, folga_h=2):
    """Leituras do tempo de resposta da maior cheia (horas validas em ok).

    Pico: maior vazao valida. Na janela de janela_h horas antes do pico: hora de maior chuva da
    bacia (pico de chuva); inicio do pulso = primeira hora molhada (> lim mm/h) do bloco que contem o
    pico de chuva, tolerando ate folga_h horas secas; fim analogo. Dobra = primeira hora em que a
    vazao chega ao dobro da vazao da hora de referencia (inicio do pulso ou pico de chuva).
    """
    qv = np.where(ok, q, np.nan)
    ip = int(np.nanargmax(qv))
    ini = max(0, ip - janela_h)
    ipc = ini + int(np.nanargmax(p[ini:ip + 1]))
    k = ipc
    molhada = ipc
    while k > ini:
        k -= 1
        if p[k] > lim:
            molhada = k
        elif molhada - k > folga_h:
            break
    inicio = molhada
    k = ipc
    molhada = ipc
    while k < ip:
        k += 1
        if p[k] > lim:
            molhada = k
        elif k - molhada > folga_h:
            break
    fim = molhada
    idx = np.arange(inicio, fim + 1)
    centroide = float((p[idx] * idx).sum() / p[idx].sum())

    def q_ref(i):
        j = i
        while j >= 0 and not np.isfinite(qv[j]):
            j -= 1
        return qv[j]

    def dobra(i_ref):
        qr = q_ref(i_ref)
        for j in range(i_ref, ip + 1):
            if np.isfinite(qv[j]) and qv[j] >= 2 * qr:
                return j - i_ref, float(qr)
        return None, float(qr)

    d_ini, q_ini = dobra(inicio)
    d_pc, q_pc = dobra(ipc)
    return {
        "pico_m3s": float(qv[ip]),
        "pico_utc": str(dt[ip]),
        "pico_hora_local_utc_menos_3": str(dt[ip] - pd.Timedelta(hours=3)),
        "chuva_pico_mm_h": float(p[ipc]),
        "chuva_pico_utc": str(dt[ipc]),
        "pulso_inicio_utc": str(dt[inicio]),
        "pulso_fim_utc": str(dt[fim]),
        "pulso_total_mm": float(p[inicio:fim + 1].sum()),
        "q_no_inicio_m3s": q_ini,
        "q_no_pico_de_chuva_m3s": q_pc,
        "h_dobra_desde_inicio": d_ini,
        "h_dobra_desde_pico_de_chuva": d_pc,
        "h_pico_desde_inicio": ip - inicio,
        "h_pico_desde_pico_de_chuva": ip - ipc,
        "h_pico_desde_centroide": round(ip - centroide, 1),
        "parametros": {"janela_h": janela_h, "limiar_mm_h": lim, "folga_h": folga_h},
    }


def defasagem_correlacao(p, q, ok, max_lag=72):
    """Lag (h) da maior correlacao de Pearson entre chuva da bacia em t e vazao em t + lag."""
    melhores = []
    for lag in range(0, max_lag + 1):
        a = p[: len(p) - lag] if lag else p
        b = q[lag:]
        m = ok[lag:] & np.isfinite(b) & np.isfinite(a)
        if m.sum() < 100:
            melhores.append(np.nan)
            continue
        melhores.append(float(np.corrcoef(a[m], b[m])[0, 1]))
    arr = np.array(melhores)
    return int(np.nanargmax(arr)), float(np.nanmax(arr))


def descreve(d: dict, anos: list[int], nome_arq: str, usa_pulso: bool) -> dict:
    dt = d["dt"]
    ano = dt.year.values
    mes = dt.month.values
    no_estudo = np.isin(ano, anos)
    finita = np.isfinite(d["q"])
    pulso = d["pulso"] if usa_pulso else np.zeros_like(d["pulso"])
    ok = no_estudo & finita & ~pulso
    qv = d["q"][ok]
    area_tot = float(d["area"].sum())
    w = d["area"] / d["area"].sum()
    src = nome_arq

    # disponibilidade por ano
    disp = {}
    for a in anos:
        m = ano == a
        disp[str(a)] = {
            "horas_calendario": horas_no_ano(a),
            "horas_na_grade": int(m.sum()),
            "horas_com_vazao": int((m & finita).sum()),
            "horas_pulso_com_vazao": int((m & finita & pulso).sum()),
            "cobertura": round(float((m & finita).sum()) / horas_no_ano(a), 3),
            "q_media_m3s": round(float(np.nanmean(np.where(m & finita & ~pulso, d["q"], np.nan))), 2),
            "q95_m3s": round(float(np.nanpercentile(np.where(m & finita & ~pulso, d["q"], np.nan), 5)), 2),
            "q_media_jul_out_m3s": round(float(np.nanmean(np.where(m & finita & ~pulso & np.isin(mes, [7, 8, 9, 10]), d["q"], np.nan))), 2),
        }
    horas_cal = sum(horas_no_ano(a) for a in anos)
    n_fin = int((no_estudo & finita).sum())

    # eventos de pulso (blocos contiguos de pulse_mask = 1) nos anos de estudo
    pm = (d["pulso"] & no_estudo).astype(np.int8)
    n_eventos = int(((np.diff(np.concatenate([[0], pm])) == 1)).sum())

    # minima anual da media movel de 7 dias (medias diarias com pelo menos 20 h validas)
    s = pd.Series(np.where(ok, d["q"], np.nan), index=dt)
    diaria = s.resample("1D").agg(["mean", "count"])
    diaria.loc[diaria["count"] < 20, "mean"] = np.nan
    q7 = diaria["mean"].rolling(7, min_periods=7).mean()
    q7min = {str(a): round(float(q7[q7.index.year == a].min()), 2) for a in anos}

    # chuva
    tot = {}
    for a in sorted(set(ano)):
        m = ano == a
        t = float(np.nansum(d["p"][m]))
        om = float(np.nansum(d["p"][m & np.isin(mes, OUT_MAR)]))
        hf = int((m & np.isfinite(d["p"])).sum())
        tot[str(a)] = {"total_mm": round(t, 1), "horas": int(m.sum()), "horas_com_chuva_finita": hf, "completo": bool(hf == horas_no_ano(a)),
                       "frac_out_mar": round(om / t, 3) if t > 0 else None}
    tots = [tot[str(a)]["total_mm"] for a in anos]
    om_agg = sum(tot[str(a)]["total_mm"] * tot[str(a)]["frac_out_mar"] for a in anos) / sum(tots)
    i_min = int(np.argmin(tots))
    i_max = int(np.argmax(tots))

    # ETP
    pet_dia = float(d["pet"][no_estudo].mean() * 24)

    # estaticos
    cn_m = float((d["cn"] * w).sum())
    tc_m = float((d["tc"] * w).sum())
    est = {
        "area_total_km2_atributo": num(d["attrs"].get("area_total_km2"), f"{src}: atributo area_total_km2"),
        "area_soma_unidades_km2": num(round(area_tot, 2), f"{src}: soma de ottobacia/area_km2"),
        "n_unidades": num(int(len(d["area"])), f"{src}: comprimento de ottobacia/area_km2"),
        "area_media_unidade_km2": num(round(area_tot / len(d["area"]), 2), f"{src}: soma/n de ottobacia/area_km2"),
        "area_unidade_min_max_km2": num([round(float(d["area"].min()), 2), round(float(d["area"].max()), 2)], f"{src}: ottobacia/area_km2"),
        "cn_medio_ponderado": num(round(cn_m, 2), f"{src}: ottobacia/cn_2022 ponderado pela area"),
        "S_do_cn_medio_mm": num(round(25400.0 / cn_m - 254.0, 1), "25400/CN medio - 254"),
        "tc_medio_ponderado_h": num(round(tc_m, 2), f"{src}: ottobacia/tc_base_h ponderado pela area"),
        "tc_min_max_h": num([round(float(d["tc"].min()), 2), round(float(d["tc"].max()), 2)], f"{src}: ottobacia/tc_base_h"),
    }
    if d["twi_mean"] is not None:
        est["twi_medio_ponderado"] = num(round(float((d["twi_mean"] * w).sum()), 2), f"{src}: ottobacia/twi_mean ponderado pela area")
        hist = (d["twi_dist"] * d["twi_centers"][None, :]).sum(axis=1) / d["twi_dist"].sum(axis=1)
        est["twi_medio_pelo_histograma"] = num(round(float((hist * w).sum()), 2), f"{src}: ottobacia/twi_dist x twi_centers, ponderado pela area (conferencia)")
        est["twi_centros_min_max"] = num([round(float(d["twi_centers"].min()), 2), round(float(d["twi_centers"].max()), 2)], f"{src}: ottobacia/twi_centers")

    resp = tempo_de_resposta(dt, d["p"], d["q"], ok)
    resp_05 = tempo_de_resposta(dt, d["p"], d["q"], ok, lim=0.5)
    resp_240 = tempo_de_resposta(dt, d["p"], d["q"], ok, janela_h=240)
    lag, rho = defasagem_correlacao(d["p"], d["q"], ok, max_lag=240)

    # indice de Richards-Baker nas medias diarias (dia local UTC-3, >= 20 h usadas)
    sl = pd.Series(np.where(ok, d["q"], np.nan), index=dt - pd.Timedelta(hours=3))
    dl = sl.resample("1D").agg(["mean", "count"])
    qd = dl.loc[dl["count"] >= 20, "mean"]
    qd = qd.reindex(pd.date_range(qd.index.min(), qd.index.max(), freq="1D"))
    dif = qd.diff().abs()
    par = dif.notna()
    rb = float(dif[par].sum() / qd[par].sum())

    return {
        "anos_de_estudo": anos,
        "grade_horaria_continua": d["grade_ok"],
        "grade_inicio_utc": str(dt[0]),
        "grade_fim_utc": str(dt[-1]),
        "estaticos": est,
        "vazao": {
            "horas_calendario": num(horas_cal, "horas dos anos civis de estudo"),
            "horas_com_vazao": num(n_fin, f"{src}: streamflow finita nos anos de estudo"),
            "horas_pulso_com_vazao": num(int((no_estudo & finita & pulso).sum()), f"{src}: pulse_mask = 1 com vazao finita"),
            "eventos_de_pulso": num(n_eventos, f"{src}: blocos contiguos de pulse_mask = 1 nos anos de estudo"),
            "horas_usadas": num(int(ok.sum()), "vazao finita e fora da mascara de pulsos"),
            "disponibilidade_global": num(round(n_fin / horas_cal, 3), "horas com vazao / horas do calendario"),
            "disponibilidade_media_anual": num(round(float(np.mean([disp[str(a)]["cobertura"] for a in anos])), 3), "media das coberturas anuais"),
            "media_m3s": num(round(float(qv.mean()), 2), "media das horas usadas"),
            "mediana_m3s": num(round(float(np.median(qv)), 2), "mediana das horas usadas"),
            "q95_m3s": num(round(float(np.percentile(qv, 5)), 2), "percentil 5 das horas usadas (vazao excedida em 95% do tempo)"),
            "q90_m3s": num(round(float(np.percentile(qv, 10)), 2), "percentil 10 das horas usadas"),
            "especifica_L_s_km2": num(round(float(qv.mean()) / area_tot * 1000, 1), "media / soma das areas x 1000"),
            "maxima_m3s": num(round(float(qv.max()), 1), "maior vazao horaria usada"),
            "por_ano": disp,
            "q7_minima_anual_m3s": num(q7min, "minimo anual da media movel de 7 dias das medias diarias (dias com >= 20 h usadas)"),
            "tempo_de_resposta_maior_cheia": num(resp, "tempo_de_resposta(): limiar de chuva 0,1 mm/h"),
            "tempo_de_resposta_maior_cheia_lim05": num(resp_05, "tempo_de_resposta(): limiar de chuva 0,5 mm/h"),
            "tempo_de_resposta_maior_cheia_janela240": num(resp_240, "tempo_de_resposta(): janela de 240 h antes do pico"),
            "defasagem_correlacao_h": num({"lag_h": lag, "r": round(rho, 3)}, "lag de maior correlacao entre chuva da bacia (t) e vazao (t + lag), horas usadas, 0 a 240 h"),
            "richards_baker_diario": num(round(rb, 3), "indice de Richards-Baker nas medias diarias (dia local UTC-3, dias com >= 20 h usadas; pares de dias consecutivos)"),
        },
        "chuva": {
            "totais_anuais": num(tot, f"{src}: soma anual (UTC) da chuva da bacia ponderada pela area"),
            "media_anual_mm": num(round(float(np.mean(tots)), 1), "media dos totais dos anos de estudo"),
            "min_mm_ano": num([tots[i_min], anos[i_min]], "menor total anual dos anos de estudo"),
            "max_mm_ano": num([tots[i_max], anos[i_max]], "maior total anual dos anos de estudo"),
            "frac_out_mar_agregada": num(round(om_agg, 3), "soma out-mar / soma dos totais, anos de estudo"),
            "max_horaria_bacia_mm_h": num(round(float(np.nanmax(d["p"][no_estudo])), 1), "maior chuva horaria da bacia (ponderada) nos anos de estudo"),
            "max_horaria_unidade_mm_h": num(round(float(np.nanmax(d["p_max_unid"][no_estudo])), 1), "maior chuva horaria de uma unidade nos anos de estudo"),
        },
        "etp": {
            "media_mm_dia": num(round(pet_dia, 2), f"{src}: pet ponderada pela area, media das horas dos anos de estudo x 24"),
            "media_horaria_bruta": round(float(d["pet"][no_estudo].mean()), 4),
        },
    }


def folds(caminho: Path) -> dict:
    j = json.loads(caminho.read_text(encoding="utf-8"))
    out = {"regra": j.get("regra"), "folds": {}}
    for ano, f in j["folds"].items():
        out["folds"][ano] = {
            s: {"anos": f[s]["anos"], "horas_com_vazao": f[s]["horas_com_vazao"],
                "horas_pulso_com_vazao": f[s].get("horas_pulso_com_vazao"),
                "q_media_m3s": round(f[s]["q_media_m3s"], 2)}
            for s in ("test", "val", "train")
        }
    return out


def main():
    agora = datetime.now().astimezone().isoformat(timespec="seconds")
    fontes = {}
    for nome, c in (("h5_P1_submetido", H5_P1), ("h5_preto_v2c", H5_PRETO), ("h5_jg_v2c3", H5_JG),
                    ("folds_preto", FOLDS_PRETO), ("folds_jg", FOLDS_JG)):
        fontes[nome] = {"arquivo": str(c), "sha256": sha256(c)}
        print(nome, fontes[nome]["sha256"][:12])

    d = carrega(H5_P1)
    p1 = descreve(d, [2021, 2022, 2023, 2024, 2025], "dataset_58585000_telem.h5 (P1)", usa_pulso=False)
    p1["texto_submetido"] = {
        "disponibilidade": "approximately 92%", "media": 66.6, "especifica": 21.4, "mediana": 48.8,
        "q95": 22.9, "pico": "440.1 em 2 Nov 2021", "resposta": "more than doubling within approximately eight hours",
        "chuva": "approximately 1,500 mm/yr; 995 mm (2025) a 1,827 mm; nearly 80% out-mar",
        "etp": "approximately 3.6 mm/day", "cn": "63, S = 149 mm", "tc": "9.5 h", "unidades": "245, 12.7 km2"}
    del d
    d = carrega(H5_PRETO)
    preto = descreve(d, [2021, 2022, 2023, 2024, 2025], "dataset_58585000_v2.h5", usa_pulso=True)
    preto["chuva"]["lead_in_2020_mm"] = preto["chuva"]["totais_anuais"]["valor"]["2020"]
    del d
    d = carrega(H5_JG)
    jg = descreve(d, list(range(2017, 2024)), "dataset_62776800_v2.h5", usa_pulso=True)
    jg["atributos_h5"] = {k: d["attrs"][k] for k in ("defeito_2017", "convencao_vazao", "pulsos") if k in d["attrs"]}
    del d

    saida = {
        "gerado_em": agora,
        "script": str(Path(__file__).resolve()),
        "fontes": fontes,
        "nota": ("Na JG, as horas da mascara de pulsos de manobra (pulse_mask) ficam fora de todas as "
                 "estatisticas de vazao; no Preto a mascara e vazia em 2021 a 2025. Chuva e ETP usam todas as horas."),
        "reproducao_P1_submetido": p1,
        "preto": preto,
        "jg": jg,
        "folds_preto": folds(FOLDS_PRETO),
        "folds_jg": folds(FOLDS_JG),
    }
    SAIDA.write_text(json.dumps(saida, ensure_ascii=False, indent=1), encoding="utf-8")
    print("gravado", SAIDA)

    for nome, r in (("P1", p1), ("PRETO", preto), ("JG", jg)):
        v = r["vazao"]
        c = r["chuva"]
        e = r["estaticos"]
        print(f"\n== {nome}")
        print(" unidades", e["n_unidades"]["valor"], "area", e["area_soma_unidades_km2"]["valor"], "media", e["area_media_unidade_km2"]["valor"])
        print(" disp", v["disponibilidade_global"]["valor"], v["disponibilidade_media_anual"]["valor"], "horas", v["horas_com_vazao"]["valor"], "usadas", v["horas_usadas"]["valor"], "pulso", v["horas_pulso_com_vazao"]["valor"], "eventos", v["eventos_de_pulso"]["valor"])
        print(" Q media", v["media_m3s"]["valor"], "esp", v["especifica_L_s_km2"]["valor"], "mediana", v["mediana_m3s"]["valor"], "Q95", v["q95_m3s"]["valor"], "Q90", v["q90_m3s"]["valor"], "max", v["maxima_m3s"]["valor"])
        tr = v["tempo_de_resposta_maior_cheia"]["valor"]
        print(" cheia", tr["pico_m3s"], tr["pico_utc"], "| chuva pico", tr["chuva_pico_utc"], tr["chuva_pico_mm_h"], "| pulso", tr["pulso_inicio_utc"], tr["pulso_fim_utc"], tr["pulso_total_mm"])
        print("  dobra desde inicio", tr["h_dobra_desde_inicio"], "desde pico de chuva", tr["h_dobra_desde_pico_de_chuva"], "| pico desde inicio", tr["h_pico_desde_inicio"], "desde pico chuva", tr["h_pico_desde_pico_de_chuva"], "desde centroide", tr["h_pico_desde_centroide"])
        tr = v["tempo_de_resposta_maior_cheia_lim05"]["valor"]
        print("  (lim 0,5) inicio", tr["pulso_inicio_utc"], "dobra desde inicio", tr["h_dobra_desde_inicio"], "pico desde inicio", tr["h_pico_desde_inicio"])
        tr = v["tempo_de_resposta_maior_cheia_janela240"]["valor"]
        print("  (janela 240) chuva pico", tr["chuva_pico_utc"], tr["chuva_pico_mm_h"], "pulso", tr["pulso_inicio_utc"], tr["pulso_fim_utc"], tr["pulso_total_mm"], "dobra desde pico chuva", tr["h_dobra_desde_pico_de_chuva"], "pico desde pico chuva", tr["h_pico_desde_pico_de_chuva"], "desde centroide", tr["h_pico_desde_centroide"])
        print(" defasagem corr", v["defasagem_correlacao_h"]["valor"], "RB", v["richards_baker_diario"]["valor"])
        print(" chuva", {a: (x["total_mm"], x["frac_out_mar"]) for a, x in c["totais_anuais"]["valor"].items()})
        print("  media", c["media_anual_mm"]["valor"], "min", c["min_mm_ano"]["valor"], "max", c["max_mm_ano"]["valor"], "out-mar", c["frac_out_mar_agregada"]["valor"], "max h bacia", c["max_horaria_bacia_mm_h"]["valor"], "max h unid", c["max_horaria_unidade_mm_h"]["valor"])
        print(" etp mm/dia", r["etp"]["media_mm_dia"]["valor"], "bruta", r["etp"]["media_horaria_bruta"])
        print(" cn", e["cn_medio_ponderado"]["valor"], "S", e["S_do_cn_medio_mm"]["valor"], "tc", e["tc_medio_ponderado_h"]["valor"], e["tc_min_max_h"]["valor"], "twi", e.get("twi_medio_ponderado", {}).get("valor"), e.get("twi_medio_pelo_histograma", {}).get("valor"))
        print(" por ano", {a: (x["cobertura"], x["q_media_m3s"], x["q95_m3s"], x["q_media_jul_out_m3s"]) for a, x in v["por_ano"].items()})
        print(" q7min", v["q7_minima_anual_m3s"]["valor"])


if __name__ == "__main__":
    main()
