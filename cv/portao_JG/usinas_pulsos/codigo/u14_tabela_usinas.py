"""Tabela dos aproveitamentos e barragens a montante do 62776800, com o nível observado e o volume que de fato varia.

Entradas: saida/sigel_caixa_todos.csv (SIGEL de hoje), saida/snisb_bacia.csv (SNISB, cópia do CaBRA_H de 28/04/2026),
fontes/siga_*/siga_diario_SP_*.json (SIGA de hoje), saida/niveis_reservatorios_*.csv (u08), saida/
pulsos_eventos_media_horaria.csv (área do lago da CGH Gavião Peixoto estimada pelos pulsos), série horária do alvo.

Saídas: saida/usinas_montante.csv, saida/barragens_snisb_montante.csv, saida/regularizacao_sazonal_broa.csv,
        saida/regularizacao_resumo.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from series import BASE, PUB, SAIDA, horaria_portao  # noqa: E402

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_colwidth", 40)

Q_MEDIA_CABRAH = 27.559855  # m³/s, regulacao_montante.parquet do CaBRA_H
Q_ANUAL_CABRAH = 869.127596  # hm³

sg = pd.read_csv(SAIDA / "sigel_caixa_todos.csv")
sg = sg[sg.dentro].copy()
siga = []
for arq in sorted(sorted((BASE / "fontes").glob("siga_*"))[-1].glob("siga_diario_SP_*.json")):
    siga += json.loads(arq.read_text("utf-8"))["result"]["records"]
siga = pd.DataFrame(siga)
siga["ceg_num"] = siga.CodCEG.str.extract(r"\.(\d{6})-")[0]
sg["ceg_num"] = sg.CEG.str.extract(r"(\d{6})-")[0]
sg = sg.merge(siga[["ceg_num", "DscFaseUsina", "MdaPotenciaOutorgadaKw", "DatEntradaOperacao",
                    "DscPropriRegimePariticipacao"]], on="ceg_num", how="left")
sn = pd.read_csv(SAIDA / "snisb_bacia.csv")
an = pd.read_csv(SAIDA / "niveis_reservatorios_anual.csv", dtype={"codigo": str})
an = an[an.ano.between(2017, 2023)]
# anos com mudança de referência do sensor (degrau de 2019-09-05) ficam fora das medianas de faixa
an = an[~((an.codigo.isin(["62761200", "62774500"])) & (an.ano == 2019))]

POSTO_BARR = {"Lobo": "62760043", "Santana": "62761200", "Chibarro": "62774500", "Gavião Peixoto": "62776750"}
SNISB_NOME = {"Lobo": "CGH Lobo - lobo", "Santana": "CGH Santana - Santana", "Chibarro": "CGH Chibarro - Chibarro",
              "Gavião Peixoto": "CGH Gavião Peixoto - Gavião Peixoto", "Socorro": "CGH Socorro - Socorro",
              "Monjolinho": "CGH Monjolinho - Monjolinho", "Salto Grande": "CGH Salto Grande - Salto Grande"}

# área do lago da CGH Gavião Peixoto: volume acima da base nos pulsos só positivos / amplitude da cota do barramento
ev = pd.read_csv(SAIDA / "pulsos_eventos_media_horaria.csv")
pp = ev[(ev.tipo == "pulso") & (ev.amplitude_barramento_cm >= 10)]
area_gp = (pp.volume_acima_m3 / (pp.amplitude_barramento_cm / 100) / 1e6)
area_gp_med = float(area_gp.median())

linhas = []
for _, r in sg.iterrows():
    nome = r.NOME
    cod = POSTO_BARR.get(nome)
    a = an[an.codigo == cod] if cod else an.iloc[0:0]
    sn_r = sn[sn.BAR_NM_NOME == SNISB_NOME.get(nome, "---")]
    area = r.AREA_NA_MAX_MONT if pd.notna(r.AREA_NA_MAX_MONT) and r.AREA_NA_MAX_MONT > 0 else np.nan
    fonte_area = "SIGEL" if np.isfinite(area) else ""
    if nome == "Gavião Peixoto":
        area, fonte_area = area_gp_med, "estimada pelos pulsos (volume / queda da cota)"
    saz = float(a.faixa_media_mensal_cm.median()) if len(a) else np.nan
    linhas.append({
        "nome": nome, "tipo_aneel": r.tipo_camada, "rio": r.RIO, "municipio_casa_forca": r.MUNIC_CF,
        "potencia_kw_sigel": r.POT_KW, "fase_sigel_2026_11_21": r.FASE, "fase_siga_2026_11_21": r.DscFaseUsina,
        "potencia_kw_siga": r.MdaPotenciaOutorgadaKw, "inicio_operacao": r.INIC_OPER_txt,
        "proprietario_sigel": r.PROPRIETAR, "area_drenagem_km2_sigel": r.AREA_DREN,
        "na_max_normal_m": r.NA_MAX_MONT, "na_min_normal_m": r.NA_MIN_MONT, "na_jusante_m": r.NA_NOR_JUS,
        "area_na_max_km2_sigel": r.AREA_NA_MAX_MONT, "vol_na_max_hm3_sigel": r.VOL_NA_MAX_MONT,
        "vol_na_min_hm3_sigel": r.VOL_NA_MIN_MONT, "queda_bruta_m": r.QD_BRUTA_NOM,
        "capacidade_total_hm3_snisb": float(sn_r.BAR_NU_CAP_TOTAL_RESERV.iloc[0]) if len(sn_r) else np.nan,
        "fase_snisb": sn_r.FASE_DE_VIDA.iloc[0] if len(sn_r) else None,
        "posto_ana_barramento": cod,
        "anos_nivel_2017_2023": len(a),
        "faixa_anual_p05_p95_cm_mediana": float(a.faixa_p05_p95_cm.median()) if len(a) else np.nan,
        "faixa_anual_p05_p95_cm_min": float(a.faixa_p05_p95_cm.min()) if len(a) else np.nan,
        "faixa_anual_p05_p95_cm_max": float(a.faixa_p05_p95_cm.max()) if len(a) else np.nan,
        "amplitude_sazonal_cm_mediana": saz,
        "amplitude_sazonal_cm_max": float(a.faixa_media_mensal_cm.max()) if len(a) else np.nan,
        "amplitude_diaria_cm_mediana": float(a.amplitude_diaria_mediana_cm.median()) if len(a) else np.nan,
        "area_usada_km2": area, "fonte_area": fonte_area,
        "volume_sazonal_hm3": saz / 100 * area if np.isfinite(saz) and np.isfinite(area) else np.nan,
        "lat": r.lat_eixo, "lon": r.lon_eixo, "ceg": r.CEG,
    })
us = pd.DataFrame(linhas)
# Broa: faixa de área entre o espelho medido em 2024 (5,5 km²) e o do SIGEL e do ILEC (7 km²)
broa = us.nome == "Lobo"
us.loc[broa, "fonte_area"] = "7,0 km² do SIGEL e do ILEC; 5,5 km² medidos em imagem de 2024 (Zanetti et al., 2025)"
us["volume_sazonal_hm3_area_menor"] = np.where(broa, us.amplitude_sazonal_cm_mediana / 100 * 5.5, np.nan)
us.to_csv(SAIDA / "usinas_montante.csv", index=False, encoding="utf-8")


def operacao(r: pd.Series) -> str:
    """Classificação escrita antes de montar a tabela: não construída pela fase do SIGEL; com posto de barramento,
    acumulação sazonal se a amplitude mediana das médias mensais passa de 30 cm, senão fio d'água com lago de
    poucas horas; sem posto, fio d'água inferido pela capacidade total abaixo de 1 hm³ (ou sem cadastro)."""
    if r.fase_sigel_2026_11_21 in ("Eixo Disponível", "DRS"):
        return "não construída"
    if np.isfinite(r.amplitude_sazonal_cm_mediana):
        if r.amplitude_sazonal_cm_mediana >= 30:
            return "acumulação sazonal pequena (nível observado)"
        return "fio d'água com lago de poucas horas (nível observado)"
    if not np.isfinite(r.capacidade_total_hm3_snisb) or r.capacidade_total_hm3_snisb < 1:
        return "fio d'água (inferido pela capacidade; sem posto de nível)"
    return "indefinido"


res_us = us.assign(operacao=us.apply(operacao, axis=1))[
    ["nome", "tipo_aneel", "rio", "potencia_kw_sigel", "fase_sigel_2026_11_21", "fase_siga_2026_11_21",
     "inicio_operacao", "na_max_normal_m", "na_min_normal_m", "area_na_max_km2_sigel", "capacidade_total_hm3_snisb",
     "posto_ana_barramento", "faixa_anual_p05_p95_cm_mediana", "amplitude_sazonal_cm_mediana",
     "amplitude_diaria_cm_mediana", "area_usada_km2", "volume_sazonal_hm3", "volume_sazonal_hm3_area_menor",
     "operacao"]]
res_us.round(3).to_csv(SAIDA / "usinas_resumo.csv", index=False, encoding="utf-8")
print(res_us.round(3).to_string())
print(us.drop(columns=["lat", "lon", "ceg", "proprietario_sigel"]).round(3).to_string())
print("área do lago da CGH Gavião Peixoto pelos pulsos (km²): mediana", round(area_gp_med, 3), "n", len(area_gp),
      "p25-p75", area_gp.quantile([0.25, 0.75]).round(3).tolist())

# SNISB: barragens e a soma do CaBRA_H refeita
sn["cabrah_conta"] = (sn.FASE_DE_VIDA.isin(["Operação", "Construção"]) & (sn.BAR_NU_CAP_TOTAL_RESERV.fillna(0) > 0)
                      & ~sn.USO_PRINCIPAL.isin(["Hidroelétrica"]))
cols = ["BAR_CD_SNISB", "BAR_NM_NOME", "USO_PRINCIPAL", "BAR_NU_CAP_TOTAL_RESERV", "FASE_DE_VIDA", "NM_EMPREENDEDOR",
        "BAR_NU_LATITUDE", "BAR_NU_LONGITUDE", "BAR_NU_ALT_MAX_NIVEL_TERRENO", "ING_NM_MUNICIPIO", "cabrah_conta"]
sn[[c for c in cols if c in sn.columns]].sort_values("BAR_NU_CAP_TOTAL_RESERV", ascending=False).to_csv(
    SAIDA / "barragens_snisb_montante.csv", index=False, encoding="utf-8")
sigel_conta = sg.FASE.isin(["Operação", "Construção"])
soma_cabrah = float(sn[sn.cabrah_conta].BAR_NU_CAP_TOTAL_RESERV.sum())
n_cabrah = int(sn.cabrah_conta.sum() + sigel_conta.sum())
print("refazendo o CaBRA_H: SNISB que conta", int(sn.cabrah_conta.sum()), "soma", round(soma_cabrah, 3),
      "hm³; SIGEL em operação ou construção", int(sigel_conta.sum()), "; total de empreendimentos", n_cabrah)

# regularização sazonal do Broa contra a vazão do alvo, ano a ano
mm = pd.read_csv(SAIDA / "niveis_reservatorios_mensal.csv", dtype={"codigo": str})
mb = mm[(mm.codigo == "62760043") & (mm["count"] >= 300)].copy()
q = horaria_portao("62776800").vazao_m3s
qm = q.groupby([q.index.year, q.index.month]).mean()
reg = []
for ano in range(2017, 2024):
    g = mb[mb.ano == ano].set_index("mes")["mean"]
    if len(g) < 10:
        continue
    m_max = int(g.loc[1:6].idxmax())  # cheia: jan a jun
    depois = g.loc[m_max + 1:12]
    m_min = int(depois.idxmin())
    dh = (g[m_max] - g[m_min]) / 100
    meses = list(range(m_max + 1, m_min + 1))
    dias = sum(pd.Period(f"{ano}-{m:02d}").days_in_month for m in meses)
    q_alvo = float(np.mean([qm.get((ano, m), np.nan) for m in meses]))
    for area in (5.5, 7.0):
        vol = dh * area  # hm³
        taxa = vol * 1e6 / (dias * 86400)
        reg.append({"ano": ano, "mes_nivel_max": m_max, "mes_nivel_min": m_min, "queda_m": round(dh, 3),
                    "area_km2": area, "volume_liberado_hm3": round(vol, 3), "dias": dias,
                    "vazao_media_liberada_m3s": round(taxa, 3), "q_alvo_media_no_periodo_m3s": round(q_alvo, 2),
                    "fracao_da_vazao_do_alvo_pct": round(100 * taxa / q_alvo, 2)})
rg = pd.DataFrame(reg)
rg.to_csv(SAIDA / "regularizacao_sazonal_broa.csv", index=False, encoding="utf-8")
print(rg.to_string())

# vazão de saída do Broa (CGH Lobo jusante)
pub = pd.read_parquet(PUB)
lj = pub[(pub.codigo == "62760044") & (pub.q > 0)]
lj = lj[(lj.t_loc >= "2017-01-01") & (lj.t_loc < "2024-01-01")]
qlj = lj.groupby(lj.t_loc.dt.floor("h")).q.mean()
res = {
    "q_media_alvo_cabrah_m3s": Q_MEDIA_CABRAH, "q_anual_alvo_cabrah_hm3": Q_ANUAL_CABRAH,
    "cabrah_refeito": {"snisb_que_conta": int(sn.cabrah_conta.sum()), "soma_snisb_hm3": round(soma_cabrah, 3),
                       "sigel_operacao_ou_construcao": int(sigel_conta.sum()), "empreendimentos": n_cabrah,
                       "maior_parcela": sn[sn.cabrah_conta].sort_values("BAR_NU_CAP_TOTAL_RESERV").iloc[-1][
                           ["BAR_NM_NOME", "BAR_NU_CAP_TOTAL_RESERV", "USO_PRINCIPAL"]].to_dict()},
    "broa_capacidade_total_snisb_hm3": float(sn[sn.BAR_NM_NOME == "CGH Lobo - lobo"].BAR_NU_CAP_TOTAL_RESERV.iloc[0]),
    "razao_capacidade_total_com_broa": round((soma_cabrah + float(
        sn[sn.BAR_NM_NOME == "CGH Lobo - lobo"].BAR_NU_CAP_TOTAL_RESERV.iloc[0])) / Q_ANUAL_CABRAH, 4),
    "broa_volume_sazonal_mediano_hm3": [round(float(rg[rg.area_km2 == a].volume_liberado_hm3.median()), 2)
                                        for a in (5.5, 7.0)],
    "broa_fracao_vazao_alvo_pct_mediana": [round(float(rg[rg.area_km2 == a].fracao_da_vazao_do_alvo_pct.median()), 2)
                                           for a in (5.5, 7.0)],
    "broa_fracao_vazao_alvo_pct_max": round(float(rg.fracao_da_vazao_do_alvo_pct.max()), 2),
    "broa_volume_sazonal_sobre_vazao_anual_pct": [round(100 * float(rg[rg.area_km2 == a].volume_liberado_hm3.median())
                                                        / Q_ANUAL_CABRAH, 3) for a in (5.5, 7.0)],
    "broa_volume_sazonal_em_dias_de_vazao_media": [round(float(rg[rg.area_km2 == a].volume_liberado_hm3.median()) * 1e6
                                                         / (Q_MEDIA_CABRAH * 86400), 2) for a in (5.5, 7.0)],
    "lobo_jusante_q_media_2017_2023_m3s": round(float(qlj.mean()), 2),
    "lobo_jusante_horas": int(qlj.notna().sum()),
    "area_lago_gp_km2_mediana": round(area_gp_med, 3), "area_lago_gp_n_eventos": int(len(area_gp)),
}
(SAIDA / "regularizacao_resumo.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), "utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
