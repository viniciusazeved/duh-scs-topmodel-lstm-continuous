"""Etapa 3 do Preto, passo v06: aceitação A1 a A4 da V2 de 2021 a 2025 e relatos (critério 5 do CRITERIOS_ETAPA3.md).

Mesma conta do v06 da JG (origem/jg_v06_aceitacao.py), que replica o aceitacao.py da tese (origem/29_aceitacao.py),
com os limites do Preto no P1:
- séries horárias (V2, V1, IMERG) na média da bacia ponderada pela área das 182 unidades, hora local = UTC - 3 h, soma
  mensal com min_count=1; MSWEP horário (v05b) idem; CHIRPS e ERA5-Land diários (v05; ERA5-Land em dia UTC) somados
  por mês; mediana das grades disponíveis no mês (3 em 2020, 4 de 2021 em diante);
- A1: meses de 2021-01 a 2025-11 com mediana >= 20 mm, razão V2/mediana entre 0,5 e 2,0;
- A2: anos de 2021 a 2025 (2025 até novembro) dentro de ±20% da mediana dos totais anuais das grades;
- A3 (o do P1): junho a setembro de 2024 até 1,3 vez o maior das grades;
- A4: P menos Q de 750 a 1.300 mm nos anos de 2021 a 2025 com vazão >= 95%; vazão do CSV de 15 min (UTC-3 fixo para
  UTC, média das leituras finitas na hora UTC: vazao_horaria_bruta da JG, convenção utc), área = soma das 182;
- 2020 (lead-in) e a V1 só relatados; junho a setembro de cada ano; A4 com a vazão do h5 do P1; números do P1 ao lado.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B v06_aceitacao.py
Saídas em ../chuva/: aceitacao_mensal_58585000.csv, aceitacao_anual_58585000.csv, aceitacao_jun_set_58585000.csv,
vazao_anual_58585000.csv e relatorio_v06_aceitacao.json.

Cópia para a V2c_P (codigo/v2c/w03_aceitacao.py; critérios 1.3, 2.3 e 7.1 de ../../chuva_v2c/CRITERIOS_V2C_P.md):
    ..\\..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w03_aceitacao.py --chuva <h5> --saida <pasta> [--sufixo _v2c] [--log w03]
O h5 da chuva, a pasta das saídas, o sufixo dos nomes (aceitacao_mensal<sufixo>_58585000.csv e os demais) e o nome
do log viram parâmetros; o relatório sai como relatorio_w03_aceitacao<sufixo>.json. Nada mais muda: grades,
vazão, limites e contas são os do v06.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import chuva_lib as cl  # noqa: E402
from chuva_comum import CHUVA, COD, ESTATICOS, FORCANTES, TESE_QC, agora_local, grava_json, inicia_log, sha256  # noqa: E402

GRADES = ("CHIRPS", "IMERG", "ERA5-Land", "MSWEP")
A4_INT = (750.0, 1300.0)
DECISIVO = (2021, 2025)
TZ = cl.TZ
CSV_VAZAO = Path(r"D:\TTD_SCS_LSTM\data\raw\vazao\58585000-MANUEL DUARTE.csv")
H5_P1 = TESE_QC / "saida" / "dataset_58585000_telemqc.h5"
CHIRPS_TESE = TESE_QC / "diagnostico_2026-10-05" / "fonte" / "gee_chirps_diario.csv"
# números da aceitação do P1 (D:\Tese\experimentos\chuva_qc\saida\ACEITACAO.md, V2 telemqc), lidos em 22/11/2026
P1_ACEITACAO = {"A1_meses_avaliados": 45, "A1_fora": {},
                "A2_razao_anual": {2021: 1.02, 2022: 1.09, 2023: 1.00, 2024: 1.12, 2025: 1.13},
                "A3_jun_set_2024": {"V2": 79, "limite": 155},
                "A4_P_menos_Q": {2021: None, 2022: 915, 2023: None, 2024: 1077, 2025: 794},
                "anual_mm": {2021: {"V2": 1574, "IMERG": 1453, "ERA5-Land": 1874, "MSWEP": 1614, "CHIRPS": 1479, "mediana": 1547},
                             2022: {"V2": 1736, "IMERG": 1540, "ERA5-Land": 1887, "MSWEP": 1637, "CHIRPS": 1543, "mediana": 1590},
                             2023: {"V2": 1716, "IMERG": 1474, "ERA5-Land": 1710, "MSWEP": 1829, "CHIRPS": 1722, "mediana": 1716},
                             2024: {"V2": 1740, "IMERG": 1499, "ERA5-Land": 1588, "MSWEP": 1580, "CHIRPS": 1531, "mediana": 1556},
                             2025: {"V2": 1129, "IMERG": 980, "ERA5-Land": 1158, "MSWEP": 1023, "CHIRPS": 951, "mediana": 1001}},
                "cobertura_vazao": {2021: 0.921, 2022: 0.963, 2023: 0.764, 2024: 0.996, 2025: 0.96}}


def bacia_horaria(arr: np.ndarray, idx_utc: pd.DatetimeIndex, w: np.ndarray) -> pd.Series:
    s = pd.Series(np.nansum(arr.astype(np.float64) * w[None, :], axis=1), index=idx_utc.tz_convert(None) - TZ)
    s[np.isnan(arr).all(axis=1)] = np.nan
    return s


def carrega_dataset_lib():
    spec = importlib.util.spec_from_file_location("jg_dataset_lib", COD / "origem" / "jg_dataset_lib.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def vazao_horaria(area_km2: float) -> tuple[pd.Series, dict]:
    """Critério 5.4: CSV de 15 min lido como no P1 (origem/42_01_vazao_eda.py, células 2 e 3), carimbo como UTC-3 fixo,
    média das leituras finitas na hora UTC pela vazao_horaria_bruta da JG (convenção utc); devolve mm/h em hora local."""
    df = pd.read_csv(CSV_VAZAO, sep=";", encoding="latin-1", decimal=",", low_memory=False)
    df.columns = ["data", "hora", "chuva_mm", "nivel_cm", "vazao_m3s", "extra"]
    t_loc = pd.to_datetime(df["data"] + " " + df["hora"], format="%d/%m/%Y %H:%M:%S")
    q = pd.to_numeric(df["vazao_m3s"].astype(str).str.strip(), errors="coerce")
    d = pd.DataFrame({"t_loc": t_loc.to_numpy(), "q": q.to_numpy(np.float64)})
    n0 = len(d)
    d = d.drop_duplicates("t_loc", keep="first").sort_values("t_loc").reset_index(drop=True)
    d["t_utc"] = d.t_loc + pd.Timedelta(hours=3)
    h = carrega_dataset_lib().vazao_horaria_bruta(d, "utc")
    s = h.vazao.astype(float)
    info = {"leituras": int(n0), "repetidas": int(n0 - len(d)), "leituras_com_vazao": int(np.isfinite(d.q).sum()),
            "primeira_hora_utc": str(s.index.min()), "ultima_hora_utc": str(s.index.max()),
            "horas_com_vazao": int(s.notna().sum())}
    s.index = s.index - TZ                          # hora local, como na chuva
    return s * 3.6 / area_km2, info


def q_anual(q_mm: pd.Series, anos) -> pd.DataFrame:
    linhas = []
    for a in anos:
        idx = pd.date_range(f"{a}-01-01", f"{a}-12-31 23:00", freq="h")
        qa = q_mm.reindex(idx)
        linhas.append({"ano": a, "horas": len(idx), "horas_validas": int(qa.notna().sum()),
                       "cobertura": round(float(qa.notna().mean()), 4),
                       "q_mm": round(float(qa.mean() * len(idx)), 1) if qa.notna().any() else None})
    return pd.DataFrame(linhas).set_index("ano")


def main() -> None:
    ap = argparse.ArgumentParser()                    # V2c_P: h5, saída, sufixo e log como parâmetros
    ap.add_argument("--chuva", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--sufixo", default="")
    ap.add_argument("--log", default="w03")
    args = ap.parse_args()
    H5, SAIDA, SUF = Path(args.chuva), Path(args.saida), args.sufixo
    SAIDA.mkdir(parents=True, exist_ok=True)
    inicia_log(args.log)
    rel = {"inicio": agora_local(), "criterios_sha256_arquivo_atual": sha256(CHUVA / "CRITERIOS_ETAPA3.md")}
    rel["chuva_h5"] = {"arquivo": str(H5), "sha256": sha256(H5)}              # V2c_P
    with h5py.File(ESTATICOS / "estaticos_58585000.h5", "r") as f:
        area = f["ottobacia/area_km2"][:].astype(np.float64)
    w = area / area.sum()
    area_total = float(area.sum())
    with h5py.File(H5, "r") as f:
        grade = pd.to_datetime(f["timestamps"][:].astype("int64"), unit="s", utc=True)
        v2 = f["precipitation"][:]
        v1 = f["precipitation_v1"][:]
        dias = pd.to_datetime(f["dias_convencionais"][:].astype("int64"), unit="s")
        conv_o = f["convencional_ottobacia_mm_dia"][:]
    with h5py.File(FORCANTES / "forcantes_58585000.h5", "r") as f:
        im = f["imerg"][:]
    horas = {"V2": bacia_horaria(v2, grade, w), "V1": bacia_horaria(v1, grade, w), "IMERG": bacia_horaria(im, grade, w)}
    ms = pd.read_parquet(CHUVA / "grades" / "mswep_horario_bacia_58585000.parquet")
    ms["hora"] = pd.to_datetime(ms.hora, utc=True)
    horas["MSWEP"] = pd.Series(ms.p_mm_h.to_numpy(), index=pd.DatetimeIndex(ms.hora).tz_convert(None) - TZ)
    mens = pd.DataFrame({k: v.resample("MS").sum(min_count=1) for k, v in horas.items()})
    ch = pd.read_csv(CHUVA / "grades" / "chirps_diario_58585000.csv", index_col=0, parse_dates=True).iloc[:, 0]
    e5 = pd.read_csv(CHUVA / "grades" / "era5land_diario_utc_58585000.csv", index_col=0, parse_dates=True).iloc[:, 0]
    mens["CHIRPS"] = ch.resample("MS").sum(min_count=1).reindex(mens.index)
    mens["ERA5-Land"] = e5.resample("MS").sum(min_count=1).reindex(mens.index)
    cb = pd.Series(np.nansum(conv_o.astype(np.float64) * w[None, :], axis=1), index=dias - pd.Timedelta(days=1))
    cb[np.isnan(conv_o).all(axis=1)] = np.nan
    mens["IDW convencional"] = cb.resample("MS").sum(min_count=1).reindex(mens.index)
    mens = mens.loc["2020-01-01":"2025-12-01"]
    mens.loc[mens.index < "2021-01-01", "MSWEP"] = np.nan
    mens["n_grades"] = mens[list(GRADES)].notna().sum(axis=1)
    mens["mediana_grades"] = mens[list(GRADES)].median(axis=1)
    mens.to_csv(SAIDA / f"aceitacao_mensal{SUF}_58585000.csv", float_format="%.2f")

    ate_nov = mens.loc[:"2025-11-01"]
    cont = ate_nov.groupby(ate_nov.index.year).count()
    anual = ate_nov.groupby(ate_nov.index.year).sum(min_count=1)
    esperado = pd.Series({a: (11 if a == 2025 else 12) for a in anual.index})
    for k in list(GRADES) + ["V2", "V1", "IDW convencional"]:
        anual.loc[cont[k] < esperado, k] = np.nan
    anual["mediana_grades"] = anual[list(GRADES)].median(axis=1)
    anual["n_grades"] = anual[list(GRADES)].notna().sum(axis=1)
    js = {a: mens.loc[f"{a}-06-01":f"{a}-09-01"] for a in range(2020, 2026)}
    js_tab = pd.DataFrame({a: g[list(GRADES) + ["V2", "V1"]].sum(min_count=4) for a, g in js.items()}).T
    js_tab.loc[:2020, "MSWEP"] = np.nan

    q_mm, info_q = vazao_horaria(area_total)
    qa_tab = q_anual(q_mm, range(2020, 2026))
    qa_tab.to_csv(SAIDA / f"vazao_anual{SUF}_58585000.csv")
    p_ano = pd.DataFrame({k: horas[k].groupby(horas[k].index.year).sum(min_count=1) for k in ("V2", "V1")})

    def testes(k: str, a0: int, a1: int, m1: str, a3_anos: list[int]) -> dict:
        sel = mens.loc[f"{a0}-01-01":m1]
        sel = sel[sel.mediana_grades >= 20]
        r = sel[k] / sel.mediana_grades
        a1f = r[(r < 0.5) | (r > 2.0) | r.isna()]
        an = anual.loc[a0:a1]
        ra = an[k] / an.mediana_grades
        a2f = ra[(ra < 0.8) | (ra > 1.2) | ra.isna()]
        a3 = {}
        for a in a3_anos:
            gr = [g for g in GRADES if pd.notna(js_tab.loc[a, g])]
            lim = 1.3 * float(js_tab.loc[a, gr].max())
            a3[a] = {"total": round(float(js_tab.loc[a, k]), 1), "limite": round(lim, 1),
                     "maior_grade": round(float(js_tab.loc[a, gr].max()), 1), "grades": gr,
                     "passa": bool(js_tab.loc[a, k] <= lim)}
        a4 = {}
        for a in range(a0, a1 + 1):
            cob = float(qa_tab.loc[a, "cobertura"])
            pmq = float(p_ano.loc[a, k] - qa_tab.loc[a, "q_mm"]) if cob >= 0.95 and pd.notna(qa_tab.loc[a, "q_mm"]) else None
            a4[a] = {"P": round(float(p_ano.loc[a, k]), 1), "Q": qa_tab.loc[a, "q_mm"], "cobertura_q": cob,
                     "P_menos_Q": None if pmq is None else round(pmq, 1),
                     "passa": None if pmq is None else bool(A4_INT[0] <= pmq <= A4_INT[1])}
        ok = a1f.empty and a2f.empty and all(v["passa"] for v in a3.values()) and \
            all(v["passa"] in (True, None) for v in a4.values())
        return {"A1_meses_avaliados": int(len(r)),
                "A1_fora": {f"{i:%Y-%m}": (None if pd.isna(v) else round(float(v), 3)) for i, v in a1f.items()},
                "A1_razao_min_max": [round(float(r.min()), 3), round(float(r.max()), 3)] if len(r) else None,
                "A2_razao_anual": {int(i): (None if pd.isna(v) else round(float(v), 3)) for i, v in ra.items()},
                "A2_fora": {int(i): (None if pd.isna(v) else round(float(v), 3)) for i, v in a2f.items()},
                "A3": a3, "A4": a4, "passa": bool(ok)}

    rel["testes"] = {k: {"decisivo_2021_2025": testes(k, 2021, 2025, "2025-11-01", [2024]),
                         "lead_in_2020": testes(k, 2020, 2020, "2020-12-01", [2020])} for k in ("V2", "V1")}
    rel["veredito_2021_2025"] = {k: ("ACEITA" if rel["testes"][k]["decisivo_2021_2025"]["passa"] else "RECUSADA")
                                 for k in ("V2", "V1")}
    rel["a3_todos_os_anos_relato"] = {int(a): {"V2": round(float(r.V2), 1), "V1": round(float(r.V1), 1),
                                               "maior_grade": round(float(r[list(GRADES)].max()), 1),
                                               "limite": round(1.3 * float(r[list(GRADES)].max()), 1),
                                               "V2_passaria": bool(r.V2 <= 1.3 * r[list(GRADES)].max())}
                                      for a, r in js_tab.iterrows()}
    rel["vazao"] = {"info": info_q, "anual": qa_tab.to_dict(orient="index"), "area_km2": round(area_total, 4)}
    print("VEREDITO (2021 a 2025):", rel["veredito_2021_2025"])
    print(json.dumps(rel["testes"]["V2"]["decisivo_2021_2025"], indent=1, ensure_ascii=False))
    print("2020:", json.dumps(rel["testes"]["V2"]["lead_in_2020"], ensure_ascii=False))

    # A4 com a vazão do h5 do P1, como o P1 fez (o índice do h5 menos 3 h; Q = média x horas da série no ano)
    with h5py.File(H5_P1, "r") as f:
        qp = pd.concat([pd.Series(f[f"{s}/streamflow"][:].astype(np.float64),
                                  index=pd.to_datetime(f[f"{s}/timestamps"][:].astype("int64"), unit="s"))
                        for s in ("train", "val", "test")])
        area_p1 = float(f.attrs["area_total_km2"])
    qp.index = qp.index - TZ
    qp_mm = qp * 3.6 / area_p1
    cob_p1 = qp.notna().groupby(qp.index.year).mean()
    q_ano_p1 = qp_mm.groupby(qp_mm.index.year).mean() * qp_mm.groupby(qp_mm.index.year).size()
    rel["a4_com_vazao_do_p1"] = {int(a): {"cobertura": round(float(cob_p1[a]), 4), "Q_p1": round(float(q_ano_p1[a]), 1),
                                          "P_V2_182": round(float(p_ano.loc[a, "V2"]), 1),
                                          "P_menos_Q": round(float(p_ano.loc[a, "V2"] - q_ano_p1[a]), 1)
                                          if cob_p1[a] >= 0.95 else None} for a in range(2021, 2026)}
    rel["p1_aceitacao_md"] = P1_ACEITACAO
    print("A4 com a vazão do P1:", rel["a4_com_vazao_do_p1"])

    # relatos: CHIRPS novo (união das 182) contra o da tese (contorno do P1), por ano
    cht = pd.read_csv(CHIRPS_TESE, index_col=0, parse_dates=True).iloc[:, 0]
    rel["chirps_novo_vs_tese"] = {int(a): {"novo": round(float(ch[str(a)].sum()), 1), "tese": round(float(cht[str(a)].sum()), 1)}
                                  for a in range(2021, 2026)}
    # Q/P por ano
    rel["q_sobre_p"] = {int(a): (round(float(qa_tab.loc[a, "q_mm"] / p_ano.loc[a, "V2"]), 3)
                                 if pd.notna(qa_tab.loc[a, "q_mm"]) else None) for a in range(2020, 2026)}
    anual["P_menos_Q_V2"] = p_ano["V2"].reindex(anual.index) - pd.to_numeric(qa_tab.q_mm, errors="coerce").reindex(anual.index)
    anual.to_csv(SAIDA / f"aceitacao_anual{SUF}_58585000.csv", float_format="%.1f")
    js_tab.to_csv(SAIDA / f"aceitacao_jun_set{SUF}_58585000.csv", float_format="%.1f")
    rel["anual"] = anual.round(1).to_dict(orient="index")
    rel["jun_set"] = js_tab.round(1).to_dict(orient="index")
    rel["p_ano_local_completo"] = p_ano.round(1).to_dict(orient="index")
    rel["fim"] = agora_local()
    grava_json(SAIDA / f"relatorio_w03_aceitacao{SUF}.json", rel)
    print(anual.round(0).to_string())
    print(js_tab.round(0).to_string())
    print(qa_tab.to_string())
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
