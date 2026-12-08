"""Passo 3c: contagem diária dos convencionais válidos a até 20 km (critério b, CRITERIOS 2.3).

Lê os brutos de HidroSerieChuva (registros mensais com Chuva_01 a Chuva_31, a marca de situação de cada dia e o
nível de consistência). Dia válido: valor numérico presente e não negativo; com bruto e consistido no mesmo dia, vale
o consistido. Sensibilidade, sem portão: excluindo dias com situação 3 (duvidoso) ou 4 (acumulado).
Saídas em saida/:
  chuva_contagem_diaria.csv        por bacia e dia: válidos a até 20 km, válidos dentro, válidos sem duvidoso e acumulado
  chuva_contagem_anual.csv         por bacia e ano: mediana, mínimo, mediana dentro, fração de dias com 3 ou mais, veredito
  chuva_postos_atividade.csv       por posto: operadora, distância, dias válidos por ano, primeiro e último dia válido
  chuva_situacao_dias.csv          distribuição das marcas de situação nos dias com valor
e dados/derivados/chuva_convencional_diaria.parquet (longo).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from comum import DADOS, SAIDA, configura_log, itens, le_bruto, log

INICIO_JG = pd.Timestamp("2016-06-07")
DIAS = pd.date_range("2016-01-01", "2025-12-31", freq="D")
PRETO_MEDIANA, PRETO_MIN = 29, 15


def le_series() -> pd.DataFrame:
    linhas = []
    for arq in sorted((DADOS / "chuva_convencional" / "brutos").glob("*.jsonl.gz")):
        cod = arq.name[:8]
        for r in le_bruto(arq):
            if r["situacao"] != "ok":
                continue
            for x in itens(r["payload"]):
                base = pd.Timestamp(str(x.get("Data_Hora_Dado"))[:10])
                nivel = x.get("Nivel_Consistencia")
                tipo = x.get("Tipo_Medicao_Chuvas")
                for k, v in x.items():
                    m = re.fullmatch(r"Chuva_(\d\d)", k)
                    if not m:
                        continue
                    dia = int(m.group(1))
                    if dia > base.days_in_month:
                        continue
                    try:
                        val = float(str(v).replace(",", ".")) if v is not None else np.nan
                    except ValueError:
                        val = np.nan
                    linhas.append({"codigo": cod, "data": base.replace(day=dia), "chuva_mm": val,
                                   "status": x.get(f"Chuva_{dia:02d}_Status"), "nivel": nivel, "tipo_medicao": tipo})
    df = pd.DataFrame(linhas)
    df["nivel_n"] = pd.to_numeric(df.nivel, errors="coerce").fillna(0)
    df = df.sort_values(["codigo", "data", "nivel_n"]).drop_duplicates(["codigo", "data"], keep="last")
    df["valido"] = df.chuva_mm.notna() & (df.chuva_mm >= 0)
    df["valido_estrito"] = df.valido & ~df.status.astype(str).isin(["3", "4"])
    return df


def main() -> None:
    configura_log("s06_chuva_contagem")
    serie = le_series()
    serie.to_parquet(DADOS / "derivados" / "chuva_convencional_diaria.parquet", index=False)
    serie[serie.chuva_mm.notna()].groupby("status", dropna=False).size().rename("dias").to_csv(
        SAIDA / "chuva_situacao_dias.csv")
    postos = pd.read_parquet(DADOS / "chuva_convencional" / "postos_20km.parquet")
    diar, anual, ativ = [], [], []
    for bacia, pb in postos.groupby("bacia"):
        cods = pb.codigo.unique().tolist()
        dentro = set(pb[pb.dentro].codigo)
        s = serie[serie.codigo.isin(cods)]
        v = s[s.valido].pivot_table(index="data", columns="codigo", values="chuva_mm", aggfunc="first")
        v = v.reindex(DIAS)
        ve = s[s.valido_estrito].pivot_table(index="data", columns="codigo", values="chuva_mm", aggfunc="first")
        ve = ve.reindex(DIAS)
        n = v.notna().sum(axis=1)
        nd = v[[c for c in v.columns if c in dentro]].notna().sum(axis=1)
        ne = ve.notna().sum(axis=1)
        d = pd.DataFrame({"bacia": bacia, "data": DIAS, "validos_20km": n.values, "validos_dentro": nd.values,
                          "validos_sem_duvidoso_acumulado": ne.values})
        if bacia == "JG":
            d["no_periodo_util"] = d.data >= INICIO_JG
        else:
            d["no_periodo_util"] = True
        diar.append(d)
        for y in range(2016, 2026):
            dy = d[(d.data.dt.year == y) & d.no_periodo_util]
            frac3 = float((dy.validos_20km >= 3).mean())
            if frac3 >= 0.99:
                ver = "ANA basta"
            elif frac3 >= 0.95:
                ver = "ANA basta com perda"
            else:
                ver = "ANA não basta: degrau 2 de (c)"
            anual.append({"bacia": bacia, "ano": y, "dias": len(dy), "mediana_validos": float(dy.validos_20km.median()),
                          "minimo_validos": int(dy.validos_20km.min()), "maximo_validos": int(dy.validos_20km.max()),
                          "mediana_dentro": float(dy.validos_dentro.median()),
                          "minimo_dentro": int(dy.validos_dentro.min()),
                          "frac_dias_3_ou_mais": round(frac3, 4),
                          "dias_com_menos_de_3": int((dy.validos_20km < 3).sum()),
                          "mediana_sem_duvidoso_acumulado": float(dy.validos_sem_duvidoso_acumulado.median()),
                          "frac_3_ou_mais_sem_duvidoso_acumulado": round(
                              float((dy.validos_sem_duvidoso_acumulado >= 3).mean()), 4),
                          "veredito_b": ver})
        for c in cods:
            pc = pb[pb.codigo == c].iloc[0]
            sc = v[c] if c in v.columns else pd.Series(dtype=float)
            sc = sc.dropna()
            reg = {"bacia": bacia, "codigo": c, "nome": pc.Estacao_Nome, "operadora": pc.Operadora_Sigla,
                   "dist_km": pc.dist_km, "dentro": bool(pc.dentro), "pluviometro_cadastro": pc.Tipo_Estacao_Pluviometro,
                   "telemetrica": pc.Tipo_Estacao_Telemetrica,
                   "primeiro_dia_valido": sc.index.min().date() if len(sc) else None,
                   "ultimo_dia_valido": sc.index.max().date() if len(sc) else None, "dias_validos": int(len(sc))}
            for y in range(2016, 2026):
                reg[str(y)] = int((sc.index.year == y).sum()) if len(sc) else 0
            ativ.append(reg)
    diar = pd.concat(diar, ignore_index=True)
    diar.to_csv(SAIDA / "chuva_contagem_diaria.csv", index=False)
    an = pd.DataFrame(anual)
    an.to_csv(SAIDA / "chuva_contagem_anual.csv", index=False)
    at = pd.DataFrame(ativ).sort_values(["bacia", "dias_validos"], ascending=[True, False])
    at.to_csv(SAIDA / "chuva_postos_atividade.csv", index=False)
    pd.set_option("display.width", 280)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.max_columns", 30)
    log.info("contagem anual:\n%s", an.to_string(index=False))
    log.info("postos com algum dia válido de 2016 a 2025:\n%s",
             at[at.dias_validos > 0].drop(columns=["primeiro_dia_valido"]).to_string(index=False))
    log.info("postos sem nenhum dia válido de 2016 a 2025: %s",
             at[at.dias_validos == 0].groupby("bacia").size().to_dict())
    # meses de 2024 e 2025: mínimo diário por mês (para ver onde a rede encolhe)
    diar["mes"] = diar.data.dt.to_period("M").astype(str)
    mm = diar[diar.data >= "2023-01-01"].groupby(["bacia", "mes"]).validos_20km.agg(["min", "median"]).unstack(0)
    log.info("mínimo e mediana diária de válidos por mês, 2023 a 2025:\n%s", mm.to_string())


if __name__ == "__main__":
    main()
