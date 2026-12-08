"""Nível dos reservatórios das CGHs a montante do 62776800 (telemetria da ANA): faixa anual, sazonalidade e ciclo diário.

Postos de barramento: 62760043 (Lobo, represa do Broa), 62761200 (Santana), 62774500 (Chibarro), pelo serviço público
(fontes/ana_telemetria_publica_*), e 62776750 (Gavião Peixoto), do bruto do portão. Nível em cm.

Limpeza, fixada antes de olhar as faixas: valor > 0; fora de trecho constante de 168 h ou mais (como no portão);
fora de salto isolado (leitura que difere mais de 50 cm da mediana móvel centrada de 25 h; o nível de reservatório
não muda 50 cm em poucas horas fora de manobra, e a manobra aparece em mais de uma leitura). Hora local UTC-3.

Saídas: saida/niveis_reservatorios_anual.csv, saida/niveis_reservatorios_mensal.csv, saida/niveis_diario.parquet.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 300)

BASE = Path(__file__).resolve().parents[1]
PORTAO = BASE.parent
SAIDA = BASE / "saida"
PUB = sorted((BASE / "fontes").glob("ana_telemetria_publica_*"))[-1] / "longo.parquet"
NOMES = {"62760043": "Lobo (Broa)", "62761200": "Santana", "62774500": "Chibarro", "62776750": "Gavião Peixoto"}


def serie_nivel() -> pd.DataFrame:
    pub = pd.read_parquet(PUB)
    pub = pub[pub.codigo.isin(["62760043", "62761200", "62774500"])][["codigo", "t_loc", "h"]]
    lon = pd.read_parquet(PORTAO / "dados" / "telemetria" / "telem_JG_longo.parquet")
    lon = lon[lon.codigoestacao.astype(str).str.zfill(8) == "62776750"]
    gp = pd.DataFrame({"codigo": "62776750",
                       "t_loc": pd.to_datetime(lon.Data_Hora_Medicao.str.replace(r"\.\d+$", "", regex=True)),
                       "h": pd.to_numeric(lon.Cota_Adotada, errors="coerce")})
    df = pd.concat([pub, gp], ignore_index=True).dropna(subset=["h"])
    # os quatro reservatórios ficam entre 440 e 710 m; valor abaixo de 10.000 é leitura gravada em metro ou lixo
    df = df[df.h >= 10000].drop_duplicates(["codigo", "t_loc"]).sort_values(["codigo", "t_loc"])
    return df


def limpa(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    g["hora"] = g.t_loc.dt.floor("h")
    h = g.groupby("hora").h.mean()
    # trecho constante de 168 h ou mais
    muda = np.r_[True, h.values[1:] != h.values[:-1]]
    grp = np.cumsum(muda)
    tam = pd.Series(grp).map(pd.Series(grp).value_counts()).values
    h = h[tam < 168]
    # leitura fora da faixa plausível: mais de 150 cm da mediana móvel de 30 dias (pega valor gravado em metro em vez
    # de centímetro, como 446,9 no lugar de 44.690, e acompanha mudança de referência do sensor depois de 15 dias)
    med30 = h.rolling("30D", center=True, min_periods=48).median()
    h = h[(h - med30).abs() <= 150]
    # salto isolado contra a mediana móvel de 25 h (no tempo, não em número de leituras)
    med = h.rolling("25h", center=True, min_periods=5).median()
    h = h[(h - med).abs() <= 50]
    return h.rename("h").to_frame()


def main() -> None:
    df = serie_nivel()
    anual, mensal, diario = [], [], []
    for cod, g in df.groupby("codigo"):
        h = limpa(g)
        h["ano"] = h.index.year
        h["mes"] = h.index.month
        h["dia"] = h.index.floor("D")
        d = h.groupby("dia").h.agg(["mean", "min", "max", "count"])
        d["codigo"] = cod
        diario.append(d.reset_index())
        dd = d[d["count"] >= 20]
        for ano, ga in h.groupby("ano"):
            da = dd[dd.index.year == ano]
            q = ga.h.quantile([0.01, 0.05, 0.5, 0.95, 0.99])
            mm = ga.groupby("mes").h.mean()
            anual.append({"codigo": cod, "reservatorio": NOMES[cod], "ano": ano, "horas_validas": len(ga),
                          "h_p01_cm": q[0.01], "h_p05_cm": q[0.05], "h_p50_cm": q[0.5], "h_p95_cm": q[0.95],
                          "h_p99_cm": q[0.99], "faixa_p05_p95_cm": q[0.95] - q[0.05],
                          "faixa_media_mensal_cm": (mm.max() - mm.min()) if len(mm) >= 10 else np.nan,
                          "mes_mais_alto": int(mm.idxmax()) if len(mm) >= 10 else np.nan,
                          "mes_mais_baixo": int(mm.idxmin()) if len(mm) >= 10 else np.nan,
                          "amplitude_diaria_mediana_cm": float((da["max"] - da["min"]).median()) if len(da) else np.nan,
                          "amplitude_diaria_p90_cm": float((da["max"] - da["min"]).quantile(0.9)) if len(da) else np.nan})
        m = h.groupby(["ano", "mes"]).h.agg(["mean", "min", "max", "count"]).reset_index()
        m["codigo"] = cod
        mensal.append(m)
    an = pd.DataFrame(anual)
    # degraus de mais de 50 cm entre médias diárias consecutivas (mudança de referência do sensor ou manobra grande)
    dg = pd.concat(diario)
    dg = dg[dg["count"] >= 12].sort_values(["codigo", "dia"])
    dg["salto"] = dg.groupby("codigo")["mean"].diff()
    print("degraus diários de mais de 50 cm:")
    print(dg[dg.salto.abs() > 50][["codigo", "dia", "mean", "salto"]].to_string())
    an.round(1).to_csv(SAIDA / "niveis_reservatorios_anual.csv", index=False, encoding="utf-8")
    pd.concat(mensal).round(1).to_csv(SAIDA / "niveis_reservatorios_mensal.csv", index=False, encoding="utf-8")
    pd.concat(diario).to_parquet(SAIDA / "niveis_diario.parquet", index=False)
    print(an.round(1).to_string())


if __name__ == "__main__":
    main()
