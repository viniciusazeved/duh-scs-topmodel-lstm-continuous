"""Chuva horária dos postos telemétricos na bacia (bruto do portão e serviço público da ANA) e chuva areal diária dos
convencionais dentro do polígono (derivado do portão). Hora local UTC-3.

Regras, fixadas antes de olhar os pulsos:
- leitura de chuva válida: número >= 0 e < 100 mm por leitura; carimbo repetido conta uma vez;
- chuva horária do posto: soma das leituras com carimbo dentro da hora local (h, h+1]; o carimbo do fim do
  intervalo é o da leitura, então a leitura das 08:00 entra na hora que termina às 08:00;
- posto-ano usado só se tiver chuva em pelo menos 80% das horas do ano e total anual entre 600 e 2.500 mm
  (a média regional fica perto de 1.400 mm; fora disso o pluviômetro está parado, entupido ou duplicando);
- chuva areal diária: média dos convencionais válidos dentro do polígono no dia D (leitura às 7 h de D, cobre de 7 h
  de D-1 a 7 h de D), com pelo menos 3 postos.

Saídas: saida/chuva_tel_horaria.parquet (posto x hora), saida/chuva_tel_posto_ano.csv (critério de uso),
        saida/chuva_conv_areal_diaria.csv.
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
DENTRO = ["62776800", "62776780", "62776580", "62760043", "62760044", "62760800", "62761000", "62761250",
          "62774000", "62774500", "62776450"]


def leituras() -> pd.DataFrame:
    lon = pd.read_parquet(PORTAO / "dados" / "telemetria" / "telem_JG_longo.parquet")
    a = pd.DataFrame({"codigo": lon.codigoestacao.astype(str).str.zfill(8),
                      "t_loc": pd.to_datetime(lon.Data_Hora_Medicao.str.replace(r"\.\d+$", "", regex=True)),
                      "p": pd.to_numeric(lon.Chuva_Adotada, errors="coerce")})
    pub = pd.read_parquet(PUB)[["codigo", "t_loc", "p"]]
    df = pd.concat([a, pub], ignore_index=True).dropna(subset=["p"])
    df = df[(df.p >= 0) & (df.p < 100)].drop_duplicates(["codigo", "t_loc"])
    return df[df.codigo.isin(DENTRO)]


def main() -> None:
    df = leituras()
    df["hora_fim"] = df.t_loc.dt.ceil("h")  # leitura em (h-1, h] vai para a hora que termina em h
    hor = df.groupby(["codigo", "hora_fim"]).p.sum().rename("p_mm").reset_index()
    hor["ano"] = hor.hora_fim.dt.year
    pa = hor.groupby(["codigo", "ano"]).agg(horas=("p_mm", "size"), total_mm=("p_mm", "sum"),
                                           horas_com_chuva=("p_mm", lambda s: int((s > 0).sum()))).reset_index()
    horas_ano = pa.ano.map(lambda a: (pd.Timestamp(f"{a + 1}-01-01") - pd.Timestamp(f"{a}-01-01")).days * 24)
    pa["cobertura"] = (pa.horas / horas_ano).round(3)
    pa["usado"] = (pa.cobertura >= 0.8) & pa.total_mm.between(600, 2500)
    pa.round(1).to_csv(SAIDA / "chuva_tel_posto_ano.csv", index=False, encoding="utf-8")
    print(pa[(pa.ano >= 2016) & (pa.ano <= 2024)].pivot(index="codigo", columns="ano",
                                                          values="total_mm").round(0).to_string())
    print(pa[(pa.ano >= 2016) & (pa.ano <= 2024)].pivot(index="codigo", columns="ano",
                                                          values="cobertura").round(2).to_string())
    ok = pa[pa.usado][["codigo", "ano"]]
    hor = hor.merge(ok, on=["codigo", "ano"], how="inner")
    hor.to_parquet(SAIDA / "chuva_tel_horaria.parquet", index=False)
    print("postos-ano usados por ano:", ok.groupby("ano").size().to_dict())

    conv = pd.read_parquet(PORTAO / "dados" / "derivados" / "chuva_convencional_diaria.parquet")
    postos = pd.read_parquet(PORTAO / "dados" / "chuva_convencional" / "postos_20km.parquet")
    dentro = set(postos[(postos.bacia == "JG") & postos.dentro].codigo)
    cv = conv[conv.codigo.isin(dentro) & conv.valido]
    ar = cv.groupby("data").chuva_mm.agg(["mean", "count", "max"]).rename(
        columns={"mean": "p_areal_mm", "count": "n_postos", "max": "p_max_posto_mm"})
    ar = ar[ar.n_postos >= 3]
    ar.reset_index().round(2).to_csv(SAIDA / "chuva_conv_areal_diaria.csv", index=False, encoding="utf-8")
    a7 = ar[(ar.index >= "2017-01-01") & (ar.index <= "2023-12-31")]
    print("dias com areal convencional de 2017 a 2023:", len(a7), "; postos por dia (mediana):",
          float(a7.n_postos.median()), "; total anual médio:",
          round(float(a7.p_areal_mm.sum() / 7), 0), "mm")


if __name__ == "__main__":
    main()
