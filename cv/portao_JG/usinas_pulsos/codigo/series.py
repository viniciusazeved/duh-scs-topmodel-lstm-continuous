"""Leitura das séries usadas na análise de pulsos, todas em hora local UTC-3 sem fuso (índice ingênuo).

- vazão horária média do portão (dados/derivados/horario.parquet; hora UTC h vira hora local h-3, que cobre as leituras
  das h-3:00 às h-3:45);
- vazão instantânea da hora cheia (leitura das HH:00 do bruto), como no CaBRA_H;
- vazão de 15 min do bruto;
- cota horária média do barramento da CGH Gavião Peixoto (62776750), com o filtro de u08;
- vazão horária média dos postos das CGHs a montante (serviço público da ANA).
O defeito de sensor do alvo de mar e abr/2017 (cota abaixo de 80 cm ou acima de 400 cm, regra do portão) vira ausente.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
PORTAO = BASE.parent
SAIDA = BASE / "saida"
PUB = sorted((BASE / "fontes").glob("ana_telemetria_publica_*"))[-1] / "longo.parquet"
T0, T1 = "2017-01-01 00:00", "2023-12-31 23:45"


def _defeito_2017(t: pd.Series, cota: pd.Series) -> pd.Series:
    """Trecho inteiro do defeito de 2017: da primeira à última hora com cota abaixo de 80 ou acima de 400 cm
    (12/03/2017 23:00 a 05/04/2017 11:00, hora local; 534 h pela regra do portão). O trecho todo sai (563 h válidas),
    porque dentro dele há 29 h com cota entre 80 e 400 cm que também são defeito (18 a 21/03/2017)."""
    return (t >= "2017-03-12 23:00") & (t <= "2017-04-05 11:45")


def horaria_portao(cod: str) -> pd.DataFrame:
    hor = pd.read_parquet(PORTAO / "dados" / "derivados" / "horario.parquet")
    g = hor[hor.codigo == cod].copy()
    g["t"] = (g.hora - pd.Timedelta(hours=3)).dt.tz_localize(None)
    g = g.set_index("t").sort_index()[["vazao_m3s", "cota_cm", "n_leit"]]
    if cod == "62776800":
        ruim = _defeito_2017(g.index.to_series(), g.cota_cm)
        g.loc[ruim.values, ["vazao_m3s", "cota_cm"]] = np.nan
    grade = pd.date_range(T0, "2023-12-31 23:00", freq="h")
    return g.reindex(grade)


def bruto(cod: str) -> pd.DataFrame:
    lon = pd.read_parquet(PORTAO / "dados" / "telemetria" / "telem_JG_longo.parquet")
    lon = lon[lon.codigoestacao.astype(str).str.zfill(8) == cod]
    d = pd.DataFrame({"t": pd.to_datetime(lon.Data_Hora_Medicao.str.replace(r"\.\d+$", "", regex=True)),
                      "q": pd.to_numeric(lon.Vazao_Adotada, errors="coerce"),
                      "h": pd.to_numeric(lon.Cota_Adotada, errors="coerce")})
    d = d.drop_duplicates("t").set_index("t").sort_index()
    d.loc[~(d.q > 0), "q"] = np.nan
    d.loc[~(d.h > 0), "h"] = np.nan
    if cod == "62776800":
        ruim = _defeito_2017(d.index.to_series(), d.h)
        d.loc[ruim.values, ["q", "h"]] = np.nan
    return d


def quinze_min(cod: str) -> pd.Series:
    d = bruto(cod)
    grade = pd.date_range(T0, T1, freq="15min")
    return d.q.reindex(grade)


def instantanea(cod: str) -> pd.Series:
    d = bruto(cod)
    grade = pd.date_range(T0, "2023-12-31 23:00", freq="h")
    return d.q.reindex(grade)


def cota_barramento_gp() -> pd.Series:
    d = bruto("62776750")
    h = d.h[d.h >= 10000]
    hh = h.groupby(h.index.floor("h")).mean()
    med30 = hh.rolling("30D", center=True, min_periods=48).median()
    hh = hh[(hh - med30).abs() <= 150]
    grade = pd.date_range(T0, "2023-12-31 23:00", freq="h")
    return hh.reindex(grade)


def horaria_publica(cod: str) -> pd.Series:
    pub = pd.read_parquet(PUB)
    g = pub[(pub.codigo == cod) & (pub.q > 0)]
    s = g.groupby(g.t_loc.dt.floor("h")).q.mean()
    grade = pd.date_range(T0, "2023-12-31 23:00", freq="h")
    return s.reindex(grade)


def chuva_tel_horaria() -> pd.DataFrame:
    """Posto x hora (hora local de fim do intervalo), só postos-ano aprovados em u10."""
    c = pd.read_parquet(SAIDA / "chuva_tel_horaria.parquet")
    return c.pivot_table(index="hora_fim", columns="codigo", values="p_mm", aggfunc="sum")


def chuva_conv_areal() -> pd.DataFrame:
    a = pd.read_csv(SAIDA / "chuva_conv_areal_diaria.csv", parse_dates=["data"])
    return a.set_index("data")
