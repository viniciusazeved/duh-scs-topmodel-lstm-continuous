"""Passo 2e: medições de descarga da ANA contra a curva cadastrada válida na data (conferência das curvas).

Para cada medição (resumo de descarga): vazão medida dividida pela vazão da curva cadastrada aplicada à cota medida,
usando a curva cuja validade contém a data (ou a mais recente, se nenhuma contiver). Também compara a vazão medida
com a vazão telemétrica adotada na mesma hora. Saída: saida/medicoes_vs_curva.csv e resumo por estação e ano no log.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from comum import DADOS, SAIDA, configura_log, log


def main() -> None:
    configura_log("s05e_medicoes_vs_curva")
    md = pd.read_csv(SAIDA / "medicoes_descarga.csv", dtype={"codigo": str})
    cv = pd.read_csv(SAIDA / "curvas_descarga.csv", dtype={"codigo": str})
    cv["ini"] = pd.to_datetime(cv.Periodo_Validade_Inicio.str[:10])
    cv["fim"] = pd.to_datetime(cv.Periodo_Validade_Fim.str[:10])
    md["t"] = pd.to_datetime(md.data_hora.str[:19])
    md = md[md.t >= "2012-01-01"].copy()
    hor = pd.read_parquet(DADOS / "derivados" / "horario.parquet")
    hor["hora_local"] = hor.hora.dt.tz_convert(None) - pd.Timedelta(hours=3)
    linhas = []
    for _, m in md.iterrows():
        c = cv[cv.codigo == m.codigo]
        if c.empty or pd.isna(m.cota_cm):
            continue
        val = c[(c.ini <= m.t) & (c.fim >= m.t)]
        usada = "válida na data"
        if val.empty:
            val = c[c.ini == c.ini.max()]
            usada = "mais recente (fora da validade)"
        seg = val[(val.Cota_Minima <= m.cota_cm) & (val.Cota_Maxima >= m.cota_cm)]
        if seg.empty:
            seg = val.iloc[[(val.Cota_Maxima - m.cota_cm).abs().argmin()]]
        s = seg.iloc[0]
        h = m.cota_cm / 100.0
        qc = s.Coef_a * (h - s.Coef_h0) ** s.Coef_n if h > s.Coef_h0 else np.nan
        tel = hor[(hor.codigo == m.codigo) & (hor.hora_local.dt.floor("h") == m.t.floor("h"))]
        linhas.append({"codigo": m.codigo, "data_hora_local": m.t, "cota_cm": m.cota_cm, "q_medida": m.vazao_m3s,
                       "q_curva": qc, "medida_sobre_curva": m.vazao_m3s / qc if qc else np.nan,
                       "curva": s.Numero_Curva, "curva_usada": usada,
                       "q_telem_mesma_hora": tel.vazao_m3s.mean() if len(tel) else np.nan,
                       "cota_telem_mesma_hora": tel.cota_cm.mean() if len(tel) else np.nan, "nivel": m.nivel})
    out = pd.DataFrame(linhas)
    out["medida_sobre_telem"] = out.q_medida / out.q_telem_mesma_hora
    out["cota_medida_menos_telem_cm"] = out.cota_cm - out.cota_telem_mesma_hora
    out.to_csv(SAIDA / "medicoes_vs_curva.csv", index=False)
    out["ano"] = out.data_hora_local.dt.year
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    res = out.groupby(["codigo", "ano"]).agg(n=("q_medida", "size"),
                                             med_sobre_curva=("medida_sobre_curva", "median"),
                                             med_sobre_telem=("medida_sobre_telem", "median"),
                                             dif_cota_cm=("cota_medida_menos_telem_cm", "median")).round(3)
    log.info("medições contra a curva e a telemetria, por estação e ano:\n%s", res.to_string())


if __name__ == "__main__":
    main()
