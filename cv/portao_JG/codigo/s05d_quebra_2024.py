"""Passo 2d: tabela da quebra de 2024 e datas das mudanças (passo 2 do pedido).

  saida/quebra_2024_mensal.csv   2022-01 a 2025-12: razões mensais de vazão do alvo (62776800) contra 62776780,
                                 62776580 e 62780700, corrigidas pela área e pareadas nas mesmas horas; diferenças
                                 medianas de cota entre os postos; vazão telemétrica dividida pela curva cadastrada
                                 aplicada à cota, em cada posto
  saida/quebra_2024_eventos.csv  primeira hora em que cada mudança aparece: degrau de cota (salto de 20 cm ou mais em
                                 até 2 h na diferença contra o 62776800) e troca da relação cota e vazão (vazão
                                 telemétrica fora de 2% da curva cadastrada por 72 h seguidas ou mais)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from comum import DADOS, SAIDA, configura_log, log

ALVO = "62776800"
OUTROS = ["62776780", "62776580", "62780700"]


def main() -> None:
    configura_log("s05d_quebra_2024")
    inv = pd.read_parquet(DADOS / "inventario" / "inventario_SP_PR.parquet").set_index("codigo").area_km2
    hor = pd.read_parquet(DADOS / "derivados" / "horario.parquet")
    hor = hor[hor.codigo.isin([ALVO, *OUTROS])]
    q = hor.pivot_table(index="hora", columns="codigo", values="vazao_m3s")
    c = hor.pivot_table(index="hora", columns="codigo", values="cota_cm")
    idx = q.index.union(c.index)
    q, c = q.reindex(idx), c.reindex(idx)
    sel = (q.index >= "2022-01-01") & (q.index < "2026-01-01")
    q, c = q[sel], c[sel]
    mes = q.index.tz_convert(None).to_period("M")
    linhas = []
    for p in pd.period_range("2022-01", "2025-12", freq="M"):
        m = mes == p
        reg = {"mes": str(p)}
        for o in OUTROS:
            ok = m & q[ALVO].notna() & q[o].notna()
            reg[f"razaoQ_800_{o}"] = ((q.loc[ok, ALVO].mean() / inv[ALVO]) / (q.loc[ok, o].mean() / inv[o])
                                      if ok.sum() else np.nan)
            reg[f"horas_{o}"] = int(ok.sum())
            okc = m & c[ALVO].notna() & c[o].notna()
            reg[f"difH_{o}_menos_800_cm"] = float((c.loc[okc, o] - c.loc[okc, ALVO]).median()) if okc.sum() else np.nan
        linhas.append(reg)
    tab = pd.DataFrame(linhas)
    cvt = pd.read_csv(SAIDA / "escala_curva_vs_telemetria.csv", dtype={"codigo": str})
    piv = cvt.pivot(index="mes", columns="codigo", values="mediana_q_tel_sobre_q_curva")
    piv.columns = [f"Qtel_sobre_curva_{x}" for x in piv.columns]
    tab = tab.merge(piv, left_on="mes", right_index=True, how="left")
    tab.round(4).to_csv(SAIDA / "quebra_2024_mensal.csv", index=False)

    # eventos: degraus de cota contra o alvo e trocas da relação cota e vazão
    ev = []
    for o in OUTROS:
        d = (c[o] - c[ALVO]).dropna()
        salto = d.diff(2).abs()
        for t in salto[salto >= 20].index:
            antes = d[(d.index < t - pd.Timedelta(hours=2)) & (d.index >= t - pd.Timedelta(days=3))].median()
            depois = d[(d.index > t) & (d.index <= t + pd.Timedelta(days=3))].median()
            if abs(depois - antes) >= 20:
                ev.append({"posto": o, "tipo": "degrau de cota contra o 62776800", "hora_utc": t,
                           "dif_antes_cm": antes, "dif_depois_cm": depois})
    ev = pd.DataFrame(ev)
    if not ev.empty:  # mantém o primeiro registro de cada salto (horas seguidas do mesmo salto)
        ev = ev.sort_values(["posto", "hora_utc"])
        ev = ev[ev.groupby("posto").hora_utc.diff().fillna(pd.Timedelta(days=99)) > pd.Timedelta(hours=6)]
    cv = pd.read_csv(SAIDA / "curvas_descarga.csv", dtype=str)
    ev2 = []
    for cod in [ALVO, *OUTROS]:
        cc = cv[cv.codigo == cod].copy()
        for col in ("Coef_a", "Coef_h0", "Coef_n", "Cota_Minima", "Cota_Maxima"):
            cc[col] = cc[col].astype(float)
        cc = cc[cc.Periodo_Validade_Inicio == cc.Periodo_Validade_Inicio.max()]
        h = hor[(hor.codigo == cod) & hor.cota_cm.notna() & hor.vazao_m3s.notna()].set_index("hora").sort_index()
        h = h[h.index >= "2020-01-01"]
        qc = pd.Series(np.nan, index=h.index)
        for _, s in cc.iterrows():
            mm = (h.cota_cm >= s.Cota_Minima) & (h.cota_cm <= s.Cota_Maxima) & (h.cota_cm / 100 > s.Coef_h0)
            qc[mm] = s.Coef_a * (h.cota_cm[mm] / 100 - s.Coef_h0) ** s.Coef_n
        fora = ((h.vazao_m3s / qc - 1).abs() > 0.02)
        grp = (fora != fora.shift()).cumsum()
        runs = fora.groupby(grp).agg(["first", "size"])
        for g, r in runs[runs["first"] & (runs["size"] >= 72)].iterrows():
            idx = fora.index[grp == g]
            rel = (h.vazao_m3s / qc)[idx]
            ev2.append({"posto": cod, "tipo": "vazão fora da curva cadastrada (72 h ou mais)", "hora_utc": idx[0],
                        "fim_utc": idx[-1], "horas": len(idx), "mediana_Qtel_sobre_curva": float(rel.median())})
    ev = pd.concat([ev, pd.DataFrame(ev2)], ignore_index=True)
    ev.to_csv(SAIDA / "quebra_2024_eventos.csv", index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", 30)
    log.info("tabela mensal 2022 a 2025:\n%s", tab.round(3).to_string(index=False))
    log.info("eventos:\n%s", ev.to_string(index=False))


if __name__ == "__main__":
    main()
