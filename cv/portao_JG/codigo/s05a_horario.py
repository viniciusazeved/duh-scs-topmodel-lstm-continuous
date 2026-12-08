"""Passo 2a: série horária de cota e vazão de cada estação (CRITERIOS 2.1.1 a 2.1.3).

Carimbo sem fuso da ANA lido como UTC-3 fixo e convertido para UTC. Leitura válida: vazão finita e > 0; cota
finita e > 0. Valor horário: média das leituras válidas na hora UTC. Trecho constante de 168 h ou mais (mesmo valor
em horas válidas consecutivas, contando através de lacunas) vira ausente, separadamente para cota e vazão.
Saídas: dados/derivados/horario.parquet (longo) e saida/cobertura_horaria_ano.csv, saida/trechos_constantes.csv,
saida/status_telemetria.csv (distribuição das marcas de situação que a API devolve).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from comum import DADOS, SAIDA, configura_log, log

GRUPOS = ["JG", "BURI"]
MIN_CONST_H = 168


def le_grupo(nome: str) -> pd.DataFrame:
    df = pd.read_parquet(DADOS / "telemetria" / f"telem_{nome}_longo.parquet")
    df["codigo"] = df.codigoestacao.astype(str).str.zfill(8)
    t = pd.to_datetime(df.Data_Hora_Medicao.str.replace(r"\.\d+$", "", regex=True), format="%Y-%m-%d %H:%M:%S")
    df["t_utc"] = (t + pd.Timedelta(hours=3)).dt.tz_localize("UTC")
    for c_src, c_dst in (("Cota_Adotada", "cota"), ("Vazao_Adotada", "vazao")):
        df[c_dst] = pd.to_numeric(df[c_src], errors="coerce")
    df.loc[~(np.isfinite(df.vazao) & (df.vazao > 0)), "vazao"] = np.nan
    df.loc[~(np.isfinite(df.cota) & (df.cota > 0)), "cota"] = np.nan
    return df


def trechos_constantes(s: pd.Series, cod: str, var: str) -> tuple[pd.Series, list[dict]]:
    v = s.dropna()
    if v.empty:
        return s, []
    muda = np.r_[True, v.values[1:] != v.values[:-1]]
    grp = np.cumsum(muda)
    tam = pd.Series(grp).map(pd.Series(grp).value_counts()).values
    ruim = tam >= MIN_CONST_H
    regs = []
    if ruim.any():
        idx_ruim = v.index[ruim]
        for g in np.unique(grp[ruim]):
            sel = v.index[grp == g]
            regs.append({"codigo": cod, "variavel": var, "valor": float(v[sel[0]]), "inicio_utc": sel[0],
                         "fim_utc": sel[-1], "horas_iguais": len(sel)})
        s = s.copy()
        s.loc[idx_ruim] = np.nan
    return s, regs


def main() -> None:
    configura_log("s05a_horario")
    partes, consts, status = [], [], []
    for nome in GRUPOS:
        df = le_grupo(nome)
        for col in ("Cota_Adotada_Status", "Vazao_Adotada_Status"):
            st = df.groupby(["codigo", col]).size().rename("n").reset_index().rename(columns={col: "status"})
            st["campo"] = col
            status.append(st)
        df["hora"] = df.t_utc.dt.floor("h")
        h = df.groupby(["codigo", "hora"]).agg(cota_cm=("cota", "mean"), vazao_m3s=("vazao", "mean"),
                                                n_leit=("vazao", "count"), n_leit_cota=("cota", "count"))
        h = h.reset_index()
        for cod, g in h.groupby("codigo"):
            g = g.set_index("hora").sort_index()
            for var in ("vazao_m3s", "cota_cm"):
                g[var], regs = trechos_constantes(g[var], cod, var)
                consts += regs
            g["codigo"] = cod
            partes.append(g.reset_index())
    hor = pd.concat(partes, ignore_index=True)
    (DADOS / "derivados").mkdir(parents=True, exist_ok=True)
    hor.to_parquet(DADOS / "derivados" / "horario.parquet", index=False)
    pd.concat(status).to_csv(SAIDA / "status_telemetria.csv", index=False)
    pd.DataFrame(consts).to_csv(SAIDA / "trechos_constantes.csv", index=False)

    hor["ano"] = hor.hora.dt.year
    cob = hor.groupby(["codigo", "ano"]).agg(h_vazao=("vazao_m3s", "count"), h_cota=("cota_cm", "count"),
                                              q_media=("vazao_m3s", "mean")).reset_index()
    horas_ano = cob.ano.map(lambda a: (pd.Timestamp(f"{a + 1}-01-01") - pd.Timestamp(f"{a}-01-01")).days * 24)
    cob["cob_vazao"] = (cob.h_vazao / horas_ano).round(3)
    cob["cob_cota"] = (cob.h_cota / horas_ano).round(3)
    cob.to_csv(SAIDA / "cobertura_horaria_ano.csv", index=False)
    piv = cob.pivot(index="codigo", columns="ano", values="cob_vazao")
    log.info("cobertura anual da vazão horária:\n%s", piv.to_string())
    log.info("trechos constantes de 168 h ou mais: %d", len(consts))
    for r in consts:
        log.info("   %s", r)


if __name__ == "__main__":
    main()
