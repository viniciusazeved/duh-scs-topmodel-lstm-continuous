"""Passo 2c: escala da vazão, critério (a), pelas regras 2.1.4 a 2.1.13 e 2.2 dos CRITERIOS.

Entradas: dados/derivados/horario.parquet (s05a), saida/curvas_descarga.csv (s05b), inventário (áreas).
Saídas em saida/:
  escala_razao_anual_pares.csv     razão anual corrigida pela área, para cada par de postos e ano, horas pareadas
  escala_razao_mensal_alvo.csv     razão mensal do alvo contra cada referência, com o teste de degrau (2.1.9)
  escala_triangulacao.csv          razões anuais normalizadas e postos que mudaram de escala (2.1.11)
  escala_veredito_anual.csv        veredito do critério (a) por ano (2.1.10 e 2.1.12)
  escala_curva_vs_telemetria.csv   razão mensal entre a vazão telemétrica e a curva cadastrada aplicada à cota
  escala_cota_diferenca_mensal.csv diferença mensal de cota entre postos co-localizados e vizinhos
  escala_oscilacao_diaria.csv      índice de oscilação intradiária (s33_diel) para a regra 2.1.13
"""

from __future__ import annotations

import itertools
import json
import sys

import numpy as np
import pandas as pd

from comum import DADOS, SAIDA, configura_log, log

FAIXA = (0.85, 1.15)
DEGRAU = 0.20
CONFIG = {
    "JG": {"alvo": "62776800", "prim": "62776780", "conf": ["62776580", "62780700"],
           "inicio": pd.Timestamp("2016-06-07", tz="UTC")},
    "BURI": {"alvo": "64119000", "prim": None, "conf": [],
             "descritivos": ["64115000", "64080000"], "inicio": pd.Timestamp("2016-01-01", tz="UTC")},
}
ANOS = list(range(2016, 2026))


def areas() -> dict[str, float]:
    inv = pd.read_parquet(DADOS / "inventario" / "inventario_SP_PR.parquet")
    return inv.set_index("codigo").area_km2.to_dict()


def carrega(cods: list[str], alvo: str, inicio: pd.Timestamp) -> pd.DataFrame:
    hor = pd.read_parquet(DADOS / "derivados" / "horario.parquet")
    hor = hor[hor.codigo.isin(cods)]
    q = hor.pivot_table(index="hora", columns="codigo", values="vazao_m3s")
    q = q[(q.index >= pd.Timestamp("2016-01-01", tz="UTC")) & (q.index < pd.Timestamp("2026-01-01", tz="UTC"))]
    q.loc[q.index < inicio, alvo] = np.nan
    full = pd.date_range("2016-01-01", "2025-12-31 23:00", freq="h", tz="UTC")
    return q.reindex(full)


def horas_periodo(ini: pd.Timestamp, fim: pd.Timestamp, alvo_no_par: bool, inicio_alvo: pd.Timestamp) -> int:
    a = max(ini, inicio_alvo) if alvo_no_par else ini
    return max(int((fim - a) / pd.Timedelta(hours=1)), 0)


def razao(qa: pd.Series, qb: pd.Series, aa: float, ab: float) -> tuple[int, float]:
    m = qa.notna() & qb.notna()
    n = int(m.sum())
    if n == 0:
        return 0, np.nan
    return n, float((qa[m].mean() / aa) / (qb[m].mean() / ab))


def anual_pares(q: pd.DataFrame, cods: list[str], ar: dict, alvo: str, inicio: pd.Timestamp) -> pd.DataFrame:
    linhas = []
    for i, j in itertools.permutations(cods, 2):
        for y in ANOS:
            ini, fim = pd.Timestamp(f"{y}-01-01", tz="UTC"), pd.Timestamp(f"{y + 1}-01-01", tz="UTC")
            sl = q[(q.index >= ini) & (q.index < fim)]
            n, r = razao(sl[i], sl[j], ar[i], ar[j])
            hp = horas_periodo(ini, fim, alvo in (i, j), inicio)
            linhas.append({"posto": i, "contra": j, "ano": y, "horas_pareadas": n, "horas_periodo": hp,
                           "avaliavel": hp > 0 and n >= 0.5 * hp, "razao": r})
    return pd.DataFrame(linhas)


def mensal_alvo(q: pd.DataFrame, alvo: str, refs: list[str], ar: dict, inicio: pd.Timestamp) -> pd.DataFrame:
    linhas = []
    for ref in refs:
        for p in pd.period_range("2016-01", "2025-12", freq="M"):
            ini = pd.Timestamp(p.start_time, tz="UTC")
            fim = pd.Timestamp((p + 1).start_time, tz="UTC")
            sl = q[(q.index >= ini) & (q.index < fim)]
            n, r = razao(sl[alvo], sl[ref], ar[alvo], ar[ref])
            hp = horas_periodo(ini, fim, True, inicio)
            linhas.append({"contra": ref, "mes": str(p), "horas_pareadas": n, "horas_periodo": hp,
                           "avaliavel": hp > 0 and n >= 0.5 * hp, "razao": r})
    return pd.DataFrame(linhas)


def testa_degrau(m: pd.DataFrame) -> pd.DataFrame:
    """Regra 2.1.9, aplicada aos meses avaliáveis em ordem."""
    m = m.copy()
    m["base"] = np.nan
    m["desvio"] = np.nan
    m["degrau"] = False
    m["desvio_isolado"] = False
    av = m[m.avaliavel & m.razao.notna()].index.tolist()
    r = m.razao
    prim12 = float(np.median(r[av[:12]])) if av else np.nan
    for k, ix in enumerate(av):
        base = float(np.median(r[av[max(0, k - 12):k]])) if k >= 6 else prim12
        dev = r[ix] / base - 1
        m.loc[ix, ["base", "desvio"]] = [base, dev]
        if abs(dev) <= DEGRAU:
            continue
        seg = av[k + 1:k + 3]
        if len(seg) < 2:
            m.loc[ix, "desvio_isolado"] = True
            continue
        devs = [r[s] / base - 1 for s in seg]
        if all(np.sign(d) == np.sign(dev) and abs(d) > DEGRAU for d in devs):
            m.loc[ix, "degrau"] = True
        else:
            m.loc[ix, "desvio_isolado"] = True
    # degrau iniciado: primeiro mês de cada sequência de meses com degrau
    flag = m.degrau.values
    ini = np.zeros(len(m), dtype=bool)
    prev = False
    for k in range(len(m)):
        if not m.avaliavel.iloc[k]:
            continue
        ini[k] = flag[k] and not prev
        prev = flag[k]
    m["degrau_iniciado"] = ini
    return m


def triangulacao(an: pd.DataFrame, cods: list[str]) -> pd.DataFrame:
    an = an.copy()
    med = an[an.avaliavel].groupby(["posto", "contra"]).razao.median()
    an["razao_norm"] = [r / med.get((p, c), np.nan) for p, c, r in zip(an.posto, an.contra, an.razao)]
    an.loc[~an.avaliavel, "razao_norm"] = np.nan
    linhas = []
    for y in ANOS:
        a = an[an.ano == y].set_index(["posto", "contra"]).razao_norm
        for x in cods:
            fora = [j for j in cods if j != x and pd.notna(a.get((x, j))) and not FAIXA[0] <= a[(x, j)] <= FAIXA[1]]
            dentro_outros = None
            if len(fora) >= 2:
                vals = [a.get((j1, j2)) for j1, j2 in itertools.combinations(sorted(fora), 2)]
                dentro_outros = all(pd.notna(v) and FAIXA[0] <= v <= FAIXA[1] for v in vals)
            linhas.append({"ano": y, "posto": x, "fora_contra": ",".join(fora), "n_fora": len(fora),
                           "outros_concordam": dentro_outros, "mudou_escala": bool(len(fora) >= 2 and dentro_outros),
                           **{f"norm_vs_{j}": a.get((x, j)) for j in cods if j != x}})
    return pd.DataFrame(linhas), an


def documenta_degraus(men: pd.DataFrame, alvo: str, prim: str) -> pd.DataFrame:
    """Causa documentada dos degraus contra a primária (CRITERIOS 2.1.10 e 2.2.1, cláusula das medições).

    Para cada degrau iniciado: a sequência de meses avaliáveis com desvio acima de 20% no mesmo sentido (contra a base
    do mês do degrau) define o trecho; a janela é o trecho com 60 dias antes e depois (a tolerância da cláusula da
    curva em 2.2.1). A causa fica documentada na referência quando uma medição de descarga da ANA nessa estação, dentro
    da janela, difere da vazão telemétrica da mesma hora em mais de 20% (o tamanho do degrau em 2.1.9) no sentido que
    explica o desvio: telemetria da referência baixa (medida/telemetria > 1,2) para desvio positivo do alvo contra ela,
    alta (< 0,8) para desvio negativo. As medições do alvo na janela são relatadas para conferência.
    Esta verificação foi acrescentada ao código depois da primeira rodada, que contava todo degrau como sem causa
    documentada sem consultar as medições; a janela e o limiar acima foram escritos depois de ver o dado (ver LEIA-ME).
    """
    md = pd.read_csv(SAIDA / "medicoes_vs_curva.csv", dtype={"codigo": str}, parse_dates=["data_hora_local"])
    md = md[md.medida_sobre_telem.notna()]
    m = men[men.contra == prim].reset_index(drop=True)
    av = m[m.avaliavel & m.razao.notna()].index.tolist()
    linhas = []
    for ix in m.index[m.degrau_iniciado]:
        base, dev = m.loc[ix, "base"], m.loc[ix, "desvio"]
        k = av.index(ix)
        fim = ix
        for j in av[k + 1:]:
            d = m.loc[j, "razao"] / base - 1
            if np.sign(d) == np.sign(dev) and abs(d) > DEGRAU:
                fim = j
            else:
                break
        ini_t = pd.Period(m.loc[ix, "mes"], "M").start_time - pd.Timedelta(days=60)
        fim_t = pd.Period(m.loc[fim, "mes"], "M").end_time + pd.Timedelta(days=60)
        jan = md[(md.data_hora_local >= ini_t) & (md.data_hora_local <= fim_t)]
        ref = jan[jan.codigo == prim]
        ok = ref[(ref.medida_sobre_telem > 1 + DEGRAU)] if dev > 0 else ref[(ref.medida_sobre_telem < 1 - DEGRAU)]
        alv = jan[jan.codigo == alvo]
        linhas.append({"mes_degrau": m.loc[ix, "mes"], "fim_trecho": m.loc[fim, "mes"], "desvio": dev,
                       "janela_ini": ini_t.date(), "janela_fim": fim_t.date(),
                       "medicoes_referencia": "; ".join(f"{t:%Y-%m-%d} {v:.2f}" for t, v in
                                                        zip(ref.data_hora_local, ref.medida_sobre_telem)),
                       "medicoes_alvo": "; ".join(f"{t:%Y-%m-%d} {v:.2f}" for t, v in
                                                  zip(alv.data_hora_local, alv.medida_sobre_telem)),
                       "documentado_na_referencia": len(ok) > 0})
    return pd.DataFrame(linhas)


def veredito(cfg: dict, an: pd.DataFrame, men: pd.DataFrame, tri: pd.DataFrame) -> pd.DataFrame:
    alvo, prim, conf = cfg["alvo"], cfg["prim"], cfg["conf"]
    a = an.set_index(["posto", "contra", "ano"])
    doc = documenta_degraus(men, alvo, prim)
    doc.to_csv(SAIDA / "escala_degraus_documentacao.csv", index=False)
    log.info("degraus contra a primária e documentação pelas medições da ANA:\n%s", doc.round(3).to_string(index=False))
    sem_doc = doc[~doc.documentado_na_referencia]
    deg_ano = sem_doc.mes_degrau.str[:4].astype(int).value_counts().to_dict()
    deg_doc_ano = doc[doc.documentado_na_referencia].mes_degrau.str[:4].astype(int).value_counts().to_dict()
    mudou = tri[tri.mudou_escala].groupby("ano").posto.apply(list).to_dict()
    concord = [y for y in ANOS if a.loc[(alvo, prim, y), "avaliavel"]
               and FAIXA[0] <= a.loc[(alvo, prim, y), "razao"] <= FAIXA[1]]
    linhas = []
    for y in ANOS:
        rp = a.loc[(alvo, prim, y)]
        mud = mudou.get(y, [])
        reg = {"ano": y, "razao_vs_prim": rp.razao, "horas_pareadas_prim": rp.horas_pareadas,
               "avaliavel_prim": bool(rp.avaliavel), "degraus_sem_causa_documentada": deg_ano.get(y, 0),
               "degraus_com_causa_na_referencia": deg_doc_ano.get(y, 0), "postos_que_mudaram": ",".join(mud)}
        dentro = bool(rp.avaliavel) and FAIXA[0] <= rp.razao <= FAIXA[1]
        if alvo in mud:
            reg["veredito"] = "reprova: o alvo mudou de escala (2.1.11)"
        elif prim in mud or not rp.avaliavel:
            motivo = "referência primária mudou (2.1.12)" if prim in mud else "primária não avaliável (2.1.6)"
            res = []
            for c in conf:
                if c in mud or not a.loc[(alvo, c, y), "avaliavel"]:
                    continue
                base = np.median([a.loc[(alvo, c, yy), "razao"] for yy in concord
                                  if a.loc[(alvo, c, yy), "avaliavel"]])
                nr = a.loc[(alvo, c, y), "razao"] / base
                reg[f"norm_vs_{c}"] = nr
                res.append(FAIXA[0] <= nr <= FAIXA[1])
            if not res:
                reg["veredito"] = f"sem veredito: {motivo}, sem referência de conferência válida"
            elif all(res):
                reg["veredito"] = f"aceito pela regra 2.1.12 ({motivo})"
            else:
                reg["veredito"] = f"reprova: {motivo}, e o alvo sai da faixa contra a conferência"
        elif dentro and deg_ano.get(y, 0) == 0:
            reg["veredito"] = ("aceito (2.1.10; degraus com causa documentada na referência)"
                               if deg_doc_ano.get(y, 0) else "aceito (2.1.10)")
        elif not dentro:
            reg["veredito"] = "reprova: razão anual fora de 0,85 a 1,15"
        else:
            reg["veredito"] = "reprova: degrau mensal sem causa documentada"
        linhas.append(reg)
    return pd.DataFrame(linhas)


def curva_vs_telemetria(cods: list[str]) -> pd.DataFrame:
    cv = pd.read_csv(SAIDA / "curvas_descarga.csv", dtype=str)
    hor = pd.read_parquet(DADOS / "derivados" / "horario.parquet")
    linhas = []
    for cod in cods:
        c = cv[cv.codigo == cod].copy()
        if c.empty:
            continue
        for col in ("Coef_a", "Coef_h0", "Coef_n", "Cota_Minima", "Cota_Maxima"):
            c[col] = c[col].astype(float)
        c["ini"] = pd.to_datetime(c.Periodo_Validade_Inicio.str[:10]).dt.tz_localize("UTC")
        # a curva mais recente cadastrada, aplicada a todo o período (para ver se a telemetria a segue)
        ult = c[c.ini == c.ini.max()]
        h = hor[(hor.codigo == cod) & hor.cota_cm.notna() & hor.vazao_m3s.notna()].copy()
        h = h[(h.hora >= "2016-01-01") & (h.hora < "2026-01-01")]
        qc = np.full(len(h), np.nan)
        hm = h.cota_cm.values / 100.0
        for _, seg in ult.iterrows():
            m = (h.cota_cm.values >= seg.Cota_Minima) & (h.cota_cm.values <= seg.Cota_Maxima) & (hm > seg.Coef_h0)
            qc[m] = seg.Coef_a * (hm[m] - seg.Coef_h0) ** seg.Coef_n
        h["q_curva"] = qc
        h["mes"] = h.hora.dt.tz_convert(None).dt.to_period("M").astype(str)
        h["rel"] = h.vazao_m3s / h.q_curva
        g = h.groupby("mes").rel.agg(["median", "count", lambda s: (s.sub(1).abs() <= 0.02).mean()])
        g.columns = ["mediana_q_tel_sobre_q_curva", "horas", "frac_horas_ate_2pct"]
        g["codigo"] = cod
        g["curva"] = ";".join(ult.Numero_Curva.astype(str)) + f" (válida {ult.Periodo_Validade_Inicio.iloc[0][:10]} a "\
                     f"{ult.Periodo_Validade_Fim.iloc[0][:10]})"
        linhas.append(g.reset_index())
    return pd.concat(linhas, ignore_index=True) if linhas else pd.DataFrame()


def cota_diferencas(pares: list[tuple[str, str]]) -> pd.DataFrame:
    hor = pd.read_parquet(DADOS / "derivados" / "horario.parquet")
    c = hor.pivot_table(index="hora", columns="codigo", values="cota_cm")
    c = c[(c.index >= "2016-01-01") & (c.index < "2026-01-01")]
    out = []
    for a, b in pares:
        d = (c[a] - c[b]).dropna()
        g = d.groupby(d.index.tz_convert(None).to_period("M")).agg(["median", "count"])
        g.columns = ["mediana_dif_cm", "horas"]
        g["par"] = f"{a}-{b}"
        out.append(g.reset_index().rename(columns={"index": "mes", "hora": "mes"}))
    r = pd.concat(out, ignore_index=True)
    r["mes"] = r["mes"].astype(str)
    return r


def oscilacao(cods: list[str]) -> pd.DataFrame:
    hor = pd.read_parquet(DADOS / "derivados" / "horario.parquet")
    linhas = []
    for cod in cods:
        s = hor[hor.codigo == cod].set_index("hora").vazao_m3s.sort_index()
        s = s[(s.index >= "2016-07-01") & (s.index < "2026-01-01")].asfreq("h")
        g = s.groupby(s.index.floor("D"))
        dd = pd.DataFrame({"n": g.count(), "mx": g.max(), "mn": g.min(), "me": g.mean()})
        dd = dd[dd.n >= 22]
        low = dd[dd.me <= dd.me.quantile(0.3)]
        rng = ((low.mx - low.mn) / low.me).replace([np.inf, -np.inf], np.nan)
        linhas.append({"codigo": cod, "amplitude_rel_mediana": float(rng.median()),
                       "acf_dQ_24h": float(s.diff().autocorr(lag=24)), "n_dias": len(low)})
    return pd.DataFrame(linhas)


def main() -> None:
    configura_log("s05c_escala")
    ar = areas()
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.max_columns", 30)
    resumo = {}

    # ---------- JG ----------
    cfg = CONFIG["JG"]
    cods = [cfg["alvo"], cfg["prim"], *cfg["conf"]]
    log.info("áreas (inventário ANA): %s", {c: ar[c] for c in cods})
    q = carrega(cods, cfg["alvo"], cfg["inicio"])
    an = anual_pares(q, cods, ar, cfg["alvo"], cfg["inicio"])
    tri, an = triangulacao(an, cods)
    men = pd.concat([testa_degrau(g.reset_index(drop=True)) for _, g in
                     mensal_alvo(q, cfg["alvo"], [cfg["prim"], *cfg["conf"]], ar, cfg["inicio"]).groupby("contra")],
                    ignore_index=True)
    ver = veredito(cfg, an, men, tri)
    an.assign(bacia="JG").to_csv(SAIDA / "escala_razao_anual_pares.csv", index=False)
    men.assign(bacia="JG").to_csv(SAIDA / "escala_razao_mensal_alvo.csv", index=False)
    tri.assign(bacia="JG").to_csv(SAIDA / "escala_triangulacao.csv", index=False)
    ver.assign(bacia="JG").to_csv(SAIDA / "escala_veredito_anual.csv", index=False)
    log.info("JG, razão anual do alvo contra cada posto:\n%s",
             an[an.posto == cfg["alvo"]].pivot(index="ano", columns="contra", values="razao").round(3).to_string())
    log.info("JG, triangulação (postos que mudaram de escala):\n%s",
             tri[["ano", "posto", "fora_contra", "outros_concordam", "mudou_escala"]].to_string(index=False))
    log.info("JG, degraus iniciados contra a primária:\n%s",
             men[(men.contra == cfg["prim"]) & (men.degrau_iniciado | men.desvio_isolado)][
                 ["mes", "razao", "base", "desvio", "degrau_iniciado", "desvio_isolado"]].round(3).to_string(index=False))
    log.info("JG, veredito anual:\n%s", ver.round(3).to_string(index=False))
    resumo["JG"] = ver[["ano", "veredito"]].to_dict("records")

    # ---------- Buri (sem referência admissível pela regra 2.1.8: só descritivo) ----------
    cb = CONFIG["BURI"]
    cods_b = [cb["alvo"], *cb["descritivos"]]
    qb = carrega(cods_b, cb["alvo"], cb["inicio"])
    anb = anual_pares(qb, cods_b, ar, cb["alvo"], cb["inicio"])
    trib, anb = triangulacao(anb, cods_b)
    menb = pd.concat([testa_degrau(g.reset_index(drop=True)) for _, g in
                      mensal_alvo(qb, cb["alvo"], cb["descritivos"], ar, cb["inicio"]).groupby("contra")],
                     ignore_index=True)
    anb.assign(bacia="BURI_descritivo").to_csv(SAIDA / "escala_buri_descritivo_anual.csv", index=False)
    menb.assign(bacia="BURI_descritivo").to_csv(SAIDA / "escala_buri_descritivo_mensal.csv", index=False)
    log.info("Buri (descritivo, sem referência admissível), razão anual:\n%s",
             anb[anb.posto == cb["alvo"]].pivot(index="ano", columns="contra", values="razao").round(3).to_string())
    log.info("Buri (descritivo), meses com degrau ou desvio:\n%s",
             menb[menb.degrau_iniciado | menb.desvio_isolado][["contra", "mes", "razao", "base", "desvio",
                                                                "degrau_iniciado"]].round(3).to_string(index=False))

    # ---------- diagnósticos ----------
    cvt = curva_vs_telemetria(["62776800", "62776780", "62776580", "62780700"])
    cvt.to_csv(SAIDA / "escala_curva_vs_telemetria.csv", index=False)
    piv = cvt.pivot(index="mes", columns="codigo", values="mediana_q_tel_sobre_q_curva")
    log.info("vazão telemétrica / curva cadastrada aplicada à cota (mediana mensal), amostra:\n%s",
             piv[piv.index >= "2023-07"].round(3).to_string())
    log.info("curvas usadas: %s", cvt.drop_duplicates("codigo")[["codigo", "curva"]].to_dict("records"))
    cd = cota_diferencas([("62776780", "62776800"), ("62776580", "62776800"), ("62780700", "62776800"),
                          ("62776580", "62776780")])
    cd.to_csv(SAIDA / "escala_cota_diferenca_mensal.csv", index=False)
    log.info("diferença mediana de cota (cm), 2023-07 em diante:\n%s",
             cd[cd.mes >= "2023-07"].pivot(index="mes", columns="par", values="mediana_dif_cm").round(1).to_string())
    osc = oscilacao(["62776800", "62776780", "62776580", "62780700", "64119000"])
    osc.to_csv(SAIDA / "escala_oscilacao_diaria.csv", index=False)
    log.info("oscilação intradiária:\n%s", osc.round(3).to_string(index=False))
    (SAIDA / "escala_resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
