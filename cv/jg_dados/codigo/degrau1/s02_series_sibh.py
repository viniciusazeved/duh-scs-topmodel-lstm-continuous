"""Degrau 1, passo s02: séries diárias do SP Águas (base histórica do SIBH), conferência da convenção do dia, C1,
valores impossíveis e acréscimos à rede convencional da ANA (critérios 3, 4.5 e 5 e mudança de 01:55 do
`../../chuva/degrau1/CRITERIOS_DEGRAU1.md`).

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B s02_series_sibh.py
Saídas em ../../chuva/degrau1/: sibh_series_diarias_62776800.parquet, convencao_por_posto_62776800.csv,
acrescimos_sibh_62776800.parquet, acrescimos_meta_62776800.csv, acrescimos_por_posto_ano_62776800.csv,
sibh_acima_200mm_62776800.csv e relatorio_s02_series.json.
"""

from __future__ import annotations

import json
import re
import sys
from calendar import monthrange
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import deg1_lib as dl  # noqa: E402
import deg1_pipeline as dp  # noqa: E402
import chuva_lib as cl  # noqa: E402

JAN0, JAN1 = pd.Timestamp("2015-12-01"), pd.Timestamp("2026-01-07")
DEC0, DEC1 = pd.Timestamp("2016-01-01"), pd.Timestamp("2023-12-31")
ORDEM_K = (0, -1, 1)
ORDEM_TIPO = {"prefixo_exato": 0, "prefixo_sufixo": 1, "ate_200m": 2}


def valor(v) -> tuple[float, str]:
    if v is None:
        return np.nan, "vazio"
    s = str(v).strip()
    if s in ("", "-"):
        return np.nan, "traco_ou_vazio"
    try:
        return float(s.replace(",", ".")), "numero"
    except ValueError:
        return np.nan, "texto:" + s[:12]


def le_historico() -> tuple[dict[str, pd.Series], dict]:
    regs = dl.le_bruto(dl.BRUTOS / "sibh_historico.jsonl.gz")
    linhas: dict[str, dict[int, dict]] = {}
    for r in regs:
        if r.get("situacao") != "ok":
            continue
        pref = r["prefixo"]
        linhas.setdefault(pref, {})
        for x in json.loads(r["texto"])["json"].get("data") or []:
            if str(x.get("station_prefix", "")).strip().upper() == pref:
                linhas[pref][int(x["id"])] = x
    series, info = {}, {}
    for pref, por_id in linhas.items():
        tipos = Counter()
        por_mes: dict[tuple[int, int], list[dict]] = {}
        for x in por_id.values():
            por_mes.setdefault((int(x["year"]), int(x["month"])), []).append(x)
        dias, vals = [], []
        n_dup_mes, n_dup_desfeito = 0, 0
        for (a, m), xs in por_mes.items():
            nd = monthrange(a, m)[1]
            if len(xs) > 1:
                n_dup_mes += 1
            for di in range(1, nd + 1):
                vv = []
                for x in xs:
                    v, t = valor((x.get("values") or [None] * 31)[di - 1] if len(x.get("values") or []) >= di else None)
                    tipos[t if not t.startswith("texto:") else "texto"] += 1
                    if t.startswith("texto:"):
                        tipos[t] += 1
                    if not np.isnan(v):
                        vv.append(v)
                if not vv:
                    continue
                if len(xs) > 1 and len(set(vv)) > 1:
                    n_dup_desfeito += 1
                    continue
                dias.append(pd.Timestamp(a, m, di))
                vals.append(vv[0])
        s = pd.Series(vals, index=pd.DatetimeIndex(dias), dtype=float).sort_index()
        neg = int((s < 0).sum())
        imp = int((s > dl.MAX_DIARIO).sum())
        s = s.mask((s < 0) | (s > dl.MAX_DIARIO)).dropna()
        series[pref] = s
        info[pref] = {"linhas_mensais": len(por_id), "meses_repetidos": n_dup_mes, "dias_repetidos_divergentes": n_dup_desfeito,
                      "tipos_de_valor": dict(tipos), "negativos": neg, "acima_1825": imp,
                      "primeiro_dia": str(s.index.min().date()) if len(s) else None,
                      "ultimo_dia": str(s.index.max().date()) if len(s) else None,
                      "dias_validos_janela": int(((s.index >= JAN0) & (s.index <= JAN1)).sum()),
                      "dias_validos_2016_2023": int(((s.index >= DEC0) & (s.index <= DEC1)).sum())}
    return series, info


def casados(txt: str) -> list[dict]:
    out = []
    for m in re.finditer(r"(\w+)\(([a-z_]+),(\d+) m(,rede)?\)", str(txt or "")):
        out.append({"codigo": m.group(1), "tipo": m.group(2), "dist_m": float(m.group(3)), "na_rede": bool(m.group(4))})
    return out


def compara(s: pd.Series, a: pd.Series, k: int) -> dict:
    sk = s.copy()
    sk.index = sk.index + pd.Timedelta(days=k)
    j = pd.concat([sk.rename("s"), a.rename("a")], axis=1, join="inner").dropna()
    chuv = j[(j.s >= 1) | (j.a >= 1)]
    return {"dias_comum": int(len(j)), "dias_chuvosos": int(len(chuv)),
            "frac_iguais_chuvosos": float((np.abs(chuv.s - chuv.a) <= 0.1).mean()) if len(chuv) else np.nan,
            "frac_iguais_todos": float((np.abs(j.s - j.a) <= 0.1).mean()) if len(j) else np.nan,
            "corr": float(j.corr().iloc[0, 1]) if len(j) > 2 else np.nan,
            "razao_soma": float(j.s.sum() / j.a.sum()) if len(j) and j.a.sum() > 0 else np.nan}


def main() -> None:
    dl.inicia_log("s02")
    rel = {"inicio": dl.agora_local()}
    u = pd.read_csv(dl.D1 / "universo_sibh_62776800.csv")
    series, info = le_historico()
    print("postos com linha na base histórica:", sum(1 for s in series.values() if len(s)), "de", len(u))
    longo = pd.concat([s.rename("chuva_mm").rename_axis("data").reset_index().assign(prefixo=p)
                       for p, s in series.items() if len(s)], ignore_index=True)
    longo.to_parquet(dl.D1 / "sibh_series_diarias_62776800.parquet", index=False)
    rel["leitura"] = info

    d = dp.dados_etapa3()
    conv, meta, piv = d["conv"], d["meta"], d["piv"]
    rede = set(conv.columns)
    tel = set(piv.columns)
    print("rede da ANA depois da C1:", len(rede), "séries; telemétricos:", len(tel))

    # critério 4.5 (i): defasagem por posto repetido contra a série da ANA do mesmo posto
    linhas = []
    dec = {}
    for _, p in u.iterrows():
        pref = p.prefixo
        s = series.get(pref, pd.Series(dtype=float))
        s = s[(s.index >= JAN0 - pd.Timedelta(days=2)) & (s.index <= JAN1 + pd.Timedelta(days=2))]
        r = {"prefixo": pref, "classe": p.classe, "coluna": p.coluna, "fonte": p.fonte, "dias_validos_janela": int(len(s)),
             "decisao_4_5_i": None, "k_posto": None, "frac_no_k": None}
        if p.classe == "repete" and p.coluna in rede and len(s):
            a = conv[p.coluna].dropna()
            cmp_ = {k: compara(s, a, k) for k in ORDEM_K}
            for k in ORDEM_K:
                for kk, vv in cmp_[k].items():
                    r[f"{kk}_k{k:+d}"] = vv
            if cmp_[0]["dias_comum"] >= 100:
                fr = {k: (-1.0 if np.isnan(cmp_[k]["frac_iguais_chuvosos"]) else cmp_[k]["frac_iguais_chuvosos"])
                      for k in ORDEM_K}
                kbest = max(ORDEM_K, key=lambda k: (fr[k], -ORDEM_K.index(k)))
                r["k_posto"] = kbest
                r["frac_no_k"] = fr[kbest]
                r["decisao_4_5_i"] = "fica" if fr[kbest] >= 0.5 else "sai_nao_e_a_mesma_serie"
            else:
                r["decisao_4_5_i"] = "sem_100_dias_em_comum"
        linhas.append(r)
        dec[pref] = r
    tab = pd.DataFrame(linhas)

    # 4.5 (ii): defasagem da fonte
    fica = tab[tab.decisao_4_5_i == "fica"]
    k_fonte = {}
    for fonte, g in fica.groupby("fonte"):
        cnt = Counter(int(k) for k in g.k_posto)
        k_fonte[fonte] = max(ORDEM_K, key=lambda k: (cnt.get(k, 0), -ORDEM_K.index(k)))
    rel["defasagem_da_fonte"] = {str(k): int(v) for k, v in k_fonte.items()}
    print("defasagem da fonte:", rel["defasagem_da_fonte"])
    tab["k_usado"] = [int(r.k_posto) if r.get("decisao_4_5_i") == "fica" else int(k_fonte.get(r.fonte, 0))
                      for _, r in tab.iterrows()]

    # postos que seguem (classe novo ou repete, com dado, sem saída em 4.5 i)
    seguem = tab[(tab.classe.isin(["novo", "repete"])) & (tab.dias_validos_janela > 0) &
                 (tab.decisao_4_5_i.fillna("") != "sai_nao_e_a_mesma_serie")]
    sh = {}
    for _, r in seguem.iterrows():
        s = series[r.prefixo].copy()
        s.index = s.index + pd.Timedelta(days=int(r.k_usado))
        sh[r.prefixo] = s[(s.index >= JAN0) & (s.index <= JAN1)]

    # 4.5 (iii): teste 3.7 só com as séries do SIBH
    up = u.set_index("prefixo")
    meta_s = pd.DataFrame({"lat": [float(up.at[p, "lat"]) for p in sh], "lon": [float(up.at[p, "lon"]) for p in sh],
                           "nome": [str(up.at[p, "nome"]) for p in sh]}, index=[f"SIBH_{p}" for p in sh])
    meta_all = pd.concat([meta[["lat", "lon", "nome"]], meta_s])
    conv_s = pd.DataFrame({f"SIBH_{p}": s for p, s in sh.items()})
    m0 = piv.copy()
    m0.index = m0.index.tz_convert(None) - cl.TZ
    m0 = m0.mask(m0 > cl.PARAMS.cap)
    t37 = cl.casa_convencao(m0, conv_s, meta_all, cl.PARAMS, dl.EPSG) if len(conv_s.columns) else {"n_pares": 0}
    rel["teste_3_7_sibh"] = {k: v for k, v in t37.items() if k != "pares"}
    rel["teste_3_7_sibh"]["pares"] = [list(x) for x in t37.get("pares", [])]
    print("teste 3.7 com as séries do SIBH:", rel["teste_3_7_sibh"])
    if t37.get("n_pares", 0) > 0 and t37["desloc_dias"] != 0:
        rel["parada"] = "teste 3.7 com as séries do SIBH deu deslocamento diferente de 0 (critério 4.5 iii)"
        dl.grava_json(dl.D1 / "relatorio_s02_series.json", rel)
        tab.to_csv(dl.D1 / "convencao_por_posto_62776800.csv", index=False)
        raise SystemExit("PARADA: " + rel["parada"])

    # 5.3: C1 para série do SIBH que repete um telemétrico
    c1 = []
    for p in sh:
        tels = [c["codigo"] for c in casados(up.at[p, "casados"]) if c["codigo"] in tel]
        if tels:
            cc, t = cl.c1_convencionais(piv[[tels[0]]], conv_s[[f"SIBH_{p}"]].rename(columns={f"SIBH_{p}": tels[0]}))
            c1.append({"prefixo": p, "telemetrico": tels[0], **t.iloc[0].to_dict()})
    rel["c1_sibh"] = c1
    sai_c1 = {r["prefixo"] for r in c1 if r.get("sai")}
    print("C1 nas séries do SIBH:", c1 if c1 else "nenhuma série do SIBH repete um telemétrico")

    # 3.4 e 3.5: acréscimos (novo e continuação)
    acres = []
    pend: dict[str, list] = {}
    for p, s in sh.items():
        if p in sai_c1:
            continue
        r = up.loc[p]
        if r.classe == "novo" or (r.classe == "repete" and str(r.coluna).startswith("SIBH_")):
            tipo = "novo" if r.classe == "novo" else "continuacao_fora_da_rede"
            for dd, v in s.items():
                acres.append({"coluna": r.coluna, "data": dd, "chuva_mm": v, "prefixo": p, "tipo": tipo})
        else:
            cs = casados(r.casados)
            na_rede = [c["codigo"] for c in cs if c["codigo"] in rede]
            pri = next((ORDEM_TIPO[c["tipo"]], c["dist_m"]) for c in cs if c["codigo"] == r.coluna)
            pend.setdefault(r.coluna, []).append((pri, p, s, na_rede))
    for col, lst in pend.items():
        lst.sort(key=lambda t: t[0])
        ja = set()
        for _, p, s, na_rede in lst:
            ana_tem = conv[na_rede].reindex(s.index).notna().any(axis=1)
            livre = s[~ana_tem.to_numpy() & ~s.index.isin(list(ja))]
            for dd, v in livre.items():
                acres.append({"coluna": col, "data": dd, "chuva_mm": v, "prefixo": p, "tipo": "continuacao"})
            ja |= set(livre.index)
    ac = pd.DataFrame(acres, columns=["coluna", "data", "chuva_mm", "prefixo", "tipo"])
    ac.to_parquet(dl.D1 / "acrescimos_sibh_62776800.parquet", index=False)
    novas = sorted({c for c in ac.coluna if str(c).startswith("SIBH_")})
    mt = []
    for c in novas:
        p = c[5:]
        mt.append({"codigo": c, "nome": up.at[p, "nome"], "lat": up.at[p, "lat"], "lon": up.at[p, "lon"],
                   "dist_km": up.at[p, "dist_km"], "dentro": bool(up.at[p, "dentro"]), "Operadora_Sigla": "SP ÁGUAS (SIBH)",
                   "Tipo_Estacao_Pluviometro": 1, "Estacao_Nome": up.at[p, "nome"]})
    pd.DataFrame(mt).to_csv(dl.D1 / "acrescimos_meta_62776800.csv", index=False, encoding="utf-8")

    # contagens
    ac["ano"] = pd.to_datetime(ac.data).dt.year
    pa = ac.groupby(["prefixo", "coluna", "tipo", "ano"]).size().unstack(fill_value=0)
    pa.to_csv(dl.D1 / "acrescimos_por_posto_ano_62776800.csv")
    dec_mask = (pd.to_datetime(ac.data) >= DEC0) & (pd.to_datetime(ac.data) <= DEC1)
    rel["acrescimos"] = {"total_dias": int(len(ac)), "dias_2016_2023": int(dec_mask.sum()),
                         "dias_2016_2023_por_tipo": ac[dec_mask].groupby("tipo").size().to_dict(),
                         "por_posto_2016_2023": ac[dec_mask].groupby(["prefixo", "coluna", "tipo"]).size().reset_index(
                             name="dias").to_dict(orient="records"),
                         "por_ano_e_tipo": {f"{a}|{t}": int(n) for (a, t), n in ac.groupby(["ano", "tipo"]).size().items()},
                         "colunas_novas": novas}
    rel["degrau_sem_efeito"] = bool(dec_mask.sum() == 0)
    print("acréscimos:", {k: v for k, v in rel["acrescimos"].items() if k != "por_posto_2016_2023"})
    print(pd.DataFrame(rel["acrescimos"]["por_posto_2016_2023"]).to_string(index=False))

    # valores acima de 200 mm (só relato), com os 3 convencionais da ANA mais próximos no mesmo dia
    big = []
    px, py = cl.xy(meta, list(conv.columns), dl.EPSG)
    for p, s in sh.items():
        sx, sy = cl.xy(meta_s.rename(index=lambda x: x), [f"SIBH_{p}"], dl.EPSG)
        dist = np.hypot(px - sx.iloc[0], py - sy.iloc[0]).sort_values()
        for dd, v in s[s > 200].items():
            viz = [(c, round(float(dist[c]) / 1000, 1), conv.at[dd, c] if dd in conv.index else np.nan)
                   for c in dist.index if dd in conv.index and pd.notna(conv.at[dd, c])][:3]
            big.append({"prefixo": p, "data": str(dd.date()), "chuva_mm": v,
                        "vizinhos_ana": "; ".join(f"{c} a {k} km: {x:.1f}" for c, k, x in viz)})
    pd.DataFrame(big).to_csv(dl.D1 / "sibh_acima_200mm_62776800.csv", index=False, encoding="utf-8")
    rel["acima_200mm"] = big

    tab.to_csv(dl.D1 / "convencao_por_posto_62776800.csv", index=False, float_format="%.4f")
    rel["convencao_por_posto"] = tab.replace({np.nan: None}).to_dict(orient="records")
    rel["sha256"] = {f.name: dl.sha256(f) for f in (dl.D1 / "sibh_series_diarias_62776800.parquet",
                                                    dl.D1 / "acrescimos_sibh_62776800.parquet")}
    rel["fim"] = dl.agora_local()
    dl.grava_json(dl.D1 / "relatorio_s02_series.json", rel)
    pd.set_option("display.width", 250)
    cols = [c for c in ["prefixo", "classe", "coluna", "fonte", "dias_validos_janela", "dias_comum_k+0",
                        "frac_iguais_chuvosos_k-1", "frac_iguais_chuvosos_k+0", "frac_iguais_chuvosos_k+1", "corr_k+0",
                        "razao_soma_k+0", "k_posto", "decisao_4_5_i", "k_usado"] if c in tab.columns]
    print(tab[tab.dias_validos_janela > 0][cols].to_string(index=False))
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
