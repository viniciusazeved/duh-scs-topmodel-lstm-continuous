"""V2c, passo w01: rede convencional do item 1 da regra (fonte), critério 1 do `../../chuva/v2c/CRITERIOS_V2C.md`.

Os postos do SP Águas com cópia no SIBH são lidos do SIBH, inteiros, na janela de 2015-12-01 a 2026-01-07, e a cópia
da ANA deles sai da rede inteira; os sem cópia no SIBH e os de outras operadoras ficam na ANA; os 4 novos do degrau 1
entram; a C1 continua valendo.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w01_rede_fonte.py
Saídas em ../../chuva/v2c/: rede_item1_62776800.parquet, meta_rede_v2c_62776800.parquet, fonte_por_coluna_62776800.csv,
rede_por_ano_v2c.csv, mudanca_fonte_por_ano.csv e relatorio_w01_rede.json.

Cópia para a V2c3 (item 1 do ../../chuva/v2c3/CRITERIOS_V2C3.md): as saídas vão para --saida (padrão
../../chuva/v2c3/); nada mais muda.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import v2c_lib as vl  # noqa: E402
from v2c_lib import cl, dl  # noqa: E402

ORDEM_TIPO = {"prefixo_exato": 0, "prefixo_sufixo": 1, "ate_200m": 2}


def casados(txt) -> list[dict]:
    """Lê o campo `casados` do universo do degrau 1. O tipo "ate_200m" tem dígitos; a expressão do s02 do degrau 1
    ([a-z_]+) não o lia, sem efeito lá (os postos com esse tipo não tinham dia na janela)."""
    out = []
    for m in re.finditer(r"(\w+)\(([a-z_0-9]+),(\d+) m(,rede)?\)", str(txt or "")):
        out.append({"codigo": m.group(1), "tipo": m.group(2), "dist_m": float(m.group(3)), "na_rede": bool(m.group(4))})
    return out


def basin_anual(d: dict, conv: pd.DataFrame, meta: pd.DataFrame) -> dict:
    w = d["area"] / d["area"].sum()
    co, _ = cl.convencional_ottobacias(d["c"], conv, meta, vl.EPSG)
    b = pd.Series(np.nansum(co.to_numpy() * w[None, :], axis=1), index=co.index)
    b = b[(b.index >= "2016-01-01") & (b.index <= "2025-12-31")]
    return {int(a): round(float(v), 1) for a, v in b.groupby(b.index.year).sum().items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default=str(vl.V2C3))
    args = ap.parse_args()
    vl.configura(Path(args.saida))
    vl.SAIDA.mkdir(parents=True, exist_ok=True)
    vl.inicia_log("w01")
    print("saída:", vl.SAIDA)
    rel = {"inicio": vl.agora_local(), "criterios_sha256": vl.sha_criterios()}
    rel["regra"] = vl.confere_regra()
    if not rel["regra"]["confere"]:
        raise SystemExit("PARADA: o SHA-256 da regra não confere")
    d = vl.dados()
    conv_ana, meta, piv = d["conv_ana"], d["meta"], d["piv"]
    rel["rede_ana_depois_c1"] = list(conv_ana.columns)
    rel["c1_series_retiradas"] = d["teste_c1"][d["teste_c1"].sai].codigo.tolist()
    print("rede da ANA depois da C1:", conv_ana.shape[1], "séries; C1 tirou", rel["c1_series_retiradas"])

    # 1.3 conferência do casamento (itens 3.2 e 3.3 do degrau 1)
    u = pd.read_csv(vl.D1 / "universo_sibh_62776800.csv")
    t = dl.casamento(dl.universo(), dl.inventario_ana(), set(conv_ana.columns))
    a = u[["prefixo", "classe", "coluna"]].fillna("").astype(str).sort_values("prefixo").reset_index(drop=True)
    b = t[["prefixo", "classe", "coluna"]].fillna("").astype(str).sort_values("prefixo").reset_index(drop=True)
    rel["casamento_refeito_igual"] = bool(a.equals(b))
    print("casamento refeito igual ao universo do degrau 1:", rel["casamento_refeito_igual"])
    if not rel["casamento_refeito_igual"]:
        vl.grava_json(vl.SAIDA / "relatorio_w01_rede.json", rel)
        raise SystemExit("PARADA (critério 1.3): o casamento refeito difere do universo do degrau 1")

    # séries do SIBH na janela (1.2)
    s = pd.read_parquet(vl.D1 / "sibh_series_diarias_62776800.parquet")
    s["data"] = pd.to_datetime(s.data)
    s = s[(s.data >= vl.JAN0) & (s.data <= vl.JAN1)]
    ser = {p: g.set_index("data").chuva_mm.sort_index() for p, g in s.groupby("prefixo")}
    rel["sibh_sha256"] = vl.sha256(vl.D1 / "sibh_series_diarias_62776800.parquet")
    print("postos do SIBH com dia na janela:", len(ser))

    # 1.4 cópia de cada coluna da rede da ANA
    up = u.set_index("prefixo")
    copias, nao_usados = {}, []
    for col in conv_ana.columns:
        cand = u[(u.classe == "repete") & (u.coluna == col)]
        if cand.empty:
            continue
        pri = []
        for _, r in cand.iterrows():
            cs = [c for c in casados(r.casados) if c["codigo"] == col]
            pri.append((ORDEM_TIPO[cs[0]["tipo"]], cs[0]["dist_m"], r.prefixo))
        pri.sort()
        copias[col] = pri[0][2]
        for _, _, p in pri[1:]:
            nao_usados.append({"coluna": col, "prefixo": p, "dias_na_janela": int(len(ser.get(p, [])))})
    sem_dado = [c for c, p in copias.items() if p not in ser]
    if sem_dado:
        rel["copias_sem_dado"] = sem_dado
        vl.grava_json(vl.SAIDA / "relatorio_w01_rede.json", rel)
        raise SystemExit(f"PARADA: cópia do SIBH sem dia na janela em {sem_dado}")
    rel["copias"] = copias
    rel["segundo_posto_casado_nao_usado"] = nao_usados
    print("colunas com cópia no SIBH:", len(copias), "| segundo posto não usado:", nao_usados)

    novos = sorted(p for p in u[u.classe == "novo"].prefixo if p in ser)
    fora = sorted(set(ser) - set(copias.values()) - set(novos))
    rel["novos"] = novos
    rel["sibh_com_dado_fora_da_rede"] = [{"prefixo": p, "classe": up.at[p, "classe"]} for p in fora]
    print("novos:", novos, "| com dado e fora:", rel["sibh_com_dado_fora_da_rede"])

    # 1.9 C1 nas séries do SIBH: algum posto do SIBH usado casa com um telemétrico?
    tel = set(piv.columns)
    usados = list(copias.values()) + novos
    c1_sibh = [{"prefixo": p, "telemetricos": [c["codigo"] for c in casados(up.at[p, "casados"]) if c["codigo"] in tel]}
               for p in usados]
    c1_sibh = [x for x in c1_sibh if x["telemetricos"]]
    rel["c1_sibh_casa_com_telemetrico"] = c1_sibh
    print("C1 no SIBH:", c1_sibh if c1_sibh else "nenhum posto do SIBH casa com um telemétrico; a C1 não se aplica")
    if c1_sibh:
        raise SystemExit("PARADA: posto do SIBH casa com telemétrico; rodar a C1 (critério 1.9) antes de seguir")

    # montagem da rede do item 1 (1.5, 1.6, 1.8)
    idx = conv_ana.index
    for p in usados:
        idx = idx.union(ser[p].index)
    rede = conv_ana.reindex(idx)
    for col, p in copias.items():
        rede[col] = ser[p].reindex(idx)
    for p in novos:
        rede[f"SIBH_{p}"] = ser[p].reindex(idx)
    meta_r = meta.copy()
    mt = pd.read_csv(vl.D1 / "acrescimos_meta_62776800.csv")
    for r in mt.itertuples():
        meta_r.loc[r.codigo, ["nome", "Estacao_Nome", "lat", "lon", "dist_km", "dentro", "Operadora_Sigla",
                              "Tipo_Estacao_Pluviometro"]] = [r.nome, r.Estacao_Nome, float(r.lat), float(r.lon),
                                                               float(r.dist_km), bool(r.dentro), r.Operadora_Sigla, 1]
    assert set(f"SIBH_{p}" for p in novos) <= set(mt.codigo), "metadados dos novos ausentes"
    fonte = []
    gx, gy = cl.xy(meta_r, list(rede.columns), vl.EPSG)
    for col in rede.columns:
        if col in copias:
            p = copias[col]
            sx, sy = cl.xy(pd.DataFrame({"lon": [up.at[p, "lon"]], "lat": [up.at[p, "lat"]]}, index=[p]), [p], vl.EPSG)
            fonte.append({"coluna": col, "fonte": "SIBH", "prefixo_sibh": p, "operadora": meta_r.at[col, "Operadora_Sigla"],
                          "nome": meta_r.at[col, "nome"], "dentro": bool(meta_r.at[col, "dentro"]),
                          "dist_coord_ana_sibh_m": round(float(np.hypot(gx[col] - sx.iloc[0], gy[col] - sy.iloc[0])), 0),
                          "coordenadas_usadas": "inventário da ANA"})
        elif col.startswith("SIBH_"):
            fonte.append({"coluna": col, "fonte": "SIBH", "prefixo_sibh": col[5:], "operadora": "SP ÁGUAS (SIBH)",
                          "nome": meta_r.at[col, "nome"], "dentro": bool(meta_r.at[col, "dentro"]),
                          "dist_coord_ana_sibh_m": None, "coordenadas_usadas": "SIBH (posto novo)"})
        else:
            fonte.append({"coluna": col, "fonte": "ANA", "prefixo_sibh": None, "operadora": meta_r.at[col, "Operadora_Sigla"],
                          "nome": meta_r.at[col, "nome"], "dentro": bool(meta_r.at[col, "dentro"]),
                          "dist_coord_ana_sibh_m": None, "coordenadas_usadas": "inventário da ANA"})
    fonte = pd.DataFrame(fonte)
    fonte["grupo"] = fonte.operadora.map(vl.grupo)
    meta_r["fonte_valores"] = fonte.set_index("coluna").fonte.reindex(meta_r.index)
    fonte.to_csv(vl.SAIDA / "fonte_por_coluna_62776800.csv", index=False, encoding="utf-8")
    rede.to_parquet(vl.SAIDA / "rede_item1_62776800.parquet")
    meta_r.reset_index().rename(columns={"index": "codigo"}).to_parquet(vl.SAIDA / "meta_rede_v2c_62776800.parquet", index=False)
    rel["rede_item1"] = {"colunas": list(rede.columns), "n_colunas": int(rede.shape[1]), "dias": int(rede.shape[0]),
                         "por_fonte_e_grupo": fonte.groupby(["fonte", "grupo"]).size().to_dict()}
    rel["rede_item1"]["por_fonte_e_grupo"] = {f"{k[0]}|{k[1]}": int(v) for k, v in rel["rede_item1"]["por_fonte_e_grupo"].items()}
    print("rede do item 1:", rede.shape[1], "colunas,", rede.shape[0], "dias;", rel["rede_item1"]["por_fonte_e_grupo"])
    print(fonte.to_string(index=False))

    # 1.10 rede por ano, por operadora e fonte
    fs = fonte.set_index("coluna")
    lin = []
    for a in range(2016, 2026):
        sel = rede.loc[f"{a}-01-01":f"{a}-12-31"]
        for col in rede.columns:
            n = int(sel[col].notna().sum())
            if n:
                lin.append({"ano": a, "coluna": col, "fonte": fs.at[col, "fonte"], "grupo": fs.at[col, "grupo"],
                            "dentro": bool(fs.at[col, "dentro"]), "dias": n})
    rp = pd.DataFrame(lin)
    rp.to_csv(vl.SAIDA / "rede_por_ano_v2c.csv", index=False, encoding="utf-8")
    tab_ano = rp.groupby(["ano", "grupo", "fonte"]).agg(postos=("coluna", "size"), dias_posto=("dias", "sum")).unstack(
        ["grupo", "fonte"], fill_value=0)
    print("rede por ano (postos e dias-posto por grupo e fonte):\n", tab_ano.to_string())
    rel["rede_por_ano"] = {int(a): {f"{g}|{f}": {"postos": int(x.postos), "dias_posto": int(x.dias_posto)}
                                    for (g, f), x in grp.groupby(["grupo", "fonte"]).agg(postos=("coluna", "size"),
                                                                                         dias_posto=("dias", "sum")).iterrows()}
                           for a, grp in rp.groupby("ano")}
    tot = rp.groupby("ano").agg(postos=("coluna", "size"), dentro=("dentro", "sum"))
    lin3 = []
    for a in range(2016, 2026):
        sel = conv_ana.loc[f"{a}-01-01":f"{a}-12-31"]
        lin3.append({"ano": a, "postos_etapa3": int((sel.notna().sum() > 0).sum())})
    rel["postos_por_ano_total"] = {int(a): {"v2c_item1": int(r.postos), "dentro": int(r.dentro)} for a, r in tot.iterrows()}
    rel["postos_por_ano_etapa3"] = {x["ano"]: x["postos_etapa3"] for x in lin3}

    # 1.10 dias-posto que mudam de fonte nas 22 colunas, e os dias dos novos
    lm = []
    for col in copias:
        aa, ss = conv_ana[col].reindex(idx), rede[col]
        for ano in range(2015, 2027):
            sel = (idx.year == ano)
            a_, s_ = aa[sel], ss[sel]
            both = a_.notna() & s_.notna()
            lm.append({"coluna": col, "prefixo_sibh": copias[col], "ano": ano,
                       "ana_para_sibh": int(both.sum()),
                       "ana_para_sibh_valor_diferente": int((both & ((a_ - s_).abs() > 0.1)).sum()),
                       "so_ana_sai": int((a_.notna() & s_.isna()).sum()),
                       "so_sibh_entra": int((a_.isna() & s_.notna()).sum())})
    for p in novos:
        ss = rede[f"SIBH_{p}"]
        for ano in range(2015, 2027):
            n = int(ss[idx.year == ano].notna().sum())
            lm.append({"coluna": f"SIBH_{p}", "prefixo_sibh": p, "ano": ano, "ana_para_sibh": 0,
                       "ana_para_sibh_valor_diferente": 0, "so_ana_sai": 0, "so_sibh_entra": n})
    mf = pd.DataFrame(lm)
    mf.to_csv(vl.SAIDA / "mudanca_fonte_por_ano.csv", index=False)
    mf["novo"] = mf.coluna.str.startswith("SIBH_")
    g = mf.groupby(["ano", "novo"])[["ana_para_sibh", "ana_para_sibh_valor_diferente", "so_ana_sai", "so_sibh_entra"]].sum()
    print("dias-posto que mudam de fonte, por ano:\n", g.to_string())
    dec = mf[(mf.ano >= 2016) & (mf.ano <= 2023)]
    rel["mudanca_fonte"] = {
        "2016_2023": dec.drop(columns=["coluna", "prefixo_sibh", "ano"]).groupby("novo").sum().to_dict(orient="index"),
        "janela": mf.drop(columns=["coluna", "prefixo_sibh", "ano"]).groupby("novo").sum().to_dict(orient="index"),
        "por_ano": {f"{a}|{'novos' if n else 'copias'}": r.to_dict() for (a, n), r in g.iterrows()}}

    # 1.5 relato: coordenadas do SIBH nas 22 colunas (sem efeito)
    meta_alt = meta_r.copy()
    for col, p in copias.items():
        meta_alt.loc[col, ["lat", "lon"]] = [float(up.at[p, "lat"]), float(up.at[p, "lon"])]
    rel["coordenadas"] = {"dist_ana_sibh_m": fonte.set_index("coluna").dist_coord_ana_sibh_m.dropna().to_dict(),
                          "idw_conv_bacia_anual_coord_ana": basin_anual(d, rede, meta_r),
                          "idw_conv_bacia_anual_coord_sibh": basin_anual(d, rede, meta_alt)}
    print("IDW convencional na bacia, coordenadas da ANA:", rel["coordenadas"]["idw_conv_bacia_anual_coord_ana"])
    print("IDW convencional na bacia, coordenadas do SIBH:", rel["coordenadas"]["idw_conv_bacia_anual_coord_sibh"])
    rel["saidas_sha256"] = {f.name: vl.sha256(f) for f in (vl.SAIDA / "rede_item1_62776800.parquet",
                                                         vl.SAIDA / "meta_rede_v2c_62776800.parquet")}
    rel["fim"] = vl.agora_local()
    vl.grava_json(vl.SAIDA / "relatorio_w01_rede.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
