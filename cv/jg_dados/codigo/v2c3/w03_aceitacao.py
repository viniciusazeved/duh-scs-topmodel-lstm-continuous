"""V2c, passo w03: aceitação (item 4 da regra; critérios 5 e 6.2 do `../../chuva/v2c/CRITERIOS_V2C.md`).

A1 a A4 da V2c (e da s2, só informação) pela conta do v06, ao lado da V2 da etapa 3 e da do degrau 1; teste 3.7 na
rede final; teste do dia em três redes (etapa 3, item 1 antes da C2 e final), com contagem e peso por classe; fração do
volume por padrão horário por ano; falhas uma a uma.

Cópia para a V2c3 (item 5 do ../../chuva/v2c3/CRITERIOS_V2C3.md). As funções de conta são as da V2c, sem mudança
(tabela_ano, falhas, qp, resumo_dia, e as de v2c_lib e deg1_pipeline). Mudam os alvos e as saídas: a V2c3 e a s2 da
V2c3 ao lado da V2c e da s2 da V2c (lidas de ../../chuva/v2c/); a conferência da função de aceitação também contra o
relatorio_w03 da V2c; teste do dia na rede final da V2c e na da V2c3 (depois da C3), com a conferência contra o
teste_dia_rede_final.csv da V2c; e três relatos novos: o critério de sustentação da emenda das 03:28 por ano, a maior
hora por ano e as horas acima de 100 mm/h, com a origem.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w03_aceitacao.py
Saídas em ../../chuva/v2c3/: aceitacao_{mensal,anual,jun_set}_v2c3_62776800.csv, idem _s2c3, aceitacao_lado_a_lado.csv,
falhas_v2c3.csv, teste_dia_rede_final.csv, teste_dia_por_ano.csv, sustentacao_por_ano.csv, frac_padrao_por_ano.csv,
maior_hora_por_ano.csv, horas_acima_100.csv e relatorio_w03_aceitacao.json.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import v2c_lib as vl  # noqa: E402
from v2c_lib import cl, dd, dp  # noqa: E402

CHUVA, D1, V2C = vl.CHUVA, vl.D1, vl.V2C
SAIDA = vl.V2C3
H5 = {"V2c3": SAIDA / "chuva_v2c3_62776800.h5", "V2c": V2C / "chuva_v2c_62776800.h5",
      "V2 etapa 3": CHUVA / "chuva_v2_62776800.h5", "V2 degrau 1": D1 / "chuva_v2_deg1_62776800.h5",
      "s2c3": SAIDA / "chuva_v2c3_s2_62776800.h5", "s2": V2C / "chuva_v2c_s2_62776800.h5"}
ANOS = range(2016, 2026)
LIMITE_SUSTENTACAO = 0.102                             # emenda das 03:28, item 2


def tabela_ano(acc: dict, rotulo: str) -> pd.DataFrame:
    t = acc["testes"]["V2"]
    lin = []
    for a in ANOS:
        bloco = t["decisivo"] if a <= 2023 else t["2024_2025"]
        a1 = {k: v for k, v in bloco["A1_fora"].items() if k.startswith(str(a))}
        a2 = bloco["A2_razao_anual"].get(a, bloco["A2_razao_anual"].get(str(a)))
        a3 = bloco["A3"].get(a, bloco["A3"].get(str(a)))
        a4 = bloco["A4"].get(a, bloco["A4"].get(str(a))) if bloco["A4"] else None
        lin.append({"ano": a, "forcante": rotulo, "periodo": "decisivo" if a <= 2023 else "so relato",
                    "A1_meses_fora": "; ".join(f"{k} ({v})" for k, v in a1.items()) or "nenhum",
                    "A2_razao": a2, "A2_passa": None if a2 is None else bool(0.8 <= a2 <= 1.2),
                    "A3_total_mm": a3["total"], "A3_limite_mm": a3["limite"], "A3_passa": a3["passa"],
                    "A4_P_menos_Q_mm": None if a4 is None else a4["P_menos_Q"],
                    "A4_cobertura_q": None if a4 is None else a4["cobertura_q"],
                    "A4_passa": None if a4 is None else a4["passa"],
                    "P_ano_mm": round(float(acc["anual"].loc[a, "V2"]), 1),
                    "mediana_grades_mm": round(float(acc["anual"].loc[a, "mediana_grades"]), 1)})
    return pd.DataFrame(lin)


def falhas(acc: dict, rotulo: str) -> list[dict]:
    b = acc["testes"]["V2"]["decisivo"]
    out = []
    for k, v in b["A1_fora"].items():
        out.append({"forcante": rotulo, "teste": "A1", "quando": k, "valor": v,
                    "limite": "2,0" if v is not None and v > 2 else "0,5",
                    "margem": None if v is None else round(v - 2.0 if v > 2 else 0.5 - v, 3)})
    for k, v in b["A2_fora"].items():
        out.append({"forcante": rotulo, "teste": "A2", "quando": str(k), "valor": v,
                    "limite": "1,2" if v is not None and v > 1.2 else "0,8",
                    "margem": None if v is None else round(v - 1.2 if v > 1.2 else 0.8 - v, 3)})
    for k, v in b["A3"].items():
        if not v["passa"]:
            out.append({"forcante": rotulo, "teste": "A3", "quando": str(k), "valor": v["total"],
                        "limite": v["limite"], "margem": round(v["total"] - v["limite"], 1)})
    for k, v in b["A4"].items():
        if v["passa"] is False:
            pmq = v["P_menos_Q"]
            out.append({"forcante": rotulo, "teste": "A4", "quando": str(k), "valor": pmq,
                        "limite": "1.165" if pmq > 1165 else "672",
                        "margem": round(pmq - 1165 if pmq > 1165 else 672 - pmq, 1)})
    return out


def qp(acc: dict) -> dict:
    anos = list(range(2017, 2024))
    qa, an = acc["qa_tab"], acc["anual"]
    out = {int(a): round(float(qa.loc[a, "q_mm"] / an.loc[a, "V2"]), 4) for a in anos}
    v = np.array(list(out.values()))
    return {"por_ano": out, "cv": round(float(v.std(ddof=1) / v.mean()), 4)}


def resumo_dia(d: dict, conv: pd.DataFrame, meta: pd.DataFrame, m: pd.DataFrame, estado: str) -> pd.DataFrame:
    lin = []
    for teste in ("v1", "im"):
        t = m.rename(columns={f"classe_{teste}": "classe"})[["codigo", "ano", "classe"]]
        cont = vl.contagem_classes(t, ANOS)
        pc = vl.peso_classes(d, conv, meta, t, ANOS).set_index("ano")
        for a in ANOS:
            r = {"estado": estado, "teste": "V1" if teste == "v1" else "IMERG", "ano": a}
            for k in ("alinhado", "deslocado", "indefinido", "sem teste"):
                r[f"n_{k}"] = int(cont.loc[a, k]) if a in cont.index else 0
                r[f"peso_{k}"] = pc.at[a, f"peso_{k}"]
            lin.append(r)
    return pd.DataFrame(lin)


# ------------------------------------------------------------------ V2c3: relatos novos (item 5 do CRITERIOS_V2C3.md)

def nao_alinhado(d: dict, conv: pd.DataFrame, meta: pd.DataFrame, m: pd.DataFrame, teste: str, anos) -> dict:
    """Critério de sustentação (emenda das 03:28): peso dos posto-anos não alinhados (deslocado, indefinido ou sem
    teste) no volume diário da bacia, por ano, sem arredondar; é a conta do dd01.peso_por_classe."""
    w, _ = dd.pesos(conv, meta, d["c"], d["area"], vl.EPSG)
    cls = m.set_index(["codigo", "ano"])[f"classe_{teste}"]
    out = {}
    for a in anos:
        wa = w.loc[f"{a}-01-01":f"{a}-12-31"].dropna(how="all")
        tot = float(np.nansum(wa.to_numpy()))
        cols = [p for p in wa.columns if cls.get((p, a), "sem teste") != "alinhado"]
        out[int(a)] = float(np.nansum(wa[cols].to_numpy())) / tot
    return out


def le_h5(h5: Path) -> dict:
    with h5py.File(h5, "r") as f:
        return {"v2": f["precipitation"][:], "v1": f["precipitation_v1"][:], "padrao": f["padrao_v2"][:],
                "conv_o": f["convencional_ottobacia_mm_dia"][:],
                "dias": pd.to_datetime(f["dias_convencionais"][:].astype("int64"), unit="s"),
                "grade": pd.to_datetime(f["timestamps"][:].astype("int64"), unit="s", utc=True),
                "cob": [x.decode() for x in f["cobacia"][:]]}


def horas(h5: Path, rede: pd.DataFrame, meta: pd.DataFrame, d: dict, rotulo: str) -> tuple[list[dict], list[dict]]:
    """Maior hora-ottobacia por ano local (UTC - 3) e todas as horas-ottobacia acima de 100 mm/h, com a origem (padrão
    do dia, volume convencional, V1 do dia, fator f e os 3 postos que mais pesam na IDW do dia), como o x04 da V2c."""
    x = le_h5(h5)
    loc = x["grade"].tz_convert(None) - vl.TZ
    dia = cl.dia_convencional(loc, 0)
    v2 = x["v2"]
    v2z = np.nan_to_num(v2, nan=-1.0)
    cx, cy = cl.xy(meta, list(rede.columns), vl.EPSG)

    def origem(i: int, j: int) -> dict:
        D = dia[i]
        k = x["dias"].get_loc(D)
        sel = dia == D
        v1d = float(np.nansum(x["v1"][sel, j]))
        cv = float(x["conv_o"][k, j])
        w = 1.0 / np.maximum(np.hypot(d["c"][j, 0] - cx.to_numpy(), d["c"][j, 1] - cy.to_numpy()), 50.0) ** 2
        val = rede.reindex([D]).to_numpy(np.float64)[0]
        pres = ~np.isnan(val)
        contrib = w[pres] * val[pres] / w[pres].sum() if pres.any() else np.array([])
        cods = np.array(rede.columns)[pres]
        top = np.argsort(contrib)[::-1][:3]
        return {"forcante": rotulo, "hora_utc": str(x["grade"][i]), "hora_local": str(loc[i]), "dia_conv": str(D.date()),
                "ottobacia": x["cob"][j], "mm_h": round(float(v2[i, j]), 2), "padrao": int(x["padrao"][k, j]),
                "conv_dia_mm": round(cv, 1), "v1_dia_mm": round(v1d, 2), "f": round(cv / v1d, 3) if v1d > 0 else None,
                "postos": "; ".join(f"{cods[t]}={val[pres][t]:.1f} mm ({contrib[t] / contrib.sum():.2f})" for t in top)
                if len(top) else ""}

    por_ano = []
    for a in ANOS:
        sel = np.nonzero(loc.year == a)[0]
        bloco = v2z[sel]
        i, j = np.unravel_index(int(np.argmax(bloco)), bloco.shape)
        por_ano.append({"ano": int(a), **origem(int(sel[i]), int(j))})
    ii, jj = np.nonzero(v2z > 100.0)
    acima = [origem(int(i), int(j)) for i, j in zip(ii, jj)]
    return por_ano, acima


def main() -> None:
    vl.inicia_log("w03")
    rel = {"inicio": vl.agora_local(), "criterios_sha256": vl.sha_criterios(),
           "criterios_v2c3_sha256": (SAIDA / "CRITERIOS_V2C3.sha256").read_text(encoding="utf-8").split()[0]}

    # 5.1 conferência da função de aceitação (etapa 3, degrau 1 e, na V2c3, a V2c e a s2 gravadas)
    acc = {k: dp.aceitacao(p) for k, p in H5.items()}
    g6 = json.loads((CHUVA / "relatorio_v06_aceitacao.json").read_text(encoding="utf-8"))
    g4 = json.loads((D1 / "relatorio_s04_aceitacao.json").read_text(encoding="utf-8"))
    g3c = json.loads((V2C / "relatorio_w03_aceitacao.json").read_text(encoding="utf-8"))
    rel["conferencia"] = {"etapa3_igual_v06": bool(dp.normaliza(acc["V2 etapa 3"]["testes"]) == g6["testes"]),
                          "degrau1_igual_s04": bool(dp.normaliza(acc["V2 degrau 1"]["testes"]) == g4["testes_deg1"]),
                          "v2c_igual_w03_da_v2c": bool(dp.normaliza(acc["V2c"]["testes"]) == g3c["testes"]["V2c"]),
                          "s2_igual_w03_da_v2c": bool(dp.normaliza(acc["s2"]["testes"]) == g3c["testes"]["s2"])}
    print("conferência da aceitação:", rel["conferencia"])
    if not all(rel["conferencia"].values()):
        vl.grava_json(SAIDA / "relatorio_w03_aceitacao.json", rel)
        raise SystemExit("PARADA (critério 5.1): a função de aceitação não reproduz a etapa 3, o degrau 1 ou a V2c")
    for k, nome in (("V2c3", "v2c3"), ("s2c3", "s2c3")):
        acc[k]["mens"].to_csv(SAIDA / f"aceitacao_mensal_{nome}_62776800.csv", float_format="%.2f")
        acc[k]["anual"].to_csv(SAIDA / f"aceitacao_anual_{nome}_62776800.csv", float_format="%.1f")
        acc[k]["js_tab"].to_csv(SAIDA / f"aceitacao_jun_set_{nome}_62776800.csv", float_format="%.1f")
    rel["testes"] = {k: dp.normaliza(v["testes"]) for k, v in acc.items()}
    rel["veredito_decisivo"] = {k: v["veredito_decisivo"] for k, v in acc.items()}
    rel["q_sobre_p"] = {k: qp(v) for k, v in acc.items()}
    print("veredito (2016 a 2023):", rel["veredito_decisivo"])

    lado = pd.concat([tabela_ano(acc[k], k) for k in ("V2c3", "V2c", "V2 etapa 3", "V2 degrau 1", "s2c3", "s2")],
                     ignore_index=True)
    lado.to_csv(SAIDA / "aceitacao_lado_a_lado.csv", index=False, encoding="utf-8")
    print(lado[lado.forcante.isin(["V2c3", "V2c"])].to_string(index=False))

    # 5.2 teste 3.7 na rede final depois da C3 (e na rede de volume da s2 da V2c3, só relato)
    d = vl.dados()
    rede1, meta_r = vl.le_rede(SAIDA / "rede_item1_62776800.parquet", SAIDA / "meta_rede_v2c_62776800.parquet")
    redef, _ = vl.le_rede(SAIDA / "rede_final_v2c_62776800.parquet", SAIDA / "meta_rede_v2c_62776800.parquet")
    redef3, _ = vl.le_rede(SAIDA / "rede_final_v2c3_62776800.parquet", SAIDA / "meta_rede_v2c_62776800.parquet")
    w2 = json.loads((SAIDA / "relatorio_w02_construcao.json").read_text(encoding="utf-8"))
    w2c = json.loads((V2C / "relatorio_w02_construcao.json").read_text(encoding="utf-8"))
    rel["teste_3_7"] = {"rede_final_v2c3": vl.casa_convencao_rede(d, redef3, meta_r),
                        "rede_final_v2c (relatorio_w03 da V2c)": g3c["teste_3_7"]["rede_final"],
                        "rede_item1_dentro_do_qc": w2["qc_v2c"]["convencao_data"],
                        "rede_volume_s2c3": vl.casa_convencao_rede(d, redef3.drop(columns=vl.SUL), meta_r)}
    print("teste 3.7:", {k: {kk: vv for kk, vv in v.items() if kk != "pares"} for k, v in rel["teste_3_7"].items()})

    # 5.3 teste do dia na rede final da V2c3 (depois da C3) e na da V2c (conferida contra o CSV da V2c)
    with h5py.File(H5["V2c3"], "r") as f:
        v1 = f["precipitation_v1"][:]
    with h5py.File(H5["V2c"], "r") as f:
        v1_c = f["precipitation_v1"][:]
    rel["v1_v2c3_igual_v1_v2c_bit_a_bit"] = bool(v1.dtype == v1_c.dtype and v1.tobytes() == v1_c.tobytes())
    fonte = pd.read_csv(SAIDA / "fonte_por_coluna_62776800.csv").set_index("coluna")
    tabs = {}
    for rot, rede in (("v2c", redef), ("v2c3", redef3)):
        t_v1, t_im, _ = vl.testes_dia(d, rede, meta_r, vl.grade_df(v1, d))
        mf = vl.junta_testes(t_v1, t_im)
        mf["nome"] = [str(meta_r.at[c, "nome"]) for c in mf.codigo]
        mf["operadora"] = [str(meta_r.at[c, "Operadora_Sigla"]) for c in mf.codigo]
        mf["fonte"] = [fonte.at[c, "fonte"] for c in mf.codigo]
        tabs[rot] = mf
    mf = tabs["v2c3"]
    mf.to_csv(SAIDA / "teste_dia_rede_final.csv", index=False, float_format="%.4f")
    ref_c = pd.read_csv(V2C / "teste_dia_rede_final.csv", dtype={"codigo": str})
    mine = pd.read_csv(io.StringIO(tabs["v2c"].to_csv(index=False, float_format="%.4f")), dtype={"codigo": str})
    rel["teste_dia_v2c_reproduz_csv_da_v2c"] = bool(ref_c.equals(mine))
    print("teste do dia na rede final da V2c reproduz o CSV da V2c:", rel["teste_dia_v2c_reproduz_csv_da_v2c"])
    td = pd.concat([resumo_dia(d, redef, meta_r, tabs["v2c"], "rede final da V2c (depois da C2)"),
                    resumo_dia(d, redef3, meta_r, mf, "rede final da V2c3 (depois da C3)")], ignore_index=True)
    td.to_csv(SAIDA / "teste_dia_por_ano.csv", index=False, float_format="%.4f")
    print(td[["estado", "teste", "ano", "n_alinhado", "n_deslocado", "n_indefinido", "n_sem teste", "peso_alinhado",
              "peso_deslocado", "peso_indefinido", "peso_sem teste"]].to_string(index=False))
    rel["teste_dia_por_ano"] = td.to_dict(orient="records")
    mudou = tabs["v2c"].merge(mf, on=["codigo", "ano"], suffixes=("_v2c", "_v2c3"))
    mudou = mudou[(mudou.classe_v1_v2c != mudou.classe_v1_v2c3) | (mudou.classe_im_v2c != mudou.classe_im_v2c3)]
    rel["teste_dia_classes_que_mudaram_com_a_c3"] = mudou[["codigo", "ano", "classe_v1_v2c", "classe_v1_v2c3",
                                                           "classe_im_v2c", "classe_im_v2c3"]].to_dict(orient="records")
    print("classes que mudaram com a C3:", rel["teste_dia_classes_que_mudaram_com_a_c3"])
    cols = ["codigo", "nome", "operadora", "fonte", "ano", "dias_conv", "n_k+0_v1", "r_k-1_v1", "r_k+0_v1", "r_k+1_v1",
            "classe_v1", "k_melhor_v1", "n_k+0_im", "r_k-1_im", "r_k+0_im", "r_k+1_im", "classe_im", "k_melhor_im"]
    fd = mf[(mf.classe_v1 == "deslocado") | (mf.classe_im == "deslocado")][cols].copy()
    for t in ("v1", "im"):
        fd[f"margem_{t}"] = (fd[[f"r_k-1_{t}", f"r_k+1_{t}"]].max(axis=1) - fd[f"r_k+0_{t}"]).round(4)
    rel["teste_dia_falhas_rede_final"] = fd.round(4).to_dict(orient="records")
    ind = mf[((mf.classe_v1 == "indefinido") | (mf.classe_im == "indefinido")) & mf.ano.between(2016, 2025)]
    rel["teste_dia_indefinidos_rede_final"] = {"n_posto_anos": int(len(ind)),
                                               "lista": ind[["codigo", "ano", "classe_v1", "classe_im"]].to_dict(orient="records")}
    print("teste do dia, falhas na rede final da V2c3 (deslocado em algum dos dois testes):")
    print(fd.round(3).to_string(index=False))
    print("indefinidos na rede final da V2c3:", len(ind))

    # critério de sustentação da emenda das 03:28, por ano (V1; IMERG só relato)
    sus = []
    for rot, rede, m in (("V2c", redef, tabs["v2c"]), ("V2c3", redef3, mf)):
        na_v1 = nao_alinhado(d, rede, meta_r, m, "v1", range(2016, 2024))
        na_im = nao_alinhado(d, rede, meta_r, m, "im", range(2016, 2024))
        for a in range(2016, 2024):
            sus.append({"forcante": rot, "ano": a, "nao_alinhado_v1": round(na_v1[a], 4),
                        "nao_alinhado_imerg_so_relato": round(na_im[a], 4), "limite": LIMITE_SUSTENTACAO,
                        "passa_do_limite": bool(na_v1[a] > LIMITE_SUSTENTACAO)})
    sus = pd.DataFrame(sus)
    sus.to_csv(SAIDA / "sustentacao_por_ano.csv", index=False, encoding="utf-8")
    pa = td[(td.estado.str.startswith("rede final da V2c3")) & (td.teste == "V1") & td.ano.between(2016, 2023)]
    rel["sustentacao_confere_com_peso_alinhado"] = bool(
        np.allclose(1 - pa.peso_alinhado.to_numpy(), sus[sus.forcante == "V2c3"].nao_alinhado_v1.to_numpy(), atol=2e-4))
    rel["sustentacao"] = sus.to_dict(orient="records")
    rel["sustentacao_anos_acima_do_limite_v2c3"] = sus[(sus.forcante == "V2c3") & sus.passa_do_limite].ano.tolist()
    print("sustentação (não alinhado, V1):\n", sus.to_string(index=False))

    # 5.4 fração do volume por padrão horário por ano
    w4 = json.loads((CHUVA / "relatorio_v04_v1_v2.json").read_text(encoding="utf-8"))["v2"]["frac_volume"]
    w3d = json.loads((D1 / "relatorio_s03_v2_deg1.json").read_text(encoding="utf-8"))["v2_deg1"]["frac_volume"]
    ref_fv = {"V2c3": w2["v2c3"]["frac_volume"], "V2c": w2c["v2c"]["frac_volume"], "V2 etapa 3": w4,
              "V2 degrau 1": w3d, "s2c3": w2["s2c3"]["frac_volume"], "s2": w2c["s2"]["frac_volume"]}
    fr, conf_fr = [], {}
    for k, p in H5.items():
        t, conf = vl.frac_padrao_ano(p, d["area"], ANOS)
        t.insert(0, "forcante", k)
        fr.append(t)
        conf_fr[k] = {"calculado": conf, "construcao": {kk: ref_fv[k][kk] for kk in conf},
                      "igual": bool(all(abs(conf[kk] - ref_fv[k][kk]) < 1e-6 for kk in conf))}
    fr = pd.concat(fr, ignore_index=True)
    fr.to_csv(SAIDA / "frac_padrao_por_ano.csv", index=False, float_format="%.4f")
    rel["frac_padrao_por_ano"] = fr.round(4).to_dict(orient="records")
    rel["frac_padrao_conferencia"] = conf_fr
    print("conferência das frações:", {k: v["igual"] for k, v in conf_fr.items()})
    print(fr[fr.forcante.isin(["V2c3", "V2c"])].round(3).to_string(index=False))

    # maior hora por ano e horas acima de 100 mm/h, com a origem
    mh, ac = [], []
    for rot, rede in (("V2c3", redef3), ("V2c", redef), ("s2c3", redef3.drop(columns=vl.SUL)),
                      ("s2", redef.drop(columns=vl.SUL))):
        a, b = horas(H5[rot], rede, meta_r, d, rot)
        mh += a
        ac += b
    mh, ac = pd.DataFrame(mh), pd.DataFrame(ac)
    mh.to_csv(SAIDA / "maior_hora_por_ano.csv", index=False, encoding="utf-8")
    ac.to_csv(SAIDA / "horas_acima_100.csv", index=False, encoding="utf-8")
    rel["maior_hora_por_ano"] = mh.to_dict(orient="records")
    rel["horas_acima_100"] = ac.to_dict(orient="records")
    print("maior hora por ano:\n", mh[["forcante", "ano", "mm_h", "hora_utc", "dia_conv", "ottobacia", "padrao",
                                       "postos"]].to_string(index=False))
    print("horas acima de 100 mm/h:\n", ac.to_string(index=False) if len(ac) else "nenhuma")

    # 5.6 falhas, uma a uma
    fl = falhas(acc["V2c3"], "V2c3")
    t37 = rel["teste_3_7"]["rede_final_v2c3"]
    if not t37["passa"]:
        fl.append({"forcante": "V2c3", "teste": "3.7", "quando": "rede final", "valor": t37["desloc_dias"],
                   "limite": "0", "margem": None})
    for r in rel["teste_dia_falhas_rede_final"]:
        fl.append({"forcante": "V2c3", "teste": "teste do dia", "quando": f"{r['codigo']} {r['ano']}",
                   "valor": f"V1: {r['classe_v1']} (r-1 {r['r_k-1_v1']}, r0 {r['r_k+0_v1']}, r+1 {r['r_k+1_v1']}); "
                            f"IMERG: {r['classe_im']} (r-1 {r['r_k-1_im']}, r0 {r['r_k+0_im']}, r+1 {r['r_k+1_im']})",
                   "limite": "deslocado: lado menos 0 >= 0,10 e melhor >= 0,30",
                   "margem": f"V1 {r['margem_v1']}; IMERG {r['margem_im']}"})
    pd.DataFrame(fl).to_csv(SAIDA / "falhas_v2c3.csv", index=False, encoding="utf-8")
    rel["falhas_v2c3"] = fl
    rel["falhas_s2c3_so_informacao"] = falhas(acc["s2c3"], "s2c3")
    print("FALHAS DA V2c3:")
    print(pd.DataFrame(fl).to_string(index=False))
    print("falhas da s2c3 (só informação):", rel["falhas_s2c3_so_informacao"])
    rel["fim"] = vl.agora_local()
    vl.grava_json(SAIDA / "relatorio_w03_aceitacao.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
