"""V2c, passo w03: aceitação (item 4 da regra; critérios 5 e 6.2 do `../../chuva/v2c/CRITERIOS_V2C.md`).

A1 a A4 da V2c (e da s2, só informação) pela conta do v06, ao lado da V2 da etapa 3 e da do degrau 1; teste 3.7 na
rede final; teste do dia em três redes (etapa 3, item 1 antes da C2 e final), com contagem e peso por classe; fração do
volume por padrão horário por ano; falhas uma a uma.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w03_aceitacao.py
Saídas em ../../chuva/v2c/: aceitacao_{mensal,anual,jun_set}_v2c_62776800.csv, idem _s2, aceitacao_lado_a_lado.csv,
falhas_v2c.csv, teste_dia_rede_final.csv, teste_dia_por_ano.csv, frac_padrao_por_ano.csv e relatorio_w03_aceitacao.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import v2c_lib as vl  # noqa: E402
from v2c_lib import dp  # noqa: E402

CHUVA, D1, V2C = vl.CHUVA, vl.D1, vl.V2C
H5 = {"V2c": V2C / "chuva_v2c_62776800.h5", "V2 etapa 3": CHUVA / "chuva_v2_62776800.h5",
      "V2 degrau 1": D1 / "chuva_v2_deg1_62776800.h5", "s2": V2C / "chuva_v2c_s2_62776800.h5"}
ANOS = range(2016, 2026)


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


def main() -> None:
    vl.inicia_log("w03")
    rel = {"inicio": vl.agora_local(), "criterios_sha256": vl.sha_criterios()}

    # 5.1 conferência da função de aceitação
    acc = {k: dp.aceitacao(p) for k, p in H5.items()}
    g6 = json.loads((CHUVA / "relatorio_v06_aceitacao.json").read_text(encoding="utf-8"))
    g4 = json.loads((D1 / "relatorio_s04_aceitacao.json").read_text(encoding="utf-8"))
    rel["conferencia"] = {"etapa3_igual_v06": bool(dp.normaliza(acc["V2 etapa 3"]["testes"]) == g6["testes"]),
                          "degrau1_igual_s04": bool(dp.normaliza(acc["V2 degrau 1"]["testes"]) == g4["testes_deg1"])}
    print("conferência da aceitação:", rel["conferencia"])
    if not all(rel["conferencia"].values()):
        vl.grava_json(V2C / "relatorio_w03_aceitacao.json", rel)
        raise SystemExit("PARADA (critério 5.1): a função de aceitação não reproduz a etapa 3 ou o degrau 1")
    for k, nome in (("V2c", "v2c"), ("s2", "s2")):
        acc[k]["mens"].to_csv(V2C / f"aceitacao_mensal_{nome}_62776800.csv", float_format="%.2f")
        acc[k]["anual"].to_csv(V2C / f"aceitacao_anual_{nome}_62776800.csv", float_format="%.1f")
        acc[k]["js_tab"].to_csv(V2C / f"aceitacao_jun_set_{nome}_62776800.csv", float_format="%.1f")
    rel["testes"] = {k: dp.normaliza(v["testes"]) for k, v in acc.items()}
    rel["veredito_decisivo"] = {k: v["veredito_decisivo"] for k, v in acc.items()}
    rel["q_sobre_p"] = {k: qp(v) for k, v in acc.items()}
    print("veredito (2016 a 2023):", rel["veredito_decisivo"])

    lado = pd.concat([tabela_ano(acc[k], k) for k in ("V2c", "V2 etapa 3", "V2 degrau 1", "s2")], ignore_index=True)
    lado.to_csv(V2C / "aceitacao_lado_a_lado.csv", index=False, encoding="utf-8")
    print(lado.to_string(index=False))

    # 5.2 teste 3.7 na rede final (e na do item 1, de dentro do QC; e na rede de volume da s2, só relato)
    d = vl.dados()
    rede1, meta_r = vl.le_rede(V2C / "rede_item1_62776800.parquet", V2C / "meta_rede_v2c_62776800.parquet")
    redef, _ = vl.le_rede(V2C / "rede_final_v2c_62776800.parquet", V2C / "meta_rede_v2c_62776800.parquet")
    w2 = json.loads((V2C / "relatorio_w02_construcao.json").read_text(encoding="utf-8"))
    rel["teste_3_7"] = {"rede_final": vl.casa_convencao_rede(d, redef, meta_r),
                        "rede_item1_dentro_do_qc": w2["qc_v2c"]["convencao_data"],
                        "rede_volume_s2": vl.casa_convencao_rede(d, redef.drop(columns=vl.SUL), meta_r)}
    print("teste 3.7:", {k: {kk: vv for kk, vv in v.items() if kk != "pares"} for k, v in rel["teste_3_7"].items()})

    # 5.3 teste do dia na rede final e resumo nas três redes
    import h5py
    with h5py.File(H5["V2c"], "r") as f:
        v1 = f["precipitation_v1"][:]
    t_v1, t_im, _ = vl.testes_dia(d, redef, meta_r, vl.grade_df(v1, d))
    mf = vl.junta_testes(t_v1, t_im)
    fonte = pd.read_csv(V2C / "fonte_por_coluna_62776800.csv").set_index("coluna")
    mf["nome"] = [str(meta_r.at[c, "nome"]) for c in mf.codigo]
    mf["operadora"] = [str(meta_r.at[c, "Operadora_Sigla"]) for c in mf.codigo]
    mf["fonte"] = [fonte.at[c, "fonte"] for c in mf.codigo]
    mf.to_csv(V2C / "teste_dia_rede_final.csv", index=False, float_format="%.4f")
    m1 = pd.read_csv(V2C / "c2_testes_rede_item1.csv", dtype={"codigo": str})
    me = pd.read_csv(V2C / "teste_dia_rede_etapa3.csv", dtype={"codigo": str})
    conv_e3 = d["conv_ana"]
    td = pd.concat([resumo_dia(d, conv_e3, d["meta"], me, "rede da etapa 3 (V1 da etapa 3)"),
                    resumo_dia(d, rede1, meta_r, m1, "rede do item 1, antes da C2"),
                    resumo_dia(d, redef, meta_r, mf, "rede final, depois da C2")], ignore_index=True)
    td.to_csv(V2C / "teste_dia_por_ano.csv", index=False, float_format="%.4f")
    print(td[["estado", "teste", "ano", "n_alinhado", "n_deslocado", "n_indefinido", "n_sem teste", "peso_alinhado",
              "peso_deslocado", "peso_indefinido"]].to_string(index=False))
    rel["teste_dia_por_ano"] = td.to_dict(orient="records")
    cols = ["codigo", "nome", "operadora", "fonte", "ano", "dias_conv", "n_k+0_v1", "r_k-1_v1", "r_k+0_v1", "r_k+1_v1",
            "classe_v1", "k_melhor_v1", "n_k+0_im", "r_k-1_im", "r_k+0_im", "r_k+1_im", "classe_im", "k_melhor_im"]
    fd = mf[(mf.classe_v1 == "deslocado") | (mf.classe_im == "deslocado")][cols].copy()
    for t in ("v1", "im"):
        fd[f"margem_{t}"] = (fd[[f"r_k-1_{t}", f"r_k+1_{t}"]].max(axis=1) - fd[f"r_k+0_{t}"]).round(4)
    rel["teste_dia_falhas_rede_final"] = fd.round(4).to_dict(orient="records")
    ind = mf[((mf.classe_v1 == "indefinido") | (mf.classe_im == "indefinido")) & mf.ano.between(2016, 2025)]
    rel["teste_dia_indefinidos_rede_final"] = {"n_posto_anos": int(len(ind)),
                                               "lista": ind[["codigo", "ano", "classe_v1", "classe_im"]].to_dict(orient="records")}
    print("teste do dia, falhas na rede final (deslocado em algum dos dois testes):")
    print(fd.round(3).to_string(index=False))
    print("indefinidos na rede final:", len(ind))

    # 5.4 fração do volume por padrão horário por ano
    w4 = json.loads((CHUVA / "relatorio_v04_v1_v2.json").read_text(encoding="utf-8"))["v2"]["frac_volume"]
    w3d = json.loads((D1 / "relatorio_s03_v2_deg1.json").read_text(encoding="utf-8"))["v2_deg1"]["frac_volume"]
    ref_fv = {"V2c": w2["v2c"]["frac_volume"], "V2 etapa 3": w4, "V2 degrau 1": w3d, "s2": w2["s2"]["frac_volume"]}
    fr, conf_fr = [], {}
    for k, p in H5.items():
        t, conf = vl.frac_padrao_ano(p, d["area"], ANOS)
        t.insert(0, "forcante", k)
        fr.append(t)
        conf_fr[k] = {"calculado": conf, "construcao": {kk: ref_fv[k][kk] for kk in conf},
                      "igual": bool(all(abs(conf[kk] - ref_fv[k][kk]) < 1e-6 for kk in conf))}
    fr = pd.concat(fr, ignore_index=True)
    fr.to_csv(V2C / "frac_padrao_por_ano.csv", index=False, float_format="%.4f")
    rel["frac_padrao_por_ano"] = fr.round(4).to_dict(orient="records")
    rel["frac_padrao_conferencia"] = conf_fr
    print("conferência das frações:", {k: v["igual"] for k, v in conf_fr.items()})
    print(fr.round(3).to_string(index=False))

    # 5.6 falhas, uma a uma
    fl = falhas(acc["V2c"], "V2c")
    t37 = rel["teste_3_7"]["rede_final"]
    if not t37["passa"]:
        fl.append({"forcante": "V2c", "teste": "3.7", "quando": "rede final", "valor": t37["desloc_dias"],
                   "limite": "0", "margem": None})
    for r in rel["teste_dia_falhas_rede_final"]:
        fl.append({"forcante": "V2c", "teste": "teste do dia", "quando": f"{r['codigo']} {r['ano']}",
                   "valor": f"V1: {r['classe_v1']} (r-1 {r['r_k-1_v1']}, r0 {r['r_k+0_v1']}, r+1 {r['r_k+1_v1']}); "
                            f"IMERG: {r['classe_im']} (r-1 {r['r_k-1_im']}, r0 {r['r_k+0_im']}, r+1 {r['r_k+1_im']})",
                   "limite": "deslocado: lado menos 0 >= 0,10 e melhor >= 0,30",
                   "margem": f"V1 {r['margem_v1']}; IMERG {r['margem_im']}"})
    pd.DataFrame(fl).to_csv(V2C / "falhas_v2c.csv", index=False, encoding="utf-8")
    rel["falhas_v2c"] = fl
    rel["falhas_s2_so_informacao"] = falhas(acc["s2"], "s2")
    print("FALHAS DA V2c:")
    print(pd.DataFrame(fl).to_string(index=False))
    print("falhas da s2 (só informação):", rel["falhas_s2_so_informacao"])
    rel["fim"] = vl.agora_local()
    vl.grava_json(V2C / "relatorio_w03_aceitacao.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
