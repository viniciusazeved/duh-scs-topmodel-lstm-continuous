"""V2c, passo w02: conferências de identidade, QC e V1 na rede do item 1, C2 (os dois testes, a decisão e a borda do
ano), V2c e s2. Critérios 2, 3, 4 e 6 do `../../chuva/v2c/CRITERIOS_V2C.md`.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w02_construcao.py
Saídas em ../../chuva/v2c/: chuva_v2c_62776800.h5, chuva_v2c_s2_62776800.h5, rede_final_v2c_62776800.parquet,
marcacoes_qc_v2c_62776800.csv, c2_testes_rede_item1.csv, c2_corrigidos.csv, c2_borda.csv, teste_dia_rede_etapa3.csv e
relatorio_w02_construcao.json.

Cópia para a V2c3 (itens 1 a 4 do ../../chuva/v2c3/CRITERIOS_V2C3.md). Saídas em --saida (padrão ../../chuva/v2c3/);
a rede do item 1 é lida de --rede (padrão: a saída do w01, em --saida). Com --sem-c3, faz exatamente a conta da V2c,
com os nomes e atributos da V2c (portão de reprodução). Sem a opção, aplica a C3 (c3_lib.aplica_c3) na rede final,
depois da C2, e monta a V2c3 e a s2 da V2c3 com a rede depois da C3; QC, V1 e decisões da C2 ficam os da V2c.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import v2c_lib as vl  # noqa: E402

CHUVA, D1, DIAG, V2C = vl.CHUVA, vl.D1, vl.DIAG, vl.V2C
CRIT3 = vl.V2C3 / "CRITERIOS_V2C3.md"                  # V2c3


def resumo_qc(q: dict) -> dict:
    r = q["res"]
    return {"convencao_data": r["convencao_data"], "pares_convencao": r["pares_convencao"],
            "marcacoes": r["marcacoes"], "postos_fora_r4": r["postos_fora_r4"], "r4_detalhe": r["r4_detalhe"]}


def confere_diag(t: pd.DataFrame) -> dict:
    """Critério 3.7: o teste contra a V1 da etapa 3 reproduz o teste_posto_ano_jg.csv do diagnóstico."""
    ref = pd.read_csv(DIAG / "teste_posto_ano_jg.csv", dtype={"codigo": str})
    ref["codigo"] = ref.codigo.str.zfill(8)
    mine = t[t.ano.between(2016, 2023)].copy()
    m = ref.merge(mine, on=["codigo", "ano"], how="outer", suffixes=("_ref", "_nova"), indicator=True)
    out = {"linhas_ref": int(len(ref)), "linhas_nova": int(len(mine)),
           "so_numa": int((m._merge != "both").sum()),
           "classe_igual": bool((m.classe_ref == m.classe_nova).all()),
           "k_melhor_igual": bool(((m.k_melhor_ref == m.k_melhor_nova) | (m.k_melhor_ref.isna() & m.k_melhor_nova.isna())).all())}
    dif_r, dif_n = 0.0, 0
    for k in ("-1", "+0", "+1"):
        a, b = m[f"r_k{k}_ref"], m[f"r_k{k}_nova"]
        both = a.notna() & b.notna()
        out[f"r_k{k}_nan_igual"] = bool((a.isna() == b.isna()).all())
        dif_r = max(dif_r, float((a[both] - b[both]).abs().max()) if both.any() else 0.0)
        dif_n = max(dif_n, int((m[f"n_k{k}_ref"] - m[f"n_k{k}_nova"]).abs().max()))
    out["dif_max_r"] = dif_r
    out["dif_max_n"] = dif_n
    out["passa"] = bool(out["so_numa"] == 0 and out["classe_igual"] and out["k_melhor_igual"] and dif_r <= 1e-4
                        and dif_n == 0 and all(out[f"r_k{k}_nan_igual"] for k in ("-1", "+0", "+1")))
    return out


def classes_por_ano(m: pd.DataFrame) -> dict:
    out = {}
    for teste in ("v1", "im"):
        c = vl.contagem_classes(m.rename(columns={f"classe_{teste}": "classe"}), range(2016, 2026))
        out[teste] = {int(a): r.to_dict() for a, r in c.iterrows()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default=str(vl.V2C3))
    ap.add_argument("--rede", default=None)
    ap.add_argument("--sem-c3", action="store_true")
    args = ap.parse_args()
    vl.configura(Path(args.saida), Path(args.rede) if args.rede else None)
    SAIDA, REDE, com_c3 = vl.SAIDA, vl.REDE, not args.sem_c3
    SAIDA.mkdir(parents=True, exist_ok=True)
    vl.inicia_log("w02" + ("_c3" if com_c3 else "_sem_c3"))
    print("saída:", SAIDA, "| rede do item 1:", REDE, "| C3:", com_c3)
    rel = {"inicio": vl.agora_local(), "criterios_sha256": vl.sha_criterios(), "regra": vl.confere_regra()}
    if com_c3:
        rel["criterios_v2c3_sha256"] = (vl.V2C3 / "CRITERIOS_V2C3.sha256").read_text(encoding="utf-8").split()[0]
    if not rel["regra"]["confere"]:
        raise SystemExit("PARADA: o SHA-256 da regra não confere")
    d = vl.dados()
    conv_ana, meta = d["conv_ana"], d["meta"]

    # 4.3 conferência de identidade (i) etapa 3 e (ii) degrau 1
    q0 = vl.qc_v1(d, conv_ana, meta)
    v0 = vl.volume_v2(d, q0["v1c"], conv_ana, meta)
    id_e3 = vl.compara_h5(q0["v1g"], v0["v2g"], CHUVA / "chuva_v2_62776800.h5")
    id_e3["marcacoes"] = vl.compara_marcas(q0["tab"], CHUVA / "marcacoes_qc_62776800.csv")
    rel4 = json.loads((CHUVA / "relatorio_v04_v1_v2.json").read_text(encoding="utf-8"))
    id_e3["frac_volume_igual"] = bool(all(abs(v0["info_v2"]["frac_volume"][k] - rel4["v2"]["frac_volume"][k]) < 1e-12
                                          for k in rel4["v2"]["frac_volume"]))
    conv_d1, meta_d1 = vl.le_rede(D1 / "rede_convencional_deg1_62776800.parquet", D1 / "meta_convencional_deg1_62776800.parquet")
    q1 = vl.qc_v1(d, conv_d1, meta_d1)
    v1d = vl.volume_v2(d, q1["v1c"], conv_d1, meta_d1)
    id_d1 = vl.compara_h5(q1["v1g"], v1d["v2g"], D1 / "chuva_v2_deg1_62776800.h5")
    id_d1["marcacoes"] = vl.compara_marcas(q1["tab"], D1 / "marcacoes_qc_deg1_62776800.csv")
    rel3d = json.loads((D1 / "relatorio_s03_v2_deg1.json").read_text(encoding="utf-8"))
    id_d1["frac_volume_igual"] = bool(all(abs(v1d["info_v2"]["frac_volume"][k] - rel3d["v2_deg1"]["frac_volume"][k]) < 1e-12
                                          for k in rel3d["v2_deg1"]["frac_volume"]))
    rel["identidade"] = {"etapa3": id_e3, "degrau1": id_d1}
    print("identidade etapa 3:", id_e3)
    print("identidade degrau 1:", id_d1)
    ok = (id_e3["passa"] and id_e3["marcacoes"]["iguais"] and id_d1["passa"] and id_d1["marcacoes"]["iguais"])
    if not ok:
        vl.grava_json(SAIDA / "relatorio_w02_construcao.json", rel)
        raise SystemExit("PARADA (critério 4.3): o caminho não reproduz a etapa 3 ou o degrau 1")
    rel["qc_etapa3"] = resumo_qc(q0)
    rel["qc_degrau1"] = resumo_qc(q1)

    # 3.7 conferência da implementação dos testes: rede da etapa 3 e V1 da etapa 3 contra o diagnóstico
    with h5py.File(CHUVA / "chuva_v2_62776800.h5", "r") as f:
        v1_e3 = f["precipitation_v1"][:]
    t_v1_e3, t_im_e3, _ = vl.testes_dia(d, conv_ana, meta, vl.grade_df(v1_e3, d))
    rel["conferencia_testes_diag"] = confere_diag(t_v1_e3)
    print("conferência dos testes contra o diagnóstico:", rel["conferencia_testes_diag"])
    if not rel["conferencia_testes_diag"]["passa"]:
        vl.grava_json(SAIDA / "relatorio_w02_construcao.json", rel)
        raise SystemExit("PARADA (critério 3.7): os testes não reproduzem o diagnóstico")
    m_e3 = vl.junta_testes(t_v1_e3, t_im_e3)
    m_e3.to_csv(SAIDA / "teste_dia_rede_etapa3.csv", index=False, float_format="%.4f")

    # 2. QC e V1 na rede do item 1
    rede1, meta_r = vl.le_rede(REDE / "rede_item1_62776800.parquet", REDE / "meta_rede_v2c_62776800.parquet")
    fonte = pd.read_csv(REDE / "fonte_por_coluna_62776800.csv").set_index("coluna")
    q = vl.qc_v1(d, rede1, meta_r)
    q["tab"].to_csv(SAIDA / "marcacoes_qc_v2c_62776800.csv", index=False, encoding="utf-8")
    rel["qc_v2c"] = resumo_qc(q)
    rel["v1_v2c"] = q["info_v1"]
    print("QC na rede do item 1:", {k: v for k, v in rel["qc_v2c"].items() if k != "r4_detalhe"})
    print("V1:", q["info_v1"])

    # 3. C2: os dois testes, a decisão e a borda
    v1_df = vl.grade_df(q["v1g"], d)
    t_v1, t_im, otto = vl.testes_dia(d, rede1, meta_r, v1_df)
    m = vl.junta_testes(t_v1, t_im)
    m["nome"] = [str(meta_r.at[c, "nome"]) for c in m.codigo]
    m["operadora"] = [str(meta_r.at[c, "Operadora_Sigla"]) for c in m.codigo]
    m["fonte"] = [fonte.at[c, "fonte"] for c in m.codigo]
    m["prefixo_sibh"] = [fonte.at[c, "prefixo_sibh"] for c in m.codigo]
    m.to_csv(SAIDA / "c2_testes_rede_item1.csv", index=False, float_format="%.4f")
    rel["c2_classes_por_ano"] = classes_por_ano(m)
    cor = m[m.k_c2 != 0].copy()
    cols = ["codigo", "nome", "operadora", "fonte", "prefixo_sibh", "ano", "k_c2", "dias_conv",
            "n_k+0_v1", "r_k-1_v1", "r_k+0_v1", "r_k+1_v1", "classe_v1", "k_melhor_v1",
            "n_k+0_im", "r_k-1_im", "r_k+0_im", "r_k+1_im", "classe_im", "k_melhor_im"]
    cor[cols].to_csv(SAIDA / "c2_corrigidos.csv", index=False, float_format="%.4f")
    so_um = m[((m.classe_v1 == "deslocado") ^ (m.classe_im == "deslocado")) |
              ((m.classe_v1 == "deslocado") & (m.classe_im == "deslocado") & (m.k_c2 == 0))]
    rel["c2_corrigidos"] = cor[cols].round(4).to_dict(orient="records")
    rel["c2_deslocado_sem_correcao"] = so_um[cols].round(4).to_dict(orient="records")
    print(f"C2: {len(cor)} posto-anos corrigidos")
    print(cor[cols].round(3).to_string(index=False))
    print("deslocado em um só teste (ou com k diferente), sem correção:", len(so_um))
    print(so_um[cols].round(3).to_string(index=False))
    kmap = {(r.codigo, int(r.ano)): int(r.k_c2) for r in cor.itertuples()}
    rede_f, borda, info_c2 = vl.aplica_c2(rede1, kmap)
    borda.to_csv(SAIDA / "c2_borda.csv", index=False)
    rel["c2_aplicacao"] = info_c2
    rel["c2_borda"] = borda.to_dict(orient="records")
    print("aplicação da C2:", info_c2)
    print("borda:\n", borda.to_string(index=False) if len(borda) else "nenhum")
    rede_f.to_parquet(SAIDA / "rede_final_v2c_62776800.parquet")
    nd = rede1.notna().sum().sum(), rede_f.notna().sum().sum()
    rel["dias_posto_rede"] = {"item1": int(nd[0]), "final": int(nd[1])}
    fpc = json.dumps({c: (fonte.at[c, "fonte"] + (":" + str(fonte.at[c, "prefixo_sibh"]) if fonte.at[c, "fonte"] == "SIBH" else ""))
                      for c in rede_f.columns}, ensure_ascii=False)
    c2txt = json.dumps([[c, a, k] for (c, a), k in sorted(kmap.items())])

    # V2c3: C3 na rede final, depois da C2 (item 3 do CRITERIOS_V2C3.md); QC, V1 e testes da C2 não são refeitos
    if com_c3:
        import c3_lib
        rede_vol, c3tab, c3res = c3_lib.aplica_c3(rede_f, meta_r, v1_df, d, kmap)
        c3tab.to_csv(SAIDA / "c3_candidatos.csv", index=False, encoding="utf-8")
        c3tab[c3tab.sai].to_csv(SAIDA / "c3_retirados.csv", index=False, encoding="utf-8")
        rede_vol.to_parquet(SAIDA / "rede_final_v2c3_62776800.parquet")
        rel["c3"] = {**c3res, "lista_candidatos": c3tab.to_dict(orient="records")}
        rel["dias_posto_rede"]["final_depois_da_c3"] = int(rede_vol.notna().sum().sum())
        c3txt = json.dumps([[r.codigo, r.dia, float(r.valor_mm)] for r in c3tab[c3tab.sai].itertuples()])
        print(f"C3: {c3res['candidatos']} candidatos, {c3res['retirados']} retirados; por ano:",
              c3res["candidatos_por_ano"], c3res["retirados_por_ano"])
        print(c3tab[["codigo", "nome", "dia", "valor_mm", "viz1_max_sobre_V", "viz2_max_sobre_V", "viz3_max_sobre_V",
                     "v1_max_sobre_V", "imerg_max_sobre_V", "sai", "motivo_fica"]].to_string(index=False))
        print("dias que ficaram com menos de 3 postos:", c3res["dias_que_ficaram_com_menos_de_3_postos"])
        crit3_sha = rel["criterios_v2c3_sha256"]
        rot, rot_s2 = "v2c3", "s2c3"
        arq, arq_s2 = "chuva_v2c3_62776800.h5", "chuva_v2c3_s2_62776800.h5"
        ver, ver_s2 = "telemqc-jg-v2c3-2026-11-22", "telemqc-jg-v2c3-s2-2026-11-22"
        desc = ("V2c3 mm/h: volume diario (7 h a 7 h local) da IDW (p=2, d>=50 m) dos convencionais (regra de fonte: "
                "SP Aguas com copia no SIBH lido do SIBH, copia da ANA fora; C1; C2 e C3 aplicadas so no volume), padrao "
                "horario da V1 (telemetria com QC R0-R4 na rede do item 1), do IMERG ou uniforme; R0 de 305 mm/h reaplicado")
        desc_s2 = ("s2 mm/h sobre a V2c3: a V2c3 sem os postos 02247196, 02247182, 02247198 e 02247197 so no volume "
                   "diario; QC, V1, decisoes da C2 e retiradas da C3 iguais as da V2c3; dia com menos de 3 convencionais "
                   "fica NaN")
        ext3 = {"criterios": str(CRIT3), "criterios_sha256": crit3_sha, "criterios_v2c": str(vl.CRIT),
                "criterios_v2c_sha256": vl.sha_criterios(), "regra_sha256_com_emenda_0411": vl.REGRA_SHA_0411,
                "c3_retirados_codigo_dia_mm": c3txt}
        vol_txt = "rede final depois da C2 e da C3"
    else:
        rede_vol = rede_f
        rot, rot_s2 = "v2c", "s2"
        arq, arq_s2 = "chuva_v2c_62776800.h5", "chuva_v2c_s2_62776800.h5"
        ver, ver_s2 = "telemqc-jg-v2c-2026-11-22", "telemqc-jg-v2c-s2-2026-11-22"
        desc = ("V2c mm/h: volume diario (7 h a 7 h local) da IDW (p=2, d>=50 m) dos convencionais (regra de fonte: "
                "SP Aguas com copia no SIBH lido do SIBH, copia da ANA fora; C1; C2 aplicada so no volume), padrao "
                "horario da V1 (telemetria com QC R0-R4 na rede do item 1), do IMERG ou uniforme; R0 de 305 mm/h reaplicado")
        desc_s2 = ("s2 mm/h: a V2c sem os postos 02247196, 02247182, 02247198 e 02247197 so no volume diario; QC, V1 e "
                   "decisoes da C2 iguais as da V2c; dia com menos de 3 convencionais fica NaN")
        ext3 = {}
        vol_txt = "rede final (depois da C2)"

    # 4. V2c (com a C3: V2c3)
    v = vl.volume_v2(d, q["v1c"], rede_vol, meta_r)
    rel[rot] = v["info_v2"]
    rel[f"{rot}_grade"] = v["info_grade"]
    rel[f"{rot}_convencionais_por_dia"] = v["convencionais_por_dia"]
    print(f"{rot}:", v["info_v2"])
    print(f"{rot} na grade:", {k: x for k, x in v["info_grade"].items() if k != "horas_nan_lista"})
    destino = SAIDA / arq
    vl.grava_h5(destino, d, q, v, rede_vol, ver, desc,
                {"fonte_por_coluna": fpc, "c2_corrigidos_codigo_ano_k": c2txt,
                 "rede_do_qc": "rede do item 1 da regra (antes da C2)", "rede_do_volume": vol_txt, **ext3})
    rel[f"saida_{rot}"] = {"arquivo": str(destino), "sha256": vl.sha256(destino)}

    # 6. s2 (com a C3: por cima da V2c3)
    rede_s2 = rede_vol.drop(columns=vl.SUL)
    vs = vl.volume_v2(d, q["v1c"], rede_s2, meta_r)
    rel[rot_s2] = vs["info_v2"]
    rel[f"{rot_s2}_grade"] = vs["info_grade"]
    rel[f"{rot_s2}_convencionais_por_dia"] = vs["convencionais_por_dia"]
    print(f"{rot_s2}:", vs["info_v2"])
    print(f"{rot_s2} na grade:", {k: x for k, x in vs["info_grade"].items() if k != "horas_nan_lista"})
    destino2 = SAIDA / arq_s2
    vl.grava_h5(destino2, d, q, vs, rede_s2, ver_s2, desc_s2,
                {"fonte_por_coluna": json.dumps({c: json.loads(fpc)[c] for c in rede_s2.columns}, ensure_ascii=False),
                 "c2_corrigidos_codigo_ano_k": c2txt, "sem_postos_no_volume": ",".join(vl.SUL),
                 "rede_do_qc": "rede do item 1 da regra (antes da C2), a mesma da V2c",
                 "rede_do_volume": ("rede final da V2c3 (depois da C3) sem os quatro postos do sul" if com_c3 else
                                    "rede final da V2c sem os quatro postos do sul"), **ext3})
    rel[f"saida_{rot_s2}"] = {"arquivo": str(destino2), "sha256": vl.sha256(destino2)}

    # totais anuais na bacia (V2, média ponderada pela área, hora local), para o log
    w = d["area"] / d["area"].sum()
    loc = d["grade"].tz_convert(None) - vl.TZ
    tot = {}
    for nome, arr in (("v2_etapa3", v0["v2g"]), ("v2_deg1", v1d["v2g"]), (rot, v["v2g"]), (rot_s2, vs["v2g"])):
        b = pd.Series(np.nansum(arr * w[None, :], axis=1), index=loc)
        tot[nome] = {int(a): round(float(b[b.index.year == a].sum()), 1) for a in range(2016, 2026)}
    rel["v2_bacia_anual"] = tot
    print("V2 na bacia por ano:", json.dumps(tot, indent=0))
    rel["fim"] = vl.agora_local()
    vl.grava_json(SAIDA / "relatorio_w02_construcao.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
