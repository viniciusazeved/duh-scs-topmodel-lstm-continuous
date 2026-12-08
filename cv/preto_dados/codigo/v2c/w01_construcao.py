"""Etapa 3 do Preto, passo v04: QC de 2020, emenda, portão da emenda nas 245 peças e V1 e V2 nas 182 unidades.

Critérios 3 e 4 do ../chuva/CRITERIOS_ETAPA3.md:
1. janela P1 (a do portão 4.1) e janela 2020 (telemetria do v01, convencionais da cópia da tese com o complemento do
   v02), C1 e convenção de data em cada janela, R4 com a regra 3.5; emenda das máscaras em 2021-01-01 00:00 UTC;
2. portão 4.2 nas 245 peças: V1 igual à do P1 em todas as horas da grade do P1 e V2 igual em todas menos as 10 do dia
   convencional de borda (2021-01-01 00:00 a 09:00 UTC); se não passar, para;
3. V1 e V2 de 2020 a 2025 nas 182 unidades (centroides em EPSG 31983, IMERG da etapa 2) e o h5 no formato da JG;
4. relatos do critério 4.5.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B v04_v1_v2_preto.py
Saídas em ../chuva/: chuva_v2_58585000.h5, marcacoes_qc_58585000.csv, qc_postos_ano_58585000.csv,
telemetricos_por_ano_58585000.csv, c1_teste_convencionais_58585000.csv, fracao_volume_por_ano_58585000.csv,
convencionais_por_ano_58585000.csv, v2_182_vs_p1_mensal_58585000.csv e relatorio_v04_v1_v2.json.

Cópia para a V2c_P (codigo/v2c/w01_construcao.py; critérios 1.3, 2, 3 a 6 de ../../chuva_v2c/CRITERIOS_V2C_P.md):
    ..\\..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w01_construcao.py --saida <pasta> [--sem-regra]
As saídas vão para --saida. Com --sem-regra, a conta do v04 sem mudança, com os nomes do v04 (portão de reprodução,
critério 2). Sem a opção: o item 1 (fonte) vem do relatorio_w00_fonte.json e a conferência das funções dos testes do
relatorio_w01a_confere_testes.json; depois da V1, os dois testes da C2, a decisão e a borda (c2_lib, critério 4), a C3
(c3_preto, critério 5) e a conferência dela com o código da JG (origem_jg/c3_lib.py, critério 5.9); o volume e a V2
saem da rede final (critério 6), no h5 chuva_v2c_58585000.h5 e nas tabelas com o sufixo _v2c. O portão 4.2 nas 245
peças continua com a rede da etapa 3.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import chuva_lib as cl  # noqa: E402
import chuva_preto as cp  # noqa: E402
from chuva_comum import CHUVA, CHUVA_V2C, COD, NV, agora_local, grava_json, inicia_log, sha256  # noqa: E402

CRIT = CHUVA / "CRITERIOS_ETAPA3.md"
SHA_ORIGINAL = (CHUVA / "CRITERIOS_ETAPA3.sha256").read_text(encoding="utf-8").split()[0]
CRIT_V2C = CHUVA_V2C / "CRITERIOS_V2C_P.md"                                   # V2c_P
REGRA = NV / "REGRA_FONTE_E_C2_CHUVA.md"                                       # V2c_P
REGRA_CADEIA = {4485: "bcf31682b242649ef423339c583ee7fb33e959a8382035e580b4cb67870e8ea3",
                6680: "37d0f489b6d892c51891daaa00eb1e603d334deb86bff9c6af430054106d97cf",
                8256: "4b7204a623829da5eddd7bd05c8205061db489da3c22eb427e6988ea81d2822d",
                10384: "51db4611f21c9adade895736650115701ca6cdf9a9db237abdc4c7c07b9d7884",
                14159: "93df25862e86dc7995cb5e3499f5cfbc0b4bb59a69cd295b3223396b81621c67"}
ANOS_C2 = range(2019, 2026)                       # V2c_P, critério 4.1: todos os anos de rótulo da janela


def bacia(df: pd.DataFrame, w: np.ndarray) -> pd.Series:
    a = df.to_numpy(np.float64)
    s = pd.Series(np.nansum(a * w[None, :], axis=1), index=df.index)
    s[np.isnan(a).all(axis=1)] = np.nan
    return s


def compara_p1(v1c: pd.DataFrame, v2: pd.DataFrame, grade: dict, w245: np.ndarray) -> dict:
    """Portão 4.2: V1 em todas as horas da grade do P1; V2 em todas menos as 10 do dia de borda."""
    out = {}
    for nome, serie, arq in (("V1", v1c, "dataset_58585000_telemqc_v1.h5"), ("V2", v2, "dataset_58585000_telemqc.h5")):
        out[nome] = {}
        with h5py.File(cp.SAIDA_TESE / arq, "r") as f:
            for s in cp.SPLITS:
                ref = f[f"{s}/precipitation"][:].astype(np.float64)
                rec = serie.reindex(index=grade[s]).to_numpy(np.float32).astype(np.float64)
                borda = grade[s].isin(cp.BORDA_P1) if nome == "V2" else np.zeros(len(grade[s]), bool)
                fora = ~borda
                dif = np.abs(rec[fora] - ref[fora])
                r = {"horas": int(len(grade[s])), "horas_comparadas": int(fora.sum()),
                     "max_abs_dif": float(np.nanmax(dif)) if np.isfinite(dif).any() else None,
                     "nan_divergentes": int((np.isnan(rec[fora]) != np.isnan(ref[fora])).sum())}
                if borda.any():
                    db = np.abs(rec[borda] - ref[borda])
                    r["borda"] = {"horas": [str(t) for t in grade[s][borda]],
                                  "max_abs_dif": float(np.nanmax(db)),
                                  "bacia_p1_mm_h": [round(float(x), 4) for x in (ref[borda] * w245[None, :]).sum(axis=1)],
                                  "bacia_nova_mm_h": [round(float(x), 4) for x in (rec[borda] * w245[None, :]).sum(axis=1)],
                                  "soma_bacia_p1_mm": round(float((ref[borda] * w245[None, :]).sum()), 3),
                                  "soma_bacia_nova_mm": round(float((rec[borda] * w245[None, :]).sum()), 3)}
                out[nome][s] = r
        out[nome]["passa"] = all(v["max_abs_dif"] is not None and v["max_abs_dif"] <= 1e-4 and v["nan_divergentes"] == 0
                                 for k, v in out[nome].items() if k in cp.SPLITS)
    return out


def tabela_ano(res: dict, janela: str, anos: list[int]) -> pd.DataFrame:
    ra, ca = res["_extras"]["razao_a"], res["_extras"]["cob_a"]
    linhas = []
    for c in ra.columns:
        for a in anos:
            if a in ra.index:
                v = ra.at[a, c]
                linhas.append({"codigo": c, "ano": a, "janela": janela,
                               "razao_valida": None if pd.isna(v) else round(float(v), 3),
                               "cobertura": round(float(ca.at[a, c]), 3) if a in ca.index else None})
    return pd.DataFrame(linhas)


# ------------------------------------------------------------------ V2c_P: fonte, C2 e C3 (critérios 3 a 5)

def confere_regra() -> dict:
    """Cadeia de SHA-256 da regra (texto original e as quatro emendas), contra o REGRA_FONTE_E_C2_CHUVA.sha256."""
    import hashlib
    b = REGRA.read_bytes()
    r = {str(n): hashlib.sha256(b[:n]).hexdigest() for n in REGRA_CADEIA}
    return {"cadeia": r, "bytes": len(b), "confere": bool(len(b) == max(REGRA_CADEIA) and
                                                         all(r[str(n)] == h for n, h in REGRA_CADEIA.items()))}


def c3_da_jg(rede: pd.DataFrame, meta: pd.DataFrame, v1_df: pd.DataFrame, im182: pd.DataFrame, ot182, ordem: list[str],
             kmap: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Critério 5.9 (ii): a aplica_c3 da JG (origem_jg/c3_lib.py, cópia sem edição) chamada com o EPSG do Preto e as
    mesmas entradas. O c3_lib importa v2c_lib (EPSG, cl e dd); aqui esse módulo é um invólucro com o EPSG 31983, a
    chuva_lib copiada e as funções do diagnóstico copiadas."""
    import diag_lib
    sombra = types.ModuleType("v2c_lib")
    sombra.EPSG, sombra.cl, sombra.dd = cp.EPSG, cl, diag_lib
    antigo = sys.modules.get("v2c_lib")
    sys.modules["v2c_lib"] = sombra
    try:
        spec = importlib.util.spec_from_file_location("c3_lib_jg", COD / "origem_jg" / "c3_lib.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        d = {"ot_idx": ot182, "ordem": ordem, "imerg": im182}
        return mod.aplica_c3(rede, meta, v1_df, d, kmap)
    finally:
        if antigo is None:
            sys.modules.pop("v2c_lib", None)
        else:
            sys.modules["v2c_lib"] = antigo


def aplica_regra(cv: pd.DataFrame, meta: pd.DataFrame, v1g: np.ndarray, grade: pd.DatetimeIndex, ordem: list[str],
                 ot182, im182: pd.DataFrame, SAIDA: Path, rel: dict) -> tuple[pd.DataFrame, dict]:
    """Itens 1 e 2 da regra e C3 (critérios 3 a 5). Devolve a rede do volume (depois da C3) e os textos dos atributos."""
    import c2_lib
    import c3_preto
    import diag_lib as dd
    w00 = json.loads((SAIDA / "relatorio_w00_fonte.json").read_text(encoding="utf-8"))
    rel["fonte_item1"] = {k: w00[k] for k in ("aciona", "postos_sp_aguas_no_universo", "com_copia_no_sibh", "resumo")}
    if w00["aciona"]:
        raise SystemExit("PARADA (critério 3.5): o item 1 aciona; a implementação vai para um registro novo")
    w1a = json.loads((SAIDA / "relatorio_w01a_confere_testes.json").read_text(encoding="utf-8"))
    rel["conferencia_testes_w01a"] = {"passa": w1a["passa"]}
    if not w1a["passa"]:
        raise SystemExit("PARADA (critério 4.7): as funções dos testes não reproduzem o diagnóstico")
    w02 = json.loads((SAIDA / "relatorio_w02_portao.json").read_text(encoding="utf-8"))
    rel["portao_reproducao_w02"] = {"passa": w02["passa"]}
    if not w02["passa"]:
        raise SystemExit("PARADA (critério 2): o portão de reprodução não passou")
    rede1 = cv
    rede1.to_parquet(SAIDA / "rede_item1_58585000.parquet")
    print("item 1 (fonte):", w00["resumo"])

    # C2 (critério 4): os dois testes, a decisão e a borda
    v1_df = pd.DataFrame(v1g.astype(np.float64), index=grade, columns=ordem)
    otto = dd.ottobacia_do_posto(meta, list(rede1.columns), ot182, ordem, cp.EPSG)
    otto.to_csv(SAIDA / "unidade_do_posto_58585000.csv")
    uni = sorted(set(otto.ottobacia))
    t_v1 = dd.testa(rede1, dd.referencias(v1_df, uni), otto, ANOS_C2)
    t_im = dd.testa(rede1, dd.referencias(im182, uni), otto, ANOS_C2)
    m = c2_lib.junta_testes(t_v1, t_im)
    m["nome"] = [str(meta.at[c, "nome"]) for c in m.codigo]
    m["contem"] = [bool(otto.at[c, "contem"]) for c in m.codigo]
    m.to_csv(SAIDA / "c2_testes_58585000.csv", index=False, float_format="%.4f")
    cols = ["codigo", "nome", "ano", "k_c2", "dias_conv", "ottobacia", "n_k+0_v1", "r_k-1_v1", "r_k+0_v1", "r_k+1_v1",
            "classe_v1", "k_melhor_v1", "n_k+0_im", "r_k-1_im", "r_k+0_im", "r_k+1_im", "classe_im", "k_melhor_im"]
    cor = m[m.k_c2 != 0].copy()
    cor[cols].to_csv(SAIDA / "c2_corrigidos_58585000.csv", index=False, float_format="%.4f")
    so_um = m[((m.classe_v1 == "deslocado") ^ (m.classe_im == "deslocado")) |
              ((m.classe_v1 == "deslocado") & (m.classe_im == "deslocado") & (m.k_c2 == 0))]
    cont = {}
    for t in ("v1", "im"):
        c = c2_lib.contagem_classes(m.rename(columns={f"classe_{t}": "classe"}), ANOS_C2)
        cont[t] = {int(a): {k: int(v) for k, v in r.items()} for a, r in c.iterrows()}
    rel["c2"] = {"anos": list(ANOS_C2), "posto_anos": int(len(m)), "classes_por_ano": cont,
                 "corrigidos": cor[cols].round(4).to_dict(orient="records"),
                 "deslocado_sem_correcao": so_um[cols].round(4).to_dict(orient="records")}
    print(f"C2: {len(cor)} posto-anos corrigidos")
    print(cor[cols].round(3).to_string(index=False) if len(cor) else "nenhum")
    print("deslocado em um só teste (ou com k diferente), sem correção:", len(so_um))
    print(so_um[cols].round(3).to_string(index=False) if len(so_um) else "nenhum")
    kmap = {(r.codigo, int(r.ano)): int(r.k_c2) for r in cor.itertuples()}
    rede2, borda, info_c2 = c2_lib.aplica_c2(rede1, kmap)
    borda.to_csv(SAIDA / "c2_borda_58585000.csv", index=False)
    rede2.to_parquet(SAIDA / "rede_depois_c2_58585000.parquet")
    rel["c2"]["aplicacao"] = info_c2
    rel["c2"]["borda"] = borda.to_dict(orient="records")
    rel["c2"]["rede_igual_a_do_item1_fora_dos_corrigidos"] = bool(
        rede2.drop(columns=sorted({c for c, _ in kmap})).reindex(rede1.index)
        .equals(rede1.drop(columns=sorted({c for c, _ in kmap}))))
    print("aplicação da C2:", info_c2)
    print("borda:\n", borda.to_string(index=False) if len(borda) else "nenhum")

    # C3 (critério 5), com a conferência contra o código da JG (5.9 ii)
    rede3, c3tab, c3res = c3_preto.aplica_c3(rede2, meta, v1_df, im182, otto, kmap, cp.EPSG)
    c3tab.to_csv(SAIDA / "c3_candidatos_58585000.csv", index=False, encoding="utf-8")
    c3tab[c3tab.sai].to_csv(SAIDA / "c3_retirados_58585000.csv", index=False, encoding="utf-8")
    rede3.to_parquet(SAIDA / "rede_final_v2c_58585000.parquet")
    meta_jg = meta.copy()
    meta_jg["Operadora_Sigla"] = [w00["operadora"].get(c, "") for c in meta_jg.index]
    rede_jg, tab_jg, res_jg = c3_da_jg(rede2, meta_jg, v1_df, im182, ot182, ordem, kmap)
    descritivas = ("nome", "operadora", "fonte", "motivo_fica")          # texto, fora da comparação
    chave = [c for c in tab_jg.columns if c not in descritivas]
    falta = [c for c in chave if c not in c3tab.columns]
    texto = {k: (t.reindex(columns=chave).to_csv(index=False, float_format="%.6g") if len(t) else "")
             for k, t in (("minha", c3tab), ("jg", tab_jg))}
    conf = {"colunas_comparadas": chave, "colunas_que_faltam_na_minha": falta,
            "candidatos": [int(len(c3tab)), int(len(tab_jg))],
            "tabela_igual": bool(not falta and texto["minha"] == texto["jg"]),
            "rede_igual": bool(rede3.equals(rede_jg)),
            "resumo_igual": bool(json.dumps(c3res, sort_keys=True, default=str) ==
                                 json.dumps(res_jg, sort_keys=True, default=str))}
    conf["passa"] = bool(conf["tabela_igual"] and conf["rede_igual"] and conf["resumo_igual"])
    if not conf["tabela_igual"] and len(tab_jg):
        tab_jg.to_csv(SAIDA / "c3_candidatos_codigo_jg_58585000.csv", index=False, encoding="utf-8")
    rel["c3"] = {**c3res, "conferencia_codigo_jg": conf, "lista_candidatos": c3tab.to_dict(orient="records")}
    print(f"C3: {c3res['candidatos']} candidatos, {c3res['retirados']} retirados; por ano:",
          c3res["candidatos_por_ano"], c3res["retirados_por_ano"])
    print(c3tab[["codigo", "nome", "dia", "valor_mm", "viz1_max_sobre_V", "viz2_max_sobre_V", "viz3_max_sobre_V",
                 "v1_max_sobre_V", "imerg_max_sobre_V", "sai", "motivo_fica"]].to_string(index=False)
          if len(c3tab) else "nenhum")
    print("C3 contra o código da JG:", conf)
    if not conf["passa"]:
        grava_json(SAIDA / "relatorio_w01_construcao.json", rel)
        raise SystemExit("PARADA (critério 5.9 ii): a C3 diverge da aplica_c3 da JG")
    txt = {"fonte_item1": w00["resumo"],
           "c2_corrigidos_codigo_ano_k": json.dumps([[c, a, k] for (c, a), k in sorted(kmap.items())]),
           "c3_retirados_codigo_dia_mm": json.dumps([[r.codigo, r.dia, float(r.valor_mm)]
                                                     for r in c3tab[c3tab.sai].itertuples()] if len(c3tab) else [])}
    return rede3, txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--sem-regra", action="store_true")
    args = ap.parse_args()
    SAIDA = Path(args.saida)
    regra = not args.sem_regra
    SAIDA.mkdir(parents=True, exist_ok=True)

    def arq(base: str) -> Path:                       # V2c_P: sufixo _v2c nas tabelas da construção com a regra
        return SAIDA / (f"{base}_v2c_58585000.csv" if regra else f"{base}_58585000.csv")
    REL = "relatorio_w01_construcao.json" if regra else "relatorio_v04_v1_v2.json"
    inicia_log("w01" if regra else "w01_sem_regra")
    rel = {"inicio": agora_local(), "criterios_sha256_original": SHA_ORIGINAL, "criterios_sha256_arquivo_atual": sha256(CRIT),
           "chuva_lib_sha256": sha256(Path(cl.__file__))}
    if regra:
        rel["criterios_v2c_p_sha256_original"] = (CHUVA_V2C / "CRITERIOS_V2C_P.sha256").read_text(
            encoding="utf-8").split()[0]
        rel["criterios_v2c_p_sha256_arquivo_atual"] = sha256(CRIT_V2C)
        rel["regra"] = confere_regra()
        if not rel["regra"]["confere"]:
            raise SystemExit("PARADA: a cadeia de SHA-256 da regra não confere")
    meta = cp.meta_p1()
    uni = pd.read_csv(CHUVA / "postos" / "universo_58585000.csv", dtype={"codigo": str})
    uni["codigo"] = uni.codigo.str.zfill(8)
    dentro = uni.set_index("codigo").dentro_182.astype(bool)

    # ------------------------------------------------------------------ 1. janelas de QC
    jp = cp.janela_p1(meta)
    j20 = cp.janela_2020(meta, jp["piv"])
    for nome, j in (("P1", jp), ("2020", j20)):
        print(f"janela {nome}: {j['piv'].shape[1]} telemétricos, {j['piv'].shape[0]} horas "
              f"({j['piv'].index.min()} a {j['piv'].index.max()}), {j['conv'].shape[1]} convencionais "
              f"({j['conv'].index.min().date()} a {j['conv'].index.max().date()})")
        print(f"  C1 tirou: {j['c1'][j['c1'].sai].codigo.tolist() if len(j['c1']) else []}; convenção: "
              f"{j['res']['convencao_data']}; marcações: {j['res']['marcacoes']}")
    rel["janela_p1"] = {"telemetricos": list(jp["piv"].columns), "horas": int(jp["piv"].shape[0]),
                        "convencionais": list(jp["conv"].columns), "c1": jp["c1"].round(3).to_dict(orient="records"),
                        "convencao_data": jp["res"]["convencao_data"], "marcacoes": jp["res"]["marcacoes"],
                        "postos_fora_r4": jp["res"]["postos_fora_r4"]}
    rel["janela_2020"] = {"telemetricos": j20["rede"], "horas": int(j20["piv"].shape[0]),
                          "primeira_hora": str(j20["piv"].index.min()), "ultima_hora": str(j20["piv"].index.max()),
                          "convencionais": list(j20["conv"].columns), "c1": j20["c1"].round(3).to_dict(orient="records"),
                          "convencao_data": j20["res"]["convencao_data"], "marcacoes_sem_r4": j20["res"]["marcacoes"],
                          "postos_fora_r4": j20["fora_r4"], "r4_detalhe": j20["r4_detalhe"]}
    paradas = []
    if len(jp["c1"]) and jp["c1"].sai.any():
        paradas.append("C1 tirou série na janela P1 (critério 3.3)")
    for nome, j in (("P1", jp), ("2020", j20)):
        if j["res"]["convencao_data"]["desloc_dias"] != 0:
            paradas.append(f"convenção de data diferente de 0 na janela {nome} (critério 3.4)")
    if paradas:
        rel["paradas"] = paradas
        grava_json(SAIDA / REL, rel)
        raise SystemExit("PARADA: " + "; ".join(paradas))

    piv, mask = cp.emenda(j20, jp)
    cv = cp.conv_v2(j20)
    rel["emenda"] = {"telemetricos": list(piv.columns), "horas": int(piv.shape[0]), "primeira": str(piv.index.min()),
                     "ultima": str(piv.index.max()), "horas_mascaradas": int(mask.to_numpy().sum()),
                     "mascara_igual_ao_p1_desde_2021": bool(mask.loc[mask.index >= cp.CORTE, jp["mask"].columns]
                                                            .equals(jp["mask"])),
                     "convencionais_v2": list(cv.columns), "dias_conv": [str(cv.index.min().date()), str(cv.index.max().date())]}
    print("emenda:", {k: v for k, v in rel["emenda"].items() if k not in ("telemetricos", "convencionais_v2")})

    # ------------------------------------------------------------------ 2. portão 4.2 nas 245 peças
    c245, ordem245, _ = cp.centroides_245()
    with h5py.File(cp.SAIDA_TESE / "dataset_58585000_telemqc.h5", "r") as f:
        a245 = f["ottobacia/area_km2"][:].astype(np.float64)
    w245 = a245 / a245.sum()
    grade_p1 = cp.grade_p1()
    px, py = cl.xy(meta, list(piv.columns), cp.EPSG)
    v1_245, info_v1_245 = cl.idw(piv, px.to_numpy(), py.to_numpy(), c245, ordem245, mascara=mask, sem_posto_nan=True)
    idx245 = cl.indice_completo(piv.index, *grade_p1.values())
    v1c_245 = v1_245.reindex(idx245)
    conv_o_245, _ = cl.convencional_ottobacias(c245, cv, meta, cp.EPSG)
    im245 = pd.concat([cp.imerg_2020_245(ordem245), cp.imerg_p1_245(ordem245)])
    v2_245, info_v2_245, _ = cl.constroi_v2(v1c_245, conv_o_245, im245)
    comp = compara_p1(v1c_245, v2_245, grade_p1, w245)
    rel["portao_4_2"] = {"comparacao": comp, "info_v2_245": {k: info_v2_245[k] for k in (
        "dias_otto_conv_nan", "dias_sem_posto", "horas_sem_posto", "frac_volume", "horas_otto_acima_100", "max_mm_h")},
                         "resultado": "passa" if comp["V1"]["passa"] and comp["V2"]["passa"] else "NÃO PASSA"}
    print("PORTÃO 4.2:", rel["portao_4_2"]["resultado"])
    print(json.dumps({k: {s: {kk: vv for kk, vv in v.items() if kk != "borda"} for s, v in comp[k].items() if s in cp.SPLITS}
                      for k in ("V1", "V2")}, indent=1))
    print("borda (train):", json.dumps(comp["V2"]["train"].get("borda", {}), ensure_ascii=False))
    if rel["portao_4_2"]["resultado"] != "passa":
        grava_json(SAIDA / REL, rel)
        raise SystemExit("PARADA: portão 4.2 não passou")
    b245 = {"V1": bacia(v1c_245, w245), "V2": bacia(v2_245, w245)}
    del v1_245, v1c_245, conv_o_245, im245, v2_245

    # ------------------------------------------------------------------ 3. V1 e V2 nas 182 unidades
    c, ordem, area, ot182 = cp.centroides_182()
    w = area / area.sum()
    grade, im182 = cp.forcantes_182(ordem)
    v1, info_v1 = cl.idw(piv, px.to_numpy(), py.to_numpy(), c, ordem, mascara=mask, sem_posto_nan=True)
    idx = cl.indice_completo(piv.index, grade)
    v1c = v1.reindex(idx)
    cv_vol, txt_regra = cv, {}                          # V2c_P: rede do volume (sem a regra, a da etapa 3)
    if regra:
        cv_vol, txt_regra = aplica_regra(cv, meta, v1c.reindex(grade).to_numpy(np.float32), grade, ordem, ot182,
                                         im182, SAIDA, rel)
    conv_o, n_conv = cl.convencional_ottobacias(c, cv_vol, meta, cp.EPSG)
    v2, info_v2, padrao = cl.constroi_v2(v1c, conv_o, im182)
    rel["v1"] = {**info_v1, "horas_sem_posto_no_indice_completo": int(v1c.isna().all(axis=1).sum()),
                 "horas_sem_posto_na_grade": int(v1c.reindex(grade).isna().all(axis=1).sum())}
    rel["v2"] = info_v2
    print("V1:", rel["v1"])
    print("V2:", info_v2)
    v1g = v1c.reindex(grade).to_numpy(np.float32)
    v2g = v2.reindex(grade).to_numpy(np.float32)
    nan_v2 = np.isnan(v2g).all(axis=1)
    rel["v2_grade"] = {"horas": int(len(grade)), "horas_nan": int(nan_v2.sum()),
                       "horas_nan_lista": [str(t) for t in grade[nan_v2][:40]],
                       "horas_unidade_nan": int(np.isnan(v2g).sum()),
                       "media_mm_h": float(np.nanmean(v2g)), "max_mm_h": float(np.nanmax(v2g)),
                       "horas_unidade_acima_100": int(np.nansum(v2g > 100))}
    print("V2 na grade:", {k: v for k, v in rel["v2_grade"].items() if k != "horas_nan_lista"},
          rel["v2_grade"]["horas_nan_lista"][:3], "...")

    # ------------------------------------------------------------------ 4. relatos (critério 4.5)
    # 4a. fração do volume por padrão e por ano (ano do dia local D - 1), sem peso e com peso de área
    dia = cl.dia_convencional(v2.index.tz_convert(None) - cl.TZ, 0)
    vol = v2.groupby(dia).sum(min_count=1).reindex(padrao.index)
    nomes = {1: "telemetrico", 2: "imerg", 3: "uniforme", 4: "imerg_sem_posto", 5: "uniforme_sem_posto"}
    linhas = []
    anos_d = (padrao.index - pd.Timedelta(days=1)).year
    for a in sorted(set(anos_d)):
        sel = anos_d == a
        V, P = vol.to_numpy()[sel], padrao.to_numpy()[sel]
        for peso, ww in (("sem_peso", np.ones(len(ordem))), ("area", area)):
            Vw = np.nan_to_num(V) * ww[None, :]
            tot = Vw.sum()
            r = {"ano": int(a), "peso": peso, "dias": int(sel.sum()), "volume_total": round(float(tot), 1)}
            for k, n in nomes.items():
                r[n] = round(float(Vw[P == k].sum() / tot), 4) if tot > 0 else None
            linhas.append(r)
    fr = pd.DataFrame(linhas)
    fr.to_csv(arq("fracao_volume_por_ano"), index=False)
    rel["fracao_volume_por_ano"] = fr.to_dict(orient="records")
    print("fração do volume por ano (peso de área):\n", fr[fr.peso == "area"].to_string(index=False))

    # 4b. convencionais por dia e telemétricos por ano
    nc = n_conv.reindex(pd.date_range("2020-01-01", "2025-12-31", freq="D"))
    conv_ano = pd.DataFrame([{"ano": int(a), "min": int(g.min()), "mediana": float(g.median()), "max": int(g.max()),
                              "postos_com_dado": int(cv_vol.loc[str(a)].notna().any().sum())}
                             for a, g in nc.groupby(nc.index.year)])
    conv_ano.to_csv(arq("convencionais_por_ano"), index=False)
    rel["convencionais_por_ano"] = conv_ano.to_dict(orient="records")
    cont = cl.contagem_aprovados(piv, mask, dentro.reindex(piv.columns).fillna(False), range(2020, 2026))
    cont.to_csv(arq("telemetricos_por_ano"), index=False)
    por_ano = cont.assign(ok=cont.frac_aprovada >= 0.5, okb=cont.frac_bruta >= 0.5).groupby("ano").apply(
        lambda g: pd.Series({"brutos_20km": int(g.okb.sum()), "aprovados_20km": int(g.ok.sum()),
                             "brutos_dentro": int((g.okb & g.dentro).sum()), "aprovados_dentro": int((g.ok & g.dentro).sum())}))
    rel["telemetricos_por_ano"] = por_ano.to_dict(orient="index")
    print("convencionais por ano:\n", conv_ano.to_string(index=False))
    print("telemétricos por ano:\n", por_ano.to_string())

    # 4c. marcações e razões anuais por posto
    t1 = jp["tab"].assign(janela="P1 (desde 2021-01-01 00:00 UTC)", vale_na_serie=True)
    t2 = j20["tab"].assign(janela="2020 (antes de 2021-01-01 00:00 UTC)")
    hora_utc = pd.to_datetime(t2.periodo, errors="coerce") + cl.TZ
    t2["vale_na_serie"] = np.where(t2.regra.isin(["R0", "R3", "R3 mantida pelo par"]),
                                   (hora_utc < cp.CORTE.tz_convert(None)).to_numpy(), True)
    marc = pd.concat([t2, t1], ignore_index=True)
    marc.to_csv(arq("marcacoes_qc"), index=False, encoding="utf-8")
    rel["marcacoes_2020_que_valem"] = t2[t2.vale_na_serie].groupby("regra").size().to_dict()
    rel["marcacoes_2020_por_posto"] = t2[t2.vale_na_serie].groupby(["codigo", "regra"]).size().unstack(fill_value=0) \
        .to_dict(orient="index")
    qa = pd.concat([tabela_ano(j20["res"], "2020", [2020]), tabela_ano(jp["res"], "P1", list(range(2021, 2026)))])
    qa["fora_r4"] = qa.codigo.isin(cp.P1_FORA_R4)
    qa.to_csv(arq("qc_postos_ano"), index=False)
    pd.concat([jp["c1"].assign(janela="P1"), j20["c1"].assign(janela="2020")]).to_csv(
        arq("c1_teste_convencionais"), index=False, float_format="%.4f")
    print("marcações de 2020 que valem na série:", rel["marcacoes_2020_que_valem"])

    # 4d. V2 das 182 contra a V2 do P1 e contra a construção das 245, na média da bacia (mês local)
    b182 = {"V1": bacia(v1c.reindex(grade), w), "V2": bacia(v2.reindex(grade), w)}
    with h5py.File(cp.SAIDA_TESE / "dataset_58585000_telemqc.h5", "r") as f:
        p1 = pd.concat([pd.Series((f[f"{s}/precipitation"][:].astype(np.float64) * w245[None, :]).sum(axis=1),
                                  index=grade_p1[s]) for s in cp.SPLITS])
    mens = pd.DataFrame({"V2_182": b182["V2"], "V2_245_emenda": b245["V2"].reindex(grade), "V2_P1": p1.reindex(grade),
                         "V1_182": b182["V1"], "V1_245_emenda": b245["V1"].reindex(grade)})
    mens.index = mens.index.tz_convert(None) - cl.TZ
    mm = mens.resample("MS").sum(min_count=1)
    mm.to_csv(arq("v2_182_vs_p1_mensal"), float_format="%.3f")
    so_p1 = mens.dropna(subset=["V2_P1"])
    an = so_p1.groupby(so_p1.index.year)[["V2_182", "V2_P1", "V2_245_emenda"]].sum()
    an20 = mens.loc["2020-01-01":"2020-12-31 23:00"][["V2_182", "V2_245_emenda", "V1_182", "V1_245_emenda"]].sum()
    rel["v2_182_vs_p1"] = {"anual_horas_da_grade_do_p1": an.round(2).to_dict(orient="index"),
                           "razao_anual_182_sobre_p1": (an.V2_182 / an.V2_P1).round(5).to_dict(),
                           "razao_mensal_182_sobre_p1_min_max": [
                               round(float((mm.V2_182 / mm.V2_P1)[mm.V2_P1 >= 20].min()), 4),
                               round(float((mm.V2_182 / mm.V2_P1)[mm.V2_P1 >= 20].max()), 4)],
                           "ano_local_2020": an20.round(2).to_dict()}
    print("V2 das 182 contra a do P1 (anual, horas da grade do P1):\n", an.round(1).to_string())
    print("2020 local:", an20.round(1).to_dict())

    # ------------------------------------------------------------------ 5. h5 de saída
    dias = padrao.index
    destino = SAIDA / ("chuva_v2c_58585000.h5" if regra else "chuva_v2_58585000.h5")
    with h5py.File(destino, "w") as f:
        f.create_dataset("timestamps", data=(grade.as_unit("s").asi8).astype(np.int64))
        f["timestamps"].attrs["descricao"] = "segundos UTC desde 1970, rotulo no inicio da hora (grade da etapa 2)"
        f.create_dataset("precipitation", data=v2g, compression="gzip")
        f["precipitation"].attrs["descricao"] = (
            "V2 (telemqc do Preto), mm/h: volume diario (7 h a 7 h local) da IDW (p=2, d>=50 m) dos convencionais, "
            "padrao horario da V1 (telemetria com QC R0-R4), do IMERG da etapa 2 ou uniforme; R0 de 305 mm/h "
            "reaplicado; 2020 = lead-in; NaN em 2025-12-31 10:00 a 23:00 UTC (dia convencional 2026-01-01 sem dado)")
        if regra:                                      # V2c_P: descrição da forçante com a regra
            f["precipitation"].attrs["descricao"] = (
                "V2c_P (telemqc do Preto com a regra de fonte e C2 e a C3), mm/h: volume diario (7 h a 7 h local) da "
                "IDW (p=2, d>=50 m) dos convencionais (item 1 da regra sem caso no Preto; C2 e C3 so no volume), "
                "padrao horario da V1 (telemetria com QC R0-R4 da etapa 3), do IMERG da etapa 2 ou uniforme; R0 de "
                "305 mm/h reaplicado; 2020 = lead-in; NaN em 2025-12-31 10:00 a 23:00 UTC (dia convencional "
                "2026-01-01 sem dado)")
        f.create_dataset("precipitation_v1", data=v1g, compression="gzip")
        f["precipitation_v1"].attrs["descricao"] = ("V1, mm/h: telemetria ANA com QC por regra (R0-R4) em duas janelas "
                                                    "(2020 e P1, emendadas em 2021-01-01 00:00 UTC), IDW(p=2) dinamica "
                                                    "por hora, d>=50 m; NaN = hora sem posto")
        f.create_dataset("cobacia", data=np.array(ordem, dtype="S"))
        f.create_dataset("dias_convencionais", data=(pd.DatetimeIndex(dias).as_unit("s").asi8).astype(np.int64))
        f.create_dataset("padrao_v2", data=padrao.to_numpy(np.int8), compression="gzip")
        f["padrao_v2"].attrs["codigos"] = ("0 sem volume convencional; 1 telemetrico (V1); 2 IMERG; 3 uniforme; "
                                           "4 IMERG por hora sem posto; 5 uniforme por hora sem posto")
        f.create_dataset("convencional_ottobacia_mm_dia", data=conv_o.reindex(dias).to_numpy(np.float32), compression="gzip")
        f.create_dataset("convencionais_no_dia", data=n_conv.reindex(dias).fillna(0).to_numpy(np.int16))
        f.attrs.update({"bacia": "58585000", "epsg_metrico": cp.EPSG, "versao": "telemqc-preto-2026-11-22",
                        "criterios": str(CRIT), "criterios_sha256": sha256(CRIT), "criterios_sha256_original": SHA_ORIGINAL,
                        "qc_params": json.dumps(jp["res"]["params"]),
                        "postos_fora_r4": ",".join(sorted(set(jp["res"]["postos_fora_r4"]) | set(j20["fora_r4"]))),
                        "telemetricos": ",".join(piv.columns), "telemetricos_2020": ",".join(j20["rede"]),
                        "convencionais": ",".join(cv_vol.columns),
                        "janelas_qc": "2020: horas antes de 2021-01-01 00:00 UTC; P1: dai em diante (igual ao P1)",
                        "borda_2021_01_01": "dia convencional 2021-01-01 inteiro (no P1, incompleto)",
                        "cap_mm_h": 305.0, "created": datetime.now().isoformat(timespec="seconds")})
        if regra:                                      # V2c_P: atributos da regra (critério 6.2)
            f.attrs.update({"versao": "telemqc-preto-v2c-2026-11-22", "criterios": str(CRIT_V2C),
                            "criterios_sha256": sha256(CRIT_V2C),
                            "criterios_sha256_original": rel["criterios_v2c_p_sha256_original"],
                            "criterios_etapa3": str(CRIT), "criterios_etapa3_sha256": sha256(CRIT),
                            "criterios_etapa3_sha256_original": SHA_ORIGINAL,
                            "regra": str(REGRA), "regra_sha256_cadeia": json.dumps(rel["regra"]["cadeia"]),
                            "rede_do_qc": "rede da etapa 3 (o item 1 da regra nao aciona no Preto); QC e V1 da etapa 3",
                            "rede_do_volume": "rede da etapa 3 depois da C2 e da C3", **txt_regra})
    rel["saida"] = {"arquivo": str(destino), "sha256": sha256(destino)}
    rel["fim"] = agora_local()
    grava_json(SAIDA / REL, rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
