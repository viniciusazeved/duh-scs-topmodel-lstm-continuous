"""V2c_P, w04: relatos da aceitação (critérios 5.9 i e 7.2 a 7.7 de ../../chuva_v2c/CRITERIOS_V2C_P.md).

1. Teste 3.7 em cada janela de QC, com a telemetria da janela depois do R0 e a rede final recortada no intervalo dos
   convencionais da janela; conferência: com a rede da etapa 3, a mesma conta reproduz a convencao_data das duas
   janelas do relatorio_v04_v1_v2.json; relato do 3.7 no período inteiro, com a telemetria emendada.
2. Teste do dia na rede final (V1 da construção e IMERG da etapa 2), de 2020 a 2025, com contagem e peso de cada
   classe por ano; ao lado, a rede da V2_P (a da etapa 3). Deslocados da rede final listados um a um.
3. Critério de sustentação (emenda das 03:28): peso dos não alinhados no teste contra a V1, por ano, limite 0,102.
4. Fração do volume por padrão por ano, V2c_P ao lado da V2_P (a conta do v04).
5. Maior hora por ano local e horas-unidade acima de 100 mm/h, com a origem, na V2c_P e na V2_P.
6. A1 a A4 lado a lado, a lista da C3 contra a emulação do Fable e as falhas, uma a uma.

    ..\\..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w04_relatos.py
Saídas em ../../chuva_v2c/ (sufixo _58585000): teste_dia_rede_final, teste_dia_por_ano, sustentacao_por_ano,
frac_padrao_lado_a_lado, maior_hora_por_ano, horas_acima_100, aceitacao_lado_a_lado e falhas_v2c (CSV), e
relatorio_w04_relatos.json.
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

import c2_lib  # noqa: E402
import chuva_lib as cl  # noqa: E402
import chuva_preto as cp  # noqa: E402
import diag_lib as dd  # noqa: E402
from chuva_comum import CHUVA, CHUVA_V2C, agora_local, grava_json, inicia_log  # noqa: E402

H5 = {"V2c_P": CHUVA_V2C / "chuva_v2c_58585000.h5", "V2_P": CHUVA / "chuva_v2_58585000.h5"}
ANOS = range(2020, 2026)
ANOS_C2 = range(2019, 2026)
LIMITE_SUSTENTACAO = 0.102                             # emenda das 03:28, item 2
FABLE = {("02244064", "2022-02-11", 318.3), ("02244039", None, 288.2), ("02244039", None, 118.9),
         ("02243202", None, 134.0), ("02244044", None, 121.2)}   # parecer R3 do Fable (rede do P1, 2021 a 2025)


def le_rede(nome: str) -> pd.DataFrame:
    r = pd.read_parquet(CHUVA_V2C / nome)
    r.index = pd.DatetimeIndex(r.index)
    return r


def t37(piv: pd.DataFrame, conv: pd.DataFrame, meta: pd.DataFrame) -> dict:
    """Teste 3.7 como dentro do qc: telemetria em hora local depois do R0 e chuva_lib.casa_convencao."""
    m0 = piv.copy()
    m0.index = m0.index.tz_convert(None) - cl.TZ
    m0 = m0.mask(m0 > cl.PARAMS.cap)
    t = cl.casa_convencao(m0, conv, meta, cl.PARAMS, cp.EPSG)
    return {"desloc_dias": int(t["desloc_dias"]), "corr_mediana": {str(k): v for k, v in t["corr_mediana"].items()},
            "n_pares": int(t["n_pares"]), "passa": bool(t["desloc_dias"] == 0)}


def recorta(rede: pd.DataFrame, intervalo: tuple[str, str]) -> pd.DataFrame:
    r = rede[(rede.index >= intervalo[0]) & (rede.index < intervalo[1])]
    return r.loc[:, r.notna().any()]


def nao_alinhado(w: pd.DataFrame, m: pd.DataFrame, teste: str, anos) -> dict:
    """Peso dos posto-anos não alinhados (deslocado, indefinido ou sem teste) no volume diário da bacia, por ano, sem
    arredondar (a conta do peso_por_classe, como o w03 da V2c3 da JG)."""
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


def horas(x: dict, rede: pd.DataFrame, meta: pd.DataFrame, c: np.ndarray, rotulo: str) -> tuple[list[dict], list[dict]]:
    """Maior hora-unidade por ano local (UTC - 3) e todas as horas-unidade acima de 100 mm/h, com a origem (padrão do
    dia, volume convencional, V1 do dia, fator f e os 3 postos que mais pesam na IDW do dia), como o w03 da V2c3."""
    loc = x["grade"].tz_convert(None) - cl.TZ
    dia = cl.dia_convencional(loc, 0)
    v2 = x["v2"]
    v2z = np.nan_to_num(v2, nan=-1.0)
    cx, cy = cl.xy(meta, list(rede.columns), cp.EPSG)

    def origem(i: int, j: int) -> dict:
        D = dia[i]
        k = x["dias"].get_loc(D)
        sel = dia == D
        v1d = float(np.nansum(x["v1"][sel, j]))
        cv = float(x["conv_o"][k, j])
        w = 1.0 / np.maximum(np.hypot(c[j, 0] - cx.to_numpy(), c[j, 1] - cy.to_numpy()), 50.0) ** 2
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
    return por_ano, [origem(int(i), int(j)) for i, j in zip(ii, jj)]


def tabela_aceitacao(rel: dict, rotulo: str) -> pd.DataFrame:
    lin = []
    for a in ANOS:
        b = rel["testes"]["V2"]["decisivo_2021_2025" if a >= 2021 else "lead_in_2020"]
        a1 = {k: v for k, v in b["A1_fora"].items() if k.startswith(str(a))}
        a2 = b["A2_razao_anual"].get(str(a))
        a3 = rel["a3_todos_os_anos_relato"][str(a)]
        a4 = b["A4"].get(str(a))
        lin.append({"ano": a, "forcante": rotulo, "periodo": "decisivo" if a >= 2021 else "lead-in (so relato)",
                    "A1_meses_avaliados_no_ano": None, "A1_meses_fora": "; ".join(f"{k} ({v})" for k, v in a1.items()) or "nenhum",
                    "A2_razao": a2, "A2_passa": None if a2 is None else bool(0.8 <= a2 <= 1.2),
                    "A3_jun_set_mm": a3["V2"], "A3_limite_mm": a3["limite"], "A3_passa": a3["V2_passaria"],
                    "A3_decisivo": a == 2024,
                    "A4_P_menos_Q_mm": None if a4 is None else a4["P_menos_Q"],
                    "A4_cobertura_q": None if a4 is None else a4["cobertura_q"],
                    "A4_passa": None if a4 is None else a4["passa"],
                    "P_ano_mm": rel["anual"][str(a)]["V2"], "mediana_grades_mm": rel["anual"][str(a)]["mediana_grades"]})
    return pd.DataFrame(lin)


def main() -> None:
    inicia_log("w04")
    rel = {"inicio": agora_local()}
    meta = cp.meta_p1()
    c, ordem, area, ot182 = cp.centroides_182()
    grade, im182 = cp.forcantes_182(ordem)
    redes = {"V2_P": le_rede("rede_item1_58585000.parquet"), "V2c_P": le_rede("rede_final_v2c_58585000.parquet")}
    rede_c2 = le_rede("rede_depois_c2_58585000.parquet")
    w01 = json.loads((CHUVA_V2C / "relatorio_w01_construcao.json").read_text(encoding="utf-8"))
    v04 = json.loads((CHUVA / "relatorio_v04_v1_v2.json").read_text(encoding="utf-8"))

    # 1. teste 3.7 por janela de QC
    piv_p1 = cp.telem_p1()
    p20 = cp.telem_2020()
    borda = piv_p1[(piv_p1.index >= cp.CORTE) & (piv_p1.index < cp.FIM_TEL_2020)].reindex(columns=list(p20.columns))
    piv20 = pd.concat([p20, borda]).sort_index()
    piv20 = piv20[~piv20.index.duplicated(keep="first")]
    a_piv = piv20[piv20.index < cp.CORTE]
    cols = sorted(set(a_piv.columns) | set(piv_p1.columns))
    piv_tudo = pd.concat([a_piv.reindex(columns=cols), piv_p1.reindex(columns=cols)])
    r37 = {}
    for rot, rede in redes.items():
        r37[rot] = {"janela_P1": t37(piv_p1, recorta(rede, cp.CONV_P1), meta),
                    "janela_2020": t37(piv20, recorta(rede, cp.CONV_2020), meta),
                    "periodo_inteiro_relato": t37(piv_tudo, rede, meta)}
        r37[rot]["passa"] = bool(r37[rot]["janela_P1"]["passa"] and r37[rot]["janela_2020"]["passa"])
    conf37 = {}
    for jan, chave in (("janela_P1", "janela_p1"), ("janela_2020", "janela_2020")):
        ref = v04[chave]["convencao_data"]
        meu = r37["V2_P"][jan]
        conf37[jan] = bool(meu["desloc_dias"] == ref["desloc_dias"] and meu["n_pares"] == ref["n_pares"]
                           and all(abs(meu["corr_mediana"][k] - ref["corr_mediana"][k]) < 1e-12 for k in ref["corr_mediana"]))
    rel["teste_3_7"] = {**r37, "conferencia_rede_etapa3_reproduz_v04": conf37}
    print("teste 3.7:", json.dumps(rel["teste_3_7"], indent=1, ensure_ascii=False))
    if not all(conf37.values()):
        grava_json(CHUVA_V2C / "relatorio_w04_relatos.json", rel)
        raise SystemExit("PARADA (critério 7.2): o 3.7 com a rede da etapa 3 não reproduz o relatorio_v04")

    # 2. teste do dia na rede final (e na da V2_P)
    with h5py.File(H5["V2c_P"], "r") as f:
        v1 = f["precipitation_v1"][:]
    with h5py.File(H5["V2_P"], "r") as f:
        v1_p = f["precipitation_v1"][:]
    rel["v1_v2c_p_igual_v1_v2_p_bit_a_bit"] = bool(v1.dtype == v1_p.dtype and v1.tobytes() == v1_p.tobytes())
    v1_df = pd.DataFrame(v1.astype(np.float64), index=grade, columns=ordem)
    tabs, pesos = {}, {}
    for rot, rede in redes.items():
        otto = dd.ottobacia_do_posto(meta, list(rede.columns), ot182, ordem, cp.EPSG)
        uni = sorted(set(otto.ottobacia))
        m = c2_lib.junta_testes(dd.testa(rede, dd.referencias(v1_df, uni), otto, ANOS_C2),
                                dd.testa(rede, dd.referencias(im182, uni), otto, ANOS_C2))
        m["nome"] = [str(meta.at[x, "nome"]) for x in m.codigo]
        tabs[rot] = m
        pesos[rot] = dd.pesos(rede, meta, c, area, cp.EPSG)
    ref_c2 = pd.read_csv(CHUVA_V2C / "c2_testes_58585000.csv", dtype={"codigo": str, "ottobacia": str})
    mine = pd.read_csv(io.StringIO(tabs["V2_P"].assign(contem=ref_c2.contem.to_numpy()).to_csv(index=False,
                                                                                              float_format="%.4f")),
                       dtype={"codigo": str, "ottobacia": str})
    rel["teste_dia_rede_v2p_reproduz_c2_testes"] = bool(ref_c2.equals(mine.reindex(columns=ref_c2.columns)))
    tabs["V2c_P"].to_csv(CHUVA_V2C / "teste_dia_rede_final_58585000.csv", index=False, float_format="%.4f")
    lin = []
    for rot in ("V2c_P", "V2_P"):
        w, wv = pesos[rot]
        for teste in ("v1", "im"):
            t = tabs[rot].rename(columns={f"classe_{teste}": "classe"})[["codigo", "ano", "classe"]]
            cont = c2_lib.contagem_classes(t, ANOS)
            pc = dd.peso_por_classe(w, wv, t, ANOS).set_index("ano")
            for a in ANOS:
                r = {"forcante": rot, "rede": "final (depois da C2 e da C3)" if rot == "V2c_P" else "etapa 3 (antes da C2)",
                     "teste": "V1" if teste == "v1" else "IMERG", "ano": a}
                for k in ("alinhado", "deslocado", "indefinido", "sem teste"):
                    r[f"n_{k}"] = int(cont.loc[a, k]) if a in cont.index else 0
                    r[f"peso_{k}"] = pc.at[a, f"peso_{k}"]
                lin.append(r)
    td = pd.DataFrame(lin)
    td.to_csv(CHUVA_V2C / "teste_dia_por_ano_58585000.csv", index=False, float_format="%.4f")
    rel["teste_dia_por_ano"] = td.to_dict(orient="records")
    print(td[["forcante", "teste", "ano", "n_alinhado", "n_deslocado", "n_indefinido", "n_sem teste", "peso_alinhado",
              "peso_deslocado", "peso_indefinido", "peso_sem teste"]].to_string(index=False))
    mf = tabs["V2c_P"]
    cols_f = ["codigo", "nome", "ano", "dias_conv", "n_k+0_v1", "r_k-1_v1", "r_k+0_v1", "r_k+1_v1", "classe_v1",
              "k_melhor_v1", "n_k+0_im", "r_k-1_im", "r_k+0_im", "r_k+1_im", "classe_im", "k_melhor_im"]
    fd = mf[((mf.classe_v1 == "deslocado") | (mf.classe_im == "deslocado")) & mf.ano.isin(list(ANOS))][cols_f].copy()
    for t in ("v1", "im"):
        fd[f"margem_{t}"] = (fd[[f"r_k-1_{t}", f"r_k+1_{t}"]].max(axis=1) - fd[f"r_k+0_{t}"]).round(4)
    rel["teste_dia_deslocados_rede_final"] = fd.round(4).to_dict(orient="records")
    mud = tabs["V2_P"].merge(mf, on=["codigo", "ano"], suffixes=("_v2p", "_v2c"))
    mud = mud[(mud.classe_v1_v2p != mud.classe_v1_v2c) | (mud.classe_im_v2p != mud.classe_im_v2c)]
    rel["teste_dia_classes_que_mudaram"] = mud[["codigo", "ano", "classe_v1_v2p", "classe_v1_v2c", "classe_im_v2p",
                                                "classe_im_v2c"]].to_dict(orient="records")
    print("deslocados na rede final (em algum dos dois testes):\n", fd.round(3).to_string(index=False))
    print("classes que mudaram da rede da V2_P para a final:", rel["teste_dia_classes_que_mudaram"])

    # 3. sustentação (emenda das 03:28)
    sus = []
    for rot in ("V2c_P", "V2_P"):
        w, _ = pesos[rot]
        nv, ni = nao_alinhado(w, tabs[rot], "v1", ANOS), nao_alinhado(w, tabs[rot], "im", ANOS)
        for a in ANOS:
            sus.append({"forcante": rot, "ano": a, "periodo": "com vazao" if a >= 2021 else "lead-in (so relato)",
                        "nao_alinhado_v1": round(nv[a], 4), "nao_alinhado_imerg_so_relato": round(ni[a], 4),
                        "nao_alinhado_v1_sem_arredondar": nv[a], "limite": LIMITE_SUSTENTACAO,
                        "passa_do_limite": bool(nv[a] > LIMITE_SUSTENTACAO)})
    sus = pd.DataFrame(sus)
    sus.to_csv(CHUVA_V2C / "sustentacao_por_ano_58585000.csv", index=False, encoding="utf-8")
    pa = td[(td.forcante == "V2c_P") & (td.teste == "V1")].set_index("ano").peso_alinhado
    rel["sustentacao_confere_com_peso_alinhado"] = bool(np.allclose(
        1 - pa.reindex(list(ANOS)).to_numpy(), sus[sus.forcante == "V2c_P"].nao_alinhado_v1_sem_arredondar.to_numpy(),
        atol=2e-4))
    rel["sustentacao"] = sus.drop(columns="nao_alinhado_v1_sem_arredondar").to_dict(orient="records")
    rel["sustentacao_anos_acima_do_limite"] = {r: sus[(sus.forcante == r) & sus.passa_do_limite].ano.tolist()
                                               for r in ("V2c_P", "V2_P")}
    print("sustentação:\n", sus.drop(columns="nao_alinhado_v1_sem_arredondar").to_string(index=False))

    # 4. fração do volume por padrão por ano (a conta do v04), lado a lado
    fv = pd.concat([pd.read_csv(CHUVA_V2C / "fracao_volume_por_ano_v2c_58585000.csv").assign(forcante="V2c_P"),
                    pd.read_csv(CHUVA / "fracao_volume_por_ano_58585000.csv").assign(forcante="V2_P")], ignore_index=True)
    fv = fv[["forcante"] + [x for x in fv.columns if x != "forcante"]]
    fv.to_csv(CHUVA_V2C / "frac_padrao_lado_a_lado_58585000.csv", index=False)
    rel["frac_padrao_por_ano"] = fv.to_dict(orient="records")
    rel["frac_volume_periodo"] = {"V2c_P": w01["v2"]["frac_volume"], "V2_P": v04["v2"]["frac_volume"]}

    # 5. maior hora por ano e horas acima de 100 mm/h
    mh, ac = [], []
    for rot in ("V2c_P", "V2_P"):
        a, b = horas(le_h5(H5[rot]), redes[rot], meta, c, rot)
        mh += a
        ac += b
    mh, ac = pd.DataFrame(mh), pd.DataFrame(ac)
    mh.to_csv(CHUVA_V2C / "maior_hora_por_ano_58585000.csv", index=False, encoding="utf-8")
    ac.to_csv(CHUVA_V2C / "horas_acima_100_58585000.csv", index=False, encoding="utf-8")
    rel["maior_hora_por_ano"] = mh.to_dict(orient="records")
    rel["horas_acima_100"] = ac.to_dict(orient="records")
    rel["horas_acima_100_contagem"] = ac.groupby("forcante").size().to_dict() if len(ac) else {}
    print("maior hora por ano:\n", mh[["forcante", "ano", "mm_h", "hora_utc", "dia_conv", "ottobacia", "padrao",
                                       "postos"]].to_string(index=False))
    print("horas acima de 100 mm/h:\n", ac.to_string(index=False) if len(ac) else "nenhuma")

    # 6. A1 a A4 lado a lado, C3 contra o Fable e falhas
    acc = {"V2c_P": json.loads((CHUVA_V2C / "relatorio_w03_aceitacao_v2c.json").read_text(encoding="utf-8")),
           "V2_P": json.loads((CHUVA / "relatorio_v06_aceitacao.json").read_text(encoding="utf-8"))}
    lado = pd.concat([tabela_aceitacao(acc[k], k) for k in ("V2c_P", "V2_P")], ignore_index=True)
    lado = lado.drop(columns="A1_meses_avaliados_no_ano")
    lado.to_csv(CHUVA_V2C / "aceitacao_lado_a_lado_58585000.csv", index=False, encoding="utf-8")
    rel["aceitacao_lado_a_lado"] = lado.to_dict(orient="records")
    rel["veredito_2021_2025"] = {k: v["veredito_2021_2025"]["V2"] for k, v in acc.items()}
    c3 = pd.read_csv(CHUVA_V2C / "c3_candidatos_58585000.csv", dtype={"codigo": str})
    sai = c3[c3.sai]
    minha = {(r.codigo, float(r.valor_mm)) for r in sai[sai.ano.between(2021, 2025)].itertuples()}
    fable = {(cod, v) for cod, _, v in FABLE}
    rel["c3_contra_fable"] = {"minha_2021_2025": sorted(minha), "fable": sorted(fable), "iguais": minha == fable,
                              "so_na_minha": sorted(minha - fable), "so_no_fable": sorted(fable - minha),
                              "candidatos_2021_2025": int(c3.ano.between(2021, 2025).sum()),
                              "candidatos_fable_2021_2025": 31, "candidatos_2020": int((c3.ano == 2020).sum())}
    print("C3 contra o Fable:", rel["c3_contra_fable"])
    fl = []
    b = acc["V2c_P"]["testes"]["V2"]["decisivo_2021_2025"]
    for k, v in b["A1_fora"].items():
        fl.append({"teste": "A1", "quando": k, "valor": v, "limite": "0,5 a 2,0"})
    for k, v in b["A2_fora"].items():
        fl.append({"teste": "A2", "quando": k, "valor": v, "limite": "0,8 a 1,2"})
    for k, v in b["A3"].items():
        if not v["passa"]:
            fl.append({"teste": "A3", "quando": k, "valor": v["total"], "limite": v["limite"]})
    for k, v in b["A4"].items():
        if v["passa"] is False:
            fl.append({"teste": "A4", "quando": k, "valor": v["P_menos_Q"], "limite": "750 a 1.300"})
    for jan in ("janela_P1", "janela_2020"):
        if not r37["V2c_P"][jan]["passa"]:
            fl.append({"teste": "3.7", "quando": jan, "valor": r37["V2c_P"][jan]["desloc_dias"], "limite": "0"})
    for r in rel["teste_dia_deslocados_rede_final"]:
        fl.append({"teste": "teste do dia", "quando": f"{r['codigo']} {r['nome']} {r['ano']}",
                   "valor": f"V1: {r['classe_v1']} (r-1 {r['r_k-1_v1']}, r0 {r['r_k+0_v1']}, r+1 {r['r_k+1_v1']}); "
                            f"IMERG: {r['classe_im']} (r-1 {r['r_k-1_im']}, r0 {r['r_k+0_im']}, r+1 {r['r_k+1_im']})",
                   "limite": "deslocado: lado menos 0 >= 0,10 e melhor >= 0,30",
                   "margem": f"V1 {r['margem_v1']}; IMERG {r['margem_im']}"})
    pd.DataFrame(fl, columns=["teste", "quando", "valor", "limite", "margem"]).to_csv(
        CHUVA_V2C / "falhas_v2c_58585000.csv", index=False, encoding="utf-8")
    rel["falhas_v2c_p"] = fl
    print("FALHAS DA V2c_P:\n", pd.DataFrame(fl).to_string(index=False) if fl else "nenhuma")
    rel["fim"] = agora_local()
    grava_json(CHUVA_V2C / "relatorio_w04_relatos.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
