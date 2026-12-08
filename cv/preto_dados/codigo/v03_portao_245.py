"""Etapa 3 do Preto, passo v03: portão de reprodução nas 245 peças do P1 (critério 4.1), antes de aplicar às 182.

A `chuva_lib.py` (cópia byte a byte da JG), com as entradas do P1 (cópias da tese, critério 2.2: telemetria de
2021-01-01 00:00 a 2026-01-01 00:00 UTC, convencionais de 2020-12-01 a 2026-01-07, ottobacias e IMERG do P1), tem de
reproduzir a precipitação dos h5 V1 e V2 da tese (diferença máxima de até 1e-4 mm/h nos três splits, mesmo padrão de
NaN), as mesmas marcações do QC e os mesmos postos fora pela R4; a C1 não pode tirar série. É a corrida do v03 da JG
(origem/jg_v03_reproduz_preto.py), refeita aqui com o código copiado.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B v03_portao_245.py
Saída: ../chuva/relatorio_v03_portao_245.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import chuva_lib as cl  # noqa: E402
import chuva_preto as cp  # noqa: E402
from chuva_comum import CHUVA, agora_local, grava_json, inicia_log, sha256  # noqa: E402


def main() -> None:
    inicia_log("v03")
    rel = {"inicio": agora_local(), "chuva_lib_sha256": sha256(Path(cl.__file__)),
           "criterios_sha256_arquivo_atual": sha256(CHUVA / "CRITERIOS_ETAPA3.md")}
    meta = cp.meta_p1()
    c, ordem, _ = cp.centroides_245()
    grade = cp.grade_p1()
    jp = cp.janela_p1(meta)
    piv, mask, tab, res = jp["piv"], jp["mask"], jp["tab"], jp["res"]
    print(f"P1: {len(ordem)} ottobacias, {piv.shape[1]} telemétricos, {piv.shape[0]} horas, {jp['conv'].shape[1]} convencionais")
    rel["c1"] = {"teste": jp["c1"].round(3).to_dict(orient="records"),
                 "series_retiradas": jp["c1"][jp["c1"].sai].codigo.tolist()}
    print("C1 na janela P1:", rel["c1"]["series_retiradas"])
    rel["lacunas_no_indice_telemetrico"] = int(len(pd.date_range(piv.index.min(), piv.index.max(), freq="h")
                                                   .difference(piv.index)))
    px, py = cl.xy(meta, list(piv.columns), cp.EPSG)
    v1, info_v1 = cl.idw(piv, px.to_numpy(), py.to_numpy(), c, ordem, mascara=mask, sem_posto_nan=True)
    idx = cl.indice_completo(piv.index, *grade.values())
    v1c = v1.reindex(idx)
    conv_o, n_conv = cl.convencional_ottobacias(c, jp["conv"], meta, cp.EPSG)
    v2, info_v2, padrao = cl.constroi_v2(v1c, conv_o, cp.imerg_p1_245(ordem))

    tab_t = pd.read_csv(cp.SAIDA_TESE / "marcacoes_qc.csv", dtype={"codigo": str})
    tab_t["codigo"] = tab_t.codigo.str.zfill(8)
    res_t = json.loads((cp.SAIDA_TESE / "resumo_construcao.json").read_text(encoding="utf-8"))
    comp = {}
    for nome, serie, arq in (("V1", v1c, "dataset_58585000_telemqc_v1.h5"), ("V2", v2, "dataset_58585000_telemqc.h5")):
        comp[nome] = {}
        with h5py.File(cp.SAIDA_TESE / arq, "r") as f:
            for s in cp.SPLITS:
                ref = f[f"{s}/precipitation"][:].astype(np.float64)
                rec = serie.reindex(index=grade[s]).to_numpy(np.float32).astype(np.float64)
                dif = np.abs(rec - ref)
                comp[nome][s] = {"forma": list(ref.shape), "nan_ref": int(np.isnan(ref).sum()),
                                 "nan_rec": int(np.isnan(rec).sum()),
                                 "max_abs_dif": float(np.nanmax(dif)) if np.isfinite(dif).any() else None,
                                 "nan_divergentes": int((np.isnan(rec) != np.isnan(ref)).sum())}
        comp[nome]["passa"] = all(v["max_abs_dif"] is not None and v["max_abs_dif"] <= 1e-4 and v["nan_divergentes"] == 0
                                  for k, v in comp[nome].items() if k in cp.SPLITS)
    chave = ["codigo", "periodo", "regra"]
    a = set(map(tuple, tab[chave].astype(str).to_numpy()))
    b = set(map(tuple, tab_t[chave].astype(str).to_numpy()))
    comp["marcacoes"] = {"reconstruida": tab.groupby("regra").size().to_dict(),
                         "tese": tab_t.groupby("regra").size().to_dict(), "so_na_reconstrucao": sorted(a - b)[:20],
                         "so_na_tese": sorted(b - a)[:20], "iguais": a == b,
                         "fora_r4_reconstruida": res["postos_fora_r4"], "fora_r4_tese": res_t["qc"]["postos_fora_r4"]}
    comp["convencao"] = {"reconstruida": res["convencao_data"], "tese": res_t["qc"]["convencao_data"]}
    comp["info_v1"] = {"reconstruida": info_v1, "tese": res_t["v1"]}
    comp["info_v2"] = {"reconstruida": {k: info_v2[k] for k in ("dias_otto_conv_nan", "frac_volume", "fator_percentis_vol",
                                                                 "horas_otto_acima_100", "max_mm_h", "dias_sem_posto")},
                       "tese": res_t["v2"]}
    passa = (comp["V1"]["passa"] and comp["V2"]["passa"] and comp["marcacoes"]["iguais"]
             and sorted(res["postos_fora_r4"]) == sorted(res_t["qc"]["postos_fora_r4"]) and not rel["c1"]["series_retiradas"]
             and res["convencao_data"]["desloc_dias"] == 0)
    rel["comparacao"] = comp
    rel["portao_4_1"] = "passa" if passa else "NÃO PASSA"
    print(json.dumps({k: comp[k] for k in ("V1", "V2")}, indent=1))
    print("marcações:", comp["marcacoes"]["reconstruida"], "| tese:", comp["marcacoes"]["tese"], "| iguais:",
          comp["marcacoes"]["iguais"])
    print("R4:", res["postos_fora_r4"], res_t["qc"]["postos_fora_r4"])
    print("PORTÃO 4.1:", rel["portao_4_1"])
    rel["fim"] = agora_local()
    grava_json(CHUVA / "relatorio_v03_portao_245.json", rel)
    print("ok", rel["fim"])


if __name__ == "__main__":
    main()
