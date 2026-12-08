"""Passo 2b: tabelas dos dados convencionais das estações fluviométricas (curvas, medições, perfis, séries).

Lê dados/fluvio_convencional/*.jsonl.gz e grava:
  saida/curvas_descarga.csv      todas as curvas de descarga (coeficientes, faixa de cota, validade, alteração)
  saida/medicoes_descarga.csv    medições de descarga (resumo de descarga), com geometria
  saida/perfis_transversais.csv  número de pontos e datas dos perfis transversais
  dados/derivados/convencional_diario.parquet   cotas e vazões convencionais diárias (consistido prevalece)
  saida/fluvio_convencional_resumo.csv          itens por estação, endpoint e ano
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from comum import DADOS, EP_COTAS, EP_CURVA, EP_PERFIL, EP_RESUMO, EP_VAZAO, SAIDA, configura_log, itens, le_bruto, log


def num(x):
    try:
        return float(str(x).replace(",", "."))
    except (TypeError, ValueError):
        return np.nan


def main() -> None:
    configura_log("s05b_fluvio_tabelas")
    curvas, meds, perfis, diario, resumo = [], [], [], [], []
    for arq in sorted((DADOS / "fluvio_convencional").glob("*.jsonl.gz")):
        cod = arq.name[:8]
        for r in le_bruto(arq):
            it = itens(r["payload"]) if r["situacao"] == "ok" else []
            ano = r["params"]["Data Inicial (yyyy-MM-dd)"][:4]
            resumo.append({"codigo": cod, "endpoint": r["endpoint"], "ano": int(ano), "situacao": r["situacao"][:40],
                           "itens": len(it)})
            for x in it:
                if r["endpoint"] == EP_CURVA:
                    curvas.append({"codigo": cod, **{k: x.get(k) for k in (
                        "Numero_Curva", "Tipo_Curva", "Tipo_Equacao", "Coef_a", "Coef_h0", "Coef_n", "Coefa_0",
                        "Coefa_1", "Coefa_2", "Coefa_3", "Cota_Minima", "Cota_Maxima", "Periodo_Validade_Inicio",
                        "Periodo_Validade_Fim", "Nivel_Consistencia", "Data_Ultima_Alteracao", "Tabela_Passo_Cota")}})
                elif r["endpoint"] == EP_RESUMO:
                    meds.append({"codigo": cod, "data_hora": x.get("Data_Hora_Dado"), "cota_cm": num(x.get("Cota (cm)")),
                                 "vazao_m3s": num(x.get("Vazao (m3/s)")), "area_m2": num(x.get("Area_Molhada (m2)")),
                                 "largura_m": num(x.get("Largura (m)")), "prof_m": num(x.get("Profundidade (m)")),
                                 "vel_ms": num(x.get("Vel_Media (m/s)")), "nivel": x.get("Nivel_Consistencia"),
                                 "alteracao": x.get("Data_Ultima_Alteracao")})
                elif r["endpoint"] == EP_PERFIL:
                    perfis.append({"codigo": cod, "data": x.get("Data_Hora_Dado") or x.get("Data_Medicao"),
                                   "chaves": ",".join(sorted(x.keys()))[:300], "n_campos": len(x)})
                elif r["endpoint"] in (EP_COTAS, EP_VAZAO):
                    var = "Cota" if r["endpoint"] == EP_COTAS else "Vazao"
                    base = pd.Timestamp(str(x.get("Data_Hora_Dado"))[:10])
                    for k, v in x.items():
                        m = re.fullmatch(rf"{var}_(\d\d)", k)
                        if not m or v is None:
                            continue
                        dia = int(m.group(1))
                        if dia > base.days_in_month:
                            continue
                        diario.append({"codigo": cod, "var": var.lower(), "data": base.replace(day=dia),
                                       "valor": num(v), "nivel": x.get("Nivel_Consistencia"),
                                       "status": x.get(f"{var}_{dia:02d}_Status")})
    pd.DataFrame(resumo).groupby(["codigo", "endpoint"]).agg(
        anos=("ano", lambda a: f"{min(a)}-{max(a)}"), chamadas=("itens", "size"), itens=("itens", "sum"),
        anos_com_itens=("itens", lambda s: (s > 0).sum())).reset_index().to_csv(
        SAIDA / "fluvio_convencional_resumo.csv", index=False)
    cv = pd.DataFrame(curvas).drop_duplicates()
    cv.to_csv(SAIDA / "curvas_descarga.csv", index=False)
    md = pd.DataFrame(meds).drop_duplicates()
    md.to_csv(SAIDA / "medicoes_descarga.csv", index=False)
    pd.DataFrame(perfis).drop_duplicates().to_csv(SAIDA / "perfis_transversais.csv", index=False)
    dd = pd.DataFrame(diario)
    if not dd.empty:
        dd = dd.sort_values(["codigo", "var", "data", "nivel"]).drop_duplicates(["codigo", "var", "data"], keep="last")
        dd.to_parquet(DADOS / "derivados" / "convencional_diario.parquet", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    log.info("resumo:\n%s", pd.read_csv(SAIDA / "fluvio_convencional_resumo.csv").to_string(index=False))
    log.info("curvas:\n%s", cv.sort_values(["codigo", "Periodo_Validade_Inicio"]).to_string(index=False))
    if not md.empty:
        md["ano"] = md.data_hora.str[:4]
        log.info("medições por estação e ano:\n%s", md.groupby(["codigo", "ano"]).size().unstack(fill_value=0).to_string())
    if not dd.empty:
        dd["ano"] = dd.data.dt.year
        log.info("dias com dado convencional:\n%s",
                 dd[dd.valor.notna()].groupby(["codigo", "var", "ano"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
