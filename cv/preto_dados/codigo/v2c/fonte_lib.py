"""Casamento dos itens 3.2 e 3.3 do degrau 1 da JG (jg_dados/codigo/degrau1/deg1_lib.py), copiado sem edição pelo
c00_copia.py (critério 1.4 de ../../chuva_v2c/CRITERIOS_V2C_P.md): o texto da função e das constantes saiu do arquivo
de origem pelo ast, e o AST foi conferido igual.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

SUFIXOS_MESMO_POSTO = ("R", "M", "T")
RAIO_REPETE_M = 200.0
CONFLITO_KM = 5.0


def casamento(u: gpd.GeoDataFrame, gi: gpd.GeoDataFrame, rede_ana: set[str]) -> pd.DataFrame:
    """Classifica cada posto do universo (critério 3): repete (prefixo exato, prefixo com sufixo R/M/T, ou a até 200 m),
    conflito de localização (prefixo casado a mais de 5 km) ou novo. `rede_ana`: códigos da rede convencional da ANA
    depois da C1 (as séries que a V2 da etapa 3 usa)."""
    linhas = []
    for _, p in u.iterrows():
        d = gi.geometry.distance(p.geometry)
        exato = gi.index[gi.adic == p.prefixo]
        sufixo = gi.index[gi.adic.isin([p.prefixo + s for s in SUFIXOS_MESMO_POSTO])]
        perto = gi.index[d <= RAIO_REPETE_M]
        cas = []
        for tipo, idx in (("prefixo_exato", exato), ("prefixo_sufixo", sufixo), ("ate_200m", perto)):
            for i in idx:
                cas.append({"codigo": gi.at[i, "codigo"], "tipo": tipo, "dist_m": float(d[i]),
                            "nome_ana": gi.at[i, "Estacao_Nome"], "adic": gi.at[i, "adic"],
                            "operadora": gi.at[i, "Operadora_Sigla"], "na_rede": gi.at[i, "codigo"] in rede_ana})
        # um código casado por mais de uma via fica com a de maior prioridade (exato, sufixo, 200 m)
        vistos, cas_u = set(), []
        for c in cas:
            if c["codigo"] not in vistos:
                vistos.add(c["codigo"])
                cas_u.append(c)
        conflito = [c for c in cas_u if c["tipo"] != "ate_200m" and c["dist_m"] > CONFLITO_KM * 1000]
        if conflito:
            classe = "conflito_de_localizacao"
        elif cas_u:
            classe = "repete"
        else:
            classe = "novo"
        na_rede = [c for c in cas_u if c["na_rede"]]
        coluna = None
        if classe == "repete":
            # coluna da ANA que recebe a continuação: exato, depois sufixo, depois o mais próximo a até 200 m
            ordem = {"prefixo_exato": 0, "prefixo_sufixo": 1, "ate_200m": 2}
            na_rede_ord = sorted(na_rede, key=lambda c: (ordem[c["tipo"]], c["dist_m"]))
            coluna = na_rede_ord[0]["codigo"] if na_rede_ord else f"SIBH_{p.prefixo}"
        elif classe == "novo":
            coluna = f"SIBH_{p.prefixo}"
        linhas.append({
            "sibh_id": int(p.id), "prefixo": p.prefixo, "nome": p["station.name"], "intervalo_min": p.measurement_gap,
            "fonte": p.data_source, "status": p.operation_status, "ini_operacao": p.date_start_operation,
            "fim_operacao": p.date_end_operation, "criado": str(p.created_at)[:10],
            "ultima_medicao_meta": str(p.date_last_measurement)[:19], "lat": float(p.lat), "lon": float(p.lon),
            "dist_km": round(float(p.dist_km), 3), "dentro": bool(p.dentro), "classe": classe, "coluna": coluna,
            "casados": ";".join(f"{c['codigo']}({c['tipo']},{c['dist_m']:.0f} m{',rede' if c['na_rede'] else ''})"
                                for c in cas_u),
            "casados_na_rede": ";".join(c["codigo"] for c in na_rede),
            "d_ana_mais_prox_m": round(float(d.min()), 0), "ana_mais_prox": gi.at[d.idxmin(), "codigo"],
        })
    return pd.DataFrame(linhas)
