"""Passo 4: aplica os CRITERIOS por ano e bacia e grava saida/portao_resultado_por_ano.csv e saida/portao_veredito.json.

(a) vem de saida/escala_veredito_anual.csv (JG); Buri não tem referência admissível (regra 2.1.8), então nenhum ano tem
veredito de escala (2.1.6). (b) vem de saida/chuva_contagem_anual.csv. Ano utilizável (2.4.4): aceito em (a) e com a
ANA bastando (com ou sem perda) em (b). Veredito (2.4.1 a 2.4.3) com o mínimo de 7 anos civis completos de 2017 a 2025.
"""

from __future__ import annotations

import json

import pandas as pd

from comum import SAIDA, configura_log, log

MIN_ANOS = 7


def main() -> None:
    configura_log("s08_resultado")
    va = pd.read_csv(SAIDA / "escala_veredito_anual.csv")
    vb = pd.read_csv(SAIDA / "chuva_contagem_anual.csv")
    linhas = []
    for bacia in ("JG", "BURI"):
        for y in range(2016, 2026):
            b = vb[(vb.bacia == bacia) & (vb.ano == y)].iloc[0]
            if bacia == "JG":
                a = va[va.ano == y].iloc[0]
                ver_a = a.veredito
                ok_a = ver_a.startswith("aceito")
            else:
                ver_a = "sem veredito: nenhuma referência admissível pela regra 2.1.8 (2.1.6)"
                ok_a = False
            ok_b = b.veredito_b in ("ANA basta", "ANA basta com perda")
            linhas.append({"bacia": bacia, "ano": y, "criterio_a": ver_a, "criterio_b": b.veredito_b,
                           "chuva_mediana_validos": b.mediana_validos, "chuva_minimo_validos": b.minimo_validos,
                           "chuva_mediana_dentro": b.mediana_dentro, "frac_dias_3_ou_mais": b.frac_dias_3_ou_mais,
                           "utilizavel": bool(ok_a and ok_b)})
    tab = pd.DataFrame(linhas)
    tab.to_csv(SAIDA / "portao_resultado_por_ano.csv", index=False)
    res = {}
    for bacia, g in tab.groupby("bacia"):
        uteis = g[(g.ano >= 2017) & g.utilizavel].ano.tolist()
        cortes = g[~g.utilizavel].ano.tolist()
        so_limpo = all(g.criterio_a.str.startswith("aceito (2.1.10)") & (g.criterio_b == "ANA basta"))
        if len(uteis) < MIN_ANOS:
            ver = "não passa"
        elif so_limpo and not cortes:
            ver = "passa"
        else:
            ver = "passa com condições"
        res[bacia] = {"veredito": ver, "anos_uteis_2017_2025": uteis, "n_anos_uteis": len(uteis),
                      "anos_cortados": cortes}
    (SAIDA / "portao_veredito.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 260)
    log.info("resultado por ano:\n%s", tab.to_string(index=False))
    log.info("veredito: %s", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
