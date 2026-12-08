"""Etapa 2 do Preto, f01b (mudanca das 03:08 do CRITERIOS_ETAPA2.md): extrai de novo o t2m do ERA5-Land das 245 pecas do
P1, de jan/2020 a dez/2025, pelo centroide (escala 11.132 m), com uma pilha por projecao em cada mes
(forcantes_proj.py), em forcantes/brutos/p1_245/t2m_centroide_por_projecao/; e varre, mes a mes de 2020 a 2025, as
projecoes das imagens do IMERG (so metadados), para a condicao (2) da mudanca. Nada e exportado para o Drive.
Saida: forcantes/relatorio_f01b_t2m_por_projecao_245.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forcantes_lib as fl  # noqa: E402
import forcantes_proj as fp  # noqa: E402

import calendar  # noqa: E402
import json  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
DEST = fl.BRUTOS / "p1_245" / "t2m_centroide_por_projecao"
MESES = fl.meses_entre(2020, 2025)


def log(msg):
    print(msg, flush=True)


def main():
    rel = {"inicio": fl.agora(), "meses": len(MESES), "gpkg": str(fl.GPKG_PRETO), "gpkg_sha256": fl.el.sha256(fl.GPKG_PRETO),
           "criterios_sha256": fl.el.sha256(fl.FORC / "CRITERIOS_ETAPA2.md")}
    fl.ee_init()
    fc_cen, n = fl.fc_p1(fl.GPKG_PRETO, centroide=True)
    rel["n_ottobacias"] = n
    n_img = fp.extrai_meses_por_projecao(fl.ERA5, fc_cen, fl.ESCALA_NATIVA, MESES, DEST, workers=4, log=log)
    esperado = {f"{a}-{m:02d}": 24 * calendar.monthrange(a, m)[1] for a, m in MESES}
    proj = {}
    for a, m in MESES:
        meta = json.loads((DEST / f"{a}-{m:02d}.json").read_text(encoding="utf-8"))
        proj[f"{a}-{m:02d}"] = meta["n_projecoes"]
    rel["t2m"] = {"imagens": int(sum(n_img.values())), "esperadas": int(sum(esperado.values())),
                  "meses_com_falta": {k: esperado[k] - v for k, v in n_img.items() if v != esperado[k]},
                  "meses_com_mais_de_uma_projecao": {k: v for k, v in proj.items() if v > 1}}
    log(f"t2m: {rel['t2m']}")
    log("== varredura das projecoes do IMERG")
    vi = fp.varre_projecoes(fl.IMERG, MESES, workers=4)
    rel["imerg_projecoes"] = {"meses_com_mais_de_uma_projecao": {k: v for k, v in vi.items() if len(v) > 1},
                              "projecoes_distintas_no_periodo": sorted({p for v in vi.values() for p in v}),
                              "meses_varridos": len(vi)}
    rel["imerg_uma_projecao_por_mes"] = bool(not rel["imerg_projecoes"]["meses_com_mais_de_uma_projecao"])
    log(f"IMERG: uma projecao por mes: {rel['imerg_uma_projecao_por_mes']}; distintas: {rel['imerg_projecoes']['projecoes_distintas_no_periodo']}")
    rel["fim"] = fl.agora()
    fl.grava_json(fl.FORC / "relatorio_f01b_t2m_por_projecao_245.json", rel)


if __name__ == "__main__":
    main()
