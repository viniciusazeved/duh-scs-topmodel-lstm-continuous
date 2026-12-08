"""Etapa 2 do Preto, f03: extrai no GEE, para as 182 unidades (estaticos/ottobacias_58585000.gpkg, pelo build_fc do
P1), de jan/2020 a dez/2025, as tres rotas do metodo do P1 conferido nas 245 pecas (portoes G1 e G2 do f02):
- t2m do ERA5-Land pelo centroide (escala 11.132 m);
- IMERG V07 pelo poligono simplificado a 1.000 m e pelo centroide (reserva), escala 11.132 m.
Forma da extracao: uma pilha por projecao em cada mes (forcantes_proj.py; mudanca das 03:08 do CRITERIOS_ETAPA2.md).
So roda se o relatorio_f02_portoes_245_r2.json disser que os portoes passaram e se o relatorio_f01b disser que o IMERG
tem uma projecao so em cada mes. Um parquet e um json por mes em forcantes/brutos/u182/<rota>/. Nada e exportado para
o Drive. Saida: forcantes/relatorio_f03_extracao_182.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forcantes_lib as fl  # noqa: E402
import forcantes_proj as fp  # noqa: E402

import calendar  # noqa: E402
import json  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
DEST = fl.BRUTOS / "u182"
MESES = fl.meses_entre(2020, 2025)


def log(msg):
    print(msg, flush=True)


def main():
    r2 = json.loads((fl.FORC / "relatorio_f02_portoes_245_r2.json").read_text(encoding="utf-8"))
    r1b = json.loads((fl.FORC / "relatorio_f01b_t2m_por_projecao_245.json").read_text(encoding="utf-8"))
    if not r2.get("passa_portoes"):
        raise SystemExit("portoes G1 e G2 nao passaram (relatorio_f02_portoes_245_r2); nada extraido para as 182")
    if not r1b.get("imerg_uma_projecao_por_mes"):
        raise SystemExit("IMERG com mais de uma projecao num mes (relatorio_f01b): refazer o IMERG das 245 antes")
    rel = {"inicio": fl.agora(), "meses": len(MESES), "gpkg": str(fl.GPKG_UNIDADES),
           "gpkg_sha256": fl.el.sha256(fl.GPKG_UNIDADES), "forma": "uma pilha por projecao (forcantes_proj.py)",
           "portoes_f02_r2": {"G1": r2["G1"]["via"], "G2": r2["G2"]["passa"]}}
    fl.ee_init()
    fc_cen, n = fl.fc_p1(fl.GPKG_UNIDADES, centroide=True)
    fc_pol, _ = fl.fc_p1(fl.GPKG_UNIDADES, centroide=False)
    rel["n_unidades"] = n
    rotas = {
        "t2m_centroide": (fl.ERA5, fc_cen, fl.ESCALA_NATIVA, 24),
        "imerg_area_poligono_1000": (fl.IMERG, fc_pol, fl.ESCALA_AREA, 48),
        "imerg_centroide": (fl.IMERG, fc_cen, fl.ESCALA_NATIVA, 48),
    }
    for nome, (prod, fc, esc, por_dia) in rotas.items():
        log(f"== {nome}")
        n_img = fp.extrai_meses_por_projecao(prod, fc, esc, MESES, DEST / nome, workers=4, log=log)
        esperado = {f"{a}-{m:02d}": por_dia * calendar.monthrange(a, m)[1] for a, m in MESES}
        faltas = {k: esperado[k] - v for k, v in n_img.items() if v != esperado[k]}
        status, proj = {}, {}
        for a, m in MESES:
            meta = json.loads((DEST / nome / f"{a}-{m:02d}.json").read_text(encoding="utf-8"))
            proj[f"{a}-{m:02d}"] = meta["n_projecoes"]
            for im in meta.get("imagens", []):
                status[str(im["status"])] = status.get(str(im["status"]), 0) + 1
        rel[nome] = {"imagens": int(sum(n_img.values())), "esperadas": int(sum(esperado.values())),
                     "meses_com_falta": faltas, "status": status,
                     "meses_com_mais_de_uma_projecao": {k: v for k, v in proj.items() if v > 1}}
        log(f"   {nome}: {rel[nome]}")
    rel["fim"] = fl.agora()
    fl.grava_json(fl.FORC / "relatorio_f03_extracao_182.json", rel)


if __name__ == "__main__":
    main()
