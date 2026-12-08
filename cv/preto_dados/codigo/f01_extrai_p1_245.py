"""Etapa 2 do Preto, f01: extrai no GEE, para as 245 pecas do P1 (ottobacias_tc.gpkg, pelo build_fc do P1), de
jan/2020 a dez/2025, as tres rotas do metodo do P1 (a forma do f03 da JG, copia em origem/jg_f03_extrai_jg.py):
- t2m do ERA5-Land pelo centroide (escala 11.132 m);
- IMERG V07 pelo poligono simplificado a 1.000 m e pelo centroide (reserva), escala 11.132 m.
Um parquet por mes em forcantes/brutos/p1_245/<rota>/, com um json do mes (cada imagem, versao e status).
Serve aos portoes G1 a G3 e ao informativo I1 do CRITERIOS_ETAPA2.md (f02). Nada e exportado para o Drive.
Saida: forcantes/relatorio_f01_extracao_p1_245.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forcantes_lib as fl  # noqa: E402

import calendar  # noqa: E402
import json  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
DEST = fl.BRUTOS / "p1_245"
MESES = fl.meses_entre(2020, 2025)


def log(msg):
    print(msg, flush=True)


def main():
    rel = {"inicio": fl.agora(), "meses": len(MESES), "gpkg": str(fl.GPKG_PRETO), "gpkg_sha256": fl.el.sha256(fl.GPKG_PRETO)}
    fl.ee_init()
    fc_cen, n = fl.fc_p1(fl.GPKG_PRETO, centroide=True)
    fc_pol, _ = fl.fc_p1(fl.GPKG_PRETO, centroide=False)
    rel["n_ottobacias"] = n
    rotas = {
        "t2m_centroide": (fl.ERA5, fc_cen, fl.ESCALA_NATIVA, 24),
        "imerg_area_poligono_1000": (fl.IMERG, fc_pol, fl.ESCALA_AREA, 48),
        "imerg_centroide": (fl.IMERG, fc_cen, fl.ESCALA_NATIVA, 48),
    }
    for nome, (prod, fc, esc, por_dia) in rotas.items():
        log(f"== {nome}")
        n_img = fl.extrai_meses(prod, fc, esc, MESES, DEST / nome, workers=4, log=log)
        esperado = {f"{a}-{m:02d}": por_dia * calendar.monthrange(a, m)[1] for a, m in MESES}
        faltas = {k: esperado[k] - v for k, v in n_img.items() if v != esperado[k]}
        status = {}
        for a, m in MESES:
            meta = json.loads((DEST / nome / f"{a}-{m:02d}.json").read_text(encoding="utf-8"))
            for im in meta.get("imagens", []):
                status[str(im["status"])] = status.get(str(im["status"]), 0) + 1
        rel[nome] = {"imagens": int(sum(n_img.values())), "esperadas": int(sum(esperado.values())),
                     "meses_com_falta": faltas, "status": status}
        log(f"   {nome}: {rel[nome]}")
    rel["fim"] = fl.agora()
    fl.grava_json(fl.FORC / "relatorio_f01_extracao_p1_245.json", rel)


if __name__ == "__main__":
    main()
