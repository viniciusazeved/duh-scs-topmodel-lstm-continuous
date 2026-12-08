"""Etapa 2, f03: extrai no GEE, para as 137 ottobacias da JG, de jan/2016 a dez/2025, pelo metodo do P1 conferido
no Preto (E1b e E1c):
- t2m do ERA5-Land pelo centroide (candidata C1, escala 11.132 m);
- IMERG V07 pelo poligono simplificado a 1.000 m e pelo centroide (reserva), escala nativa.
Um parquet por mes em forcantes/brutos/jg/<rota>/, com um json do mes (imagens, versao e status de cada uma).
Saida: forcantes/relatorio_f03_extracao_jg.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forcantes_lib as fl  # noqa: E402

import json

sys.stdout.reconfigure(encoding="utf-8")
DEST = fl.BRUTOS / "jg"
MESES = fl.meses_entre(2016, 2025)


def log(msg):
    print(msg, flush=True)


def main():
    rel = {"inicio": fl.agora(), "meses": len(MESES)}
    fl.ee_init()
    fc_cen, n = fl.fc_p1(fl.GPKG_JG, centroide=True)
    fc_pol, _ = fl.fc_p1(fl.GPKG_JG, centroide=False)
    rel["n_ottobacias"] = n
    rotas = {
        "t2m_centroide": (fl.ERA5, fc_cen, fl.ESCALA_NATIVA, 24),
        "imerg_area_poligono_1000": (fl.IMERG, fc_pol, fl.ESCALA_AREA, 48),
        "imerg_centroide": (fl.IMERG, fc_cen, fl.ESCALA_NATIVA, 48),
    }
    import calendar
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
    fl.grava_json(fl.FORC / "relatorio_f03_extracao_jg.json", rel)


if __name__ == "__main__":
    main()
