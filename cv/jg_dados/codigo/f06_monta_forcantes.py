"""Etapa 2, f06: monta forcantes/forcantes_62776800.h5 a partir dos intermediarios do f04 (ETP) e do f05 (IMERG) e
confere a grade e o formato (item 6 do CRITERIOS_ETAPA2.md), inclusive o rotulo da hora do IMERG contra os brutos.
Saidas: forcantes_62776800.h5, MANIFESTO.tsv e relatorio_f06_monta.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forcantes_lib as fl  # noqa: E402

import json

import h5py
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
INTER = fl.FORC / "_intermediarios"
SAIDA = fl.FORC / "forcantes_62776800.h5"


def main():
    rel = {"inicio": fl.agora()}
    p = np.load(INTER / "pet_horaria.npz")
    q = np.load(INTER / "imerg_horario.npz")
    ts, pet, imerg = p["timestamps"], p["pet"], q["imerg"]
    ordem = fl.ordem_jg()
    c = {}
    c["timestamps_iguais_pet_imerg"] = bool(np.array_equal(ts, q["timestamps"]))
    c["cobacia_igual_estaticos"] = bool(list(p["cobacia"]) == ordem and list(q["cobacia"]) == ordem)
    c["n_horas"] = int(len(ts))
    c["passo_unico_s"] = sorted(set(np.diff(ts).tolist()))
    c["primeiro_utc"] = str(pd.to_datetime(ts[0], unit="s", utc=True))
    c["ultimo_utc"] = str(pd.to_datetime(ts[-1], unit="s", utc=True))
    c["dtype"] = {"timestamps": str(ts.dtype), "pet": str(pet.dtype), "imerg": str(imerg.dtype)}
    c["nan"] = {"pet": int(np.isnan(pet).sum()), "imerg": int(np.isnan(imerg).sum())}
    c["negativos"] = {"pet": int((pet < 0).sum()), "imerg": int((imerg < 0).sum())}
    blocos = pet.reshape(-1, 24, pet.shape[1])
    c["pet_constante_no_dia_utc"] = bool(np.all(blocos.max(axis=1) == blocos.min(axis=1)))
    # mesma fase da grade do P1: todo instante do h5 V2 do Preto cai na grade da JG
    with h5py.File(fl.H5_V2, "r") as f:
        ts_p1 = np.concatenate([f[f"{s}/timestamps"][:].astype("int64") for s in fl.SPLITS])
    c["grade_p1_contida"] = bool(np.isin(ts_p1, ts).all())
    c["grade_p1"] = [str(pd.to_datetime(ts_p1[0], unit="s", utc=True)), str(pd.to_datetime(ts_p1[-1], unit="s", utc=True)),
                     int(len(ts_p1))]
    # rotulo da hora do IMERG: amostra de 400 pares (hora, ottobacia sem reserva) contra os brutos (meias horas H:00 e H:30)
    rng = np.random.default_rng(20261121)
    sem_res = np.where(~q["reserva_centroide"])[0]
    horas = rng.choice(len(ts), 400, replace=False)
    cols = rng.choice(sem_res, 400)
    brutos = []
    for a, m in sorted({(pd.Timestamp(ts[h], unit="s").year, pd.Timestamp(ts[h], unit="s").month) for h in horas}):
        brutos.append(pd.read_parquet(fl.BRUTOS / "jg" / "imerg_area_poligono_1000" / f"{a}-{m:02d}.parquet"))
    b = pd.concat(brutos, ignore_index=True)
    b["cob"] = b["cob"].map(fl.norm_cod)
    b = b.set_index(["cob", "t"])["mean"].sort_index()
    difs = []
    for h, j in zip(horas, cols):
        t0 = int(ts[h]) * 1000
        vals = [b.get((ordem[j], t0)), b.get((ordem[j], t0 + 1_800_000))]
        vals = [v for v in vals if v is not None and not np.isnan(v)]
        ref = float(np.mean(vals)) if vals else 0.0
        difs.append(abs(ref - float(imerg[h, j])) / max(1.0, abs(ref)))  # relativa acima de 1 mm/h (float32)
    c["rotulo_imerg_dif_max_amostra"] = float(max(difs))
    c["rotulo_imerg_ok"] = bool(max(difs) <= 1e-6)
    c["passa"] = bool(c["timestamps_iguais_pet_imerg"] and c["cobacia_igual_estaticos"] and c["n_horas"] == 87672
                      and c["passo_unico_s"] == [3600] and c["nan"] == {"pet": 0, "imerg": 0}
                      and c["negativos"] == {"pet": 0, "imerg": 0} and c["pet_constante_no_dia_utc"]
                      and c["grade_p1_contida"] and c["rotulo_imerg_ok"])
    rel["conferencias"] = c

    r4 = json.loads((fl.FORC / "relatorio_f04_etp_jg.json").read_text(encoding="utf-8"))
    r5 = json.loads((fl.FORC / "relatorio_f05_imerg_jg.json").read_text(encoding="utf-8"))
    crit = fl.FORC / "CRITERIOS_ETAPA2.md"
    with h5py.File(SAIDA, "w") as f:
        f.attrs["codigo"] = "62776800"
        f.attrs["bacia"] = "Jacare-Guacu em Gaviao Peixoto"
        f.attrs["n_ottobacias"] = len(ordem)
        f.attrs["criado"] = fl.agora()
        f.attrs["grade"] = ("horaria UTC, int64 em segundos, rotulo no inicio da hora, passo 3600 s, "
                            "2016-01-01 00:00 a 2025-12-31 23:00 (a grade do P1 tem a mesma fase)")
        f.attrs["criterios"] = f"CRITERIOS_ETAPA2.md (sha256 {fl.el.sha256(crit)} no momento da montagem)"
        f.attrs["ordem_ottobacias"] = "a de ottobacia/cobacia do estaticos_62776800.h5"
        f.create_dataset("timestamps", data=ts.astype("int64"))
        d = f.create_dataset("pet", data=pet.astype(np.float32), compression="gzip", chunks=(24 * 31, len(ordem)))
        d.attrs["unidade"] = "mm/h"
        d.attrs["metodo"] = ("Hargreaves-Samani (calcular_pet_otto.py do P1): Tmin, Tmax e Tmed do dia UTC a partir do "
                             "t2m horario do ERA5-Land no centroide de cada ottobacia (GEE ECMWF/ERA5_LAND/HOURLY, "
                             "escala 11132 m); Ra FAO-56 na latitude do centroide; ETP diaria / 24 em cada hora do dia UTC")
        d = f.create_dataset("imerg", data=imerg.astype(np.float32), compression="gzip", chunks=(24 * 31, len(ordem)))
        d.attrs["unidade"] = "mm/h"
        d.attrs["metodo"] = ("GEE NASA/GPM_L3/IMERG_V07 banda precipitation; media no poligono simplificado a 0,003 grau "
                             "(build_fc do P1), escala 1000 m; ottobacia de poligono nulo recebe o centroide (escala "
                             "11132 m); hora H = media das meias horas que comecam em H:00 e H:30; NaN restante = 0")
        d.attrs["status_gee"] = json.dumps(r5["5d"], ensure_ascii=False)
        f.create_dataset("cobacia", data=np.array(ordem, dtype=object), dtype=h5py.string_dtype())
        d = f.create_dataset("imerg_meias_horas", data=q["meias_horas"].astype(np.int8))
        d.attrs["descricao"] = "numero de imagens de meia hora do IMERG em cada hora (2 = completa)"
        d = f.create_dataset("imerg_reserva_centroide", data=q["reserva_centroide"].astype(bool))
        d.attrs["descricao"] = "ottobacia cujo poligono deu nulo a 1000 m e recebeu o valor do centroide"
    with h5py.File(SAIDA, "r") as f:
        rel["h5"] = {k: [list(f[k].shape), str(f[k].dtype)] for k in f.keys()}
    rel["sha256"] = {"forcantes_62776800.h5": fl.el.sha256(SAIDA),
                     "pet_62776800_diaria.csv": fl.el.sha256(fl.FORC / "pet_62776800_diaria.csv")}
    with open(fl.FORC / "MANIFESTO.tsv", "w", encoding="utf-8") as fh:
        fh.write("arquivo\tsha256\n")
        for nome in ("forcantes_62776800.h5", "pet_62776800_diaria.csv", "CRITERIOS_ETAPA2.md",
                     "relatorio_f01_pet_preto.json", "relatorio_f02_gee_preto.json", "relatorio_f02b_e1c_versoes.json",
                     "relatorio_f03_extracao_jg.json", "relatorio_f04_etp_jg.json", "relatorio_f05_imerg_jg.json"):
            fh.write(f"{nome}\t{fl.el.sha256(fl.FORC / nome)}\n")
    rel["resumo"] = {"pet_media_mm_dia_bacia": r4["4c"]["media_mm_dia"], "pet_anual_mm": r4["4c"]["media_2016_2025_mm"],
                     "imerg_anual_mm": r5["5c"]["media_2016_2025_mm"]}
    rel["fim"] = fl.agora()
    fl.grava_json(fl.FORC / "relatorio_f06_monta.json", rel)
    print(json.dumps(rel, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
