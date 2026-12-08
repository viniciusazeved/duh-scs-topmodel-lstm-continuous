"""Etapa 2 do Preto, f06: monta forcantes/forcantes_58585000.h5 a partir dos intermediarios do f04 (ETP) e do f05
(IMERG) e confere a grade e o formato (item 5 do CRITERIOS_ETAPA2.md), como o f06 da JG (copia em
origem/jg_f06_monta_forcantes.py): mesmas chaves, tipos e nomes de atributo do forcantes_62776800.h5, a grade do P1
contida na nova e o rotulo da hora do IMERG contra os brutos. So grava se os criterios 3a, 3b, 4a e 4c (i) passaram
e se 3d e 4d nao pedem investigacao. Saidas: forcantes_58585000.h5 e relatorio_f06_monta.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forcantes_lib as fl  # noqa: E402

import json  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
INTER = fl.FORC / "_intermediarios"
SAIDA = fl.FORC / "forcantes_58585000.h5"
H5_JG = fl.RAIZ / "jg_dados" / "forcantes" / "forcantes_62776800.h5"


def estrutura(p):
    out = {}
    with h5py.File(p, "r") as f:
        out["attrs_raiz"] = sorted(f.attrs.keys())
        for k in f.keys():
            out[k] = {"dtype": str(f[k].dtype), "ndim": f[k].ndim, "attrs": sorted(f[k].attrs.keys())}
    return out


def main():
    rel = {"inicio": fl.agora()}
    r4 = json.loads((fl.FORC / "relatorio_f04_etp_182.json").read_text(encoding="utf-8"))
    r5 = json.loads((fl.FORC / "relatorio_f05_imerg_182.json").read_text(encoding="utf-8"))
    pre = {"3a": r4["3a"]["passa"], "3b": r4["3b"]["passa"], "3c": r4["3c"]["passa"], "3d": r4["3d"]["resultado"],
           "4a": r5["4a"]["passa"], "4c_i": r5["4c"]["i_centroide"]["passa"], "4d": r5["4d"]["resultado"]}
    rel["criterios_anteriores"] = pre
    if not (pre["3a"] and pre["3b"] and pre["4a"] and pre["4c_i"]) or "investigar" in (pre["3d"], pre["4d"]):
        fl.grava_json(fl.FORC / "relatorio_f06_monta.json", rel)
        raise SystemExit(f"criterio anterior pede investigacao: {pre}; h5 nao gravado")

    p = np.load(INTER / "pet_horaria.npz")
    q = np.load(INTER / "imerg_horario.npz")
    ts, pet, imerg = p["timestamps"], p["pet"], q["imerg"]
    ordem = fl.ordem_jg()   # nesta copia da biblioteca: ottobacia/cobacia do estaticos_58585000.h5
    c = {}
    c["timestamps_iguais_pet_imerg"] = bool(np.array_equal(ts, q["timestamps"]))
    c["cobacia_igual_estaticos"] = bool(list(p["cobacia"]) == ordem and list(q["cobacia"]) == ordem)
    c["n_horas"] = int(len(ts))
    c["passo_unico_s"] = sorted(set(np.diff(ts).tolist()))
    c["primeiro_utc"] = str(pd.to_datetime(ts[0], unit="s", utc=True))
    c["ultimo_utc"] = str(pd.to_datetime(ts[-1], unit="s", utc=True))
    c["dtype"] = {"timestamps": str(ts.dtype), "pet": str(pet.dtype), "imerg": str(imerg.dtype)}
    c["forma"] = {"pet": list(pet.shape), "imerg": list(imerg.shape)}
    c["nan"] = {"pet": int(np.isnan(pet).sum()), "imerg": int(np.isnan(imerg).sum())}
    c["negativos"] = {"pet": int((pet < 0).sum()), "imerg": int((imerg < 0).sum())}
    blocos = pet.reshape(-1, 24, pet.shape[1])
    c["pet_constante_no_dia_utc"] = bool(np.all(blocos.max(axis=1) == blocos.min(axis=1)))
    with h5py.File(fl.H5_V2, "r") as f:
        ts_p1 = np.concatenate([f[f"{s}/timestamps"][:].astype("int64") for s in fl.SPLITS])
    c["grade_p1_contida"] = bool(np.isin(ts_p1, ts).all())
    c["grade_p1"] = [str(pd.to_datetime(ts_p1[0], unit="s", utc=True)), str(pd.to_datetime(ts_p1[-1], unit="s", utc=True)), int(len(ts_p1))]
    # rotulo da hora do IMERG: 400 pares (hora, unidade sem reserva) contra os brutos (meias horas H:00 e H:30)
    rng = np.random.default_rng(20261122)
    sem_res = np.where(~q["reserva_centroide"])[0]
    horas = rng.choice(len(ts), 400, replace=False)
    cols = rng.choice(sem_res, 400)
    brutos = []
    for a, m in sorted({(pd.Timestamp(ts[h], unit="s").year, pd.Timestamp(ts[h], unit="s").month) for h in horas}):
        brutos.append(pd.read_parquet(fl.BRUTOS / "u182" / "imerg_area_poligono_1000" / f"{a}-{m:02d}.parquet"))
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
    c["passa"] = bool(c["timestamps_iguais_pet_imerg"] and c["cobacia_igual_estaticos"] and c["n_horas"] == 52608
                      and c["forma"] == {"pet": [52608, 182], "imerg": [52608, 182]}
                      and c["passo_unico_s"] == [3600] and c["nan"] == {"pet": 0, "imerg": 0}
                      and c["negativos"] == {"pet": 0, "imerg": 0} and c["pet_constante_no_dia_utc"]
                      and c["grade_p1_contida"] and c["rotulo_imerg_ok"])
    rel["conferencias"] = c
    if not c["passa"]:
        fl.grava_json(fl.FORC / "relatorio_f06_monta.json", rel)
        raise SystemExit(f"conferencia da grade ou do formato falhou: {c}")

    crit = fl.FORC / "CRITERIOS_ETAPA2.md"
    with h5py.File(SAIDA, "w") as f:
        f.attrs["codigo"] = fl.COD
        f.attrs["bacia"] = "Rio Preto em Manuel Duarte"
        f.attrs["n_ottobacias"] = len(ordem)
        f.attrs["criado"] = fl.agora()
        f.attrs["grade"] = ("horaria UTC, int64 em segundos, rotulo no inicio da hora, passo 3600 s, "
                            "2020-01-01 00:00 a 2025-12-31 23:00 (a grade do P1, de 2021-01-01 00:00 a 2025-12-31 00:00, "
                            "esta contida nela)")
        f.attrs["criterios"] = f"CRITERIOS_ETAPA2.md (sha256 {fl.el.sha256(crit)} no momento da montagem)"
        f.attrs["ordem_ottobacias"] = "a de ottobacia/cobacia do estaticos_58585000.h5 (182 unidades da etapa 1)"
        f.create_dataset("timestamps", data=ts.astype("int64"))
        d = f.create_dataset("pet", data=pet.astype(np.float32), compression="gzip", chunks=(24 * 31, len(ordem)))
        d.attrs["unidade"] = "mm/h"
        d.attrs["metodo"] = ("Hargreaves-Samani (calcular_pet_otto.py do P1): Tmin, Tmax e Tmed do dia UTC a partir do "
                             "t2m horario do ERA5-Land no centroide de cada unidade (GEE ECMWF/ERA5_LAND/HOURLY, "
                             "escala 11132 m); Ra FAO-56 na latitude do centroide; ETP diaria / 24 em cada hora do dia UTC")
        d = f.create_dataset("imerg", data=imerg.astype(np.float32), compression="gzip", chunks=(24 * 31, len(ordem)))
        d.attrs["unidade"] = "mm/h"
        d.attrs["metodo"] = ("GEE NASA/GPM_L3/IMERG_V07 banda precipitation; media no poligono simplificado a 0,003 grau "
                             "(build_fc do P1), escala 1000 m; unidade de poligono nulo recebe o centroide (escala "
                             "11132 m); hora H = media das meias horas que comecam em H:00 e H:30; NaN restante = 0")
        d.attrs["status_gee"] = json.dumps({k: v for k, v in r5["4e"].items() if k != "lista_trocadas"}, ensure_ascii=False)
        f.create_dataset("cobacia", data=np.array(ordem, dtype=object), dtype=h5py.string_dtype())
        d = f.create_dataset("imerg_meias_horas", data=q["meias_horas"].astype(np.int8))
        d.attrs["descricao"] = "numero de imagens de meia hora do IMERG em cada hora (2 = completa)"
        d = f.create_dataset("imerg_reserva_centroide", data=q["reserva_centroide"].astype(bool))
        d.attrs["descricao"] = "unidade cujo poligono deu nulo a 1000 m e recebeu o valor do centroide"
    with h5py.File(SAIDA, "r") as f:
        rel["h5"] = {k: [list(f[k].shape), str(f[k].dtype)] for k in f.keys()}
        lido_igual = bool(np.array_equal(f["pet"][()], pet) and np.array_equal(f["imerg"][()], imerg)
                          and np.array_equal(f["timestamps"][()], ts)
                          and [x.decode() if isinstance(x, bytes) else str(x) for x in f["cobacia"][()]] == ordem)
    e_pr, e_jg = estrutura(SAIDA), estrutura(H5_JG)
    rel["estrutura_igual_jg"] = {"chaves": sorted(k for k in e_pr if k != "attrs_raiz") == sorted(k for k in e_jg if k != "attrs_raiz"),
                                 "attrs_raiz": e_pr["attrs_raiz"] == e_jg["attrs_raiz"],
                                 "dtype_e_attrs_por_chave": all(e_pr[k] == e_jg[k] for k in e_jg if k != "attrs_raiz")}
    rel["releitura_igual"] = lido_igual
    rel["sha256"] = {"forcantes_58585000.h5": fl.el.sha256(SAIDA), "pet_58585000_diaria.csv": fl.el.sha256(fl.FORC / "pet_58585000_diaria.csv")}
    rel["resumo"] = {"pet_anual_mm": r4["3d"]["anual_182_mm"], "pet_media_anual_mm": r4["3d"]["media_anual_182_mm"],
                     "pet_media_mm_dia": r4["3d"]["media_mm_dia_182"],
                     "imerg_anual_mm": r5["4d"]["anual_182_mm"], "imerg_media_anual_mm": r5["4d"]["media_anual_182_mm"]}
    rel["fim"] = fl.agora()
    fl.grava_json(fl.FORC / "relatorio_f06_monta.json", rel)
    print(json.dumps(rel, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
