"""d03: h5 base e folds por ano civil da JG no formato do P1 (critérios 3.1 a 3.4 de CRITERIOS_ETAPA4.md).

Entradas (sem transformação): chuva V2 (../chuva/chuva_v2_62776800.h5), ETP (../forcantes/forcantes_62776800.h5),
estáticos (../estaticos/estaticos_62776800.h5), vazão-alvo (d01) e máscara de pulsos (d02).
Saídas: ../dataset/dataset_62776800_v2.h5 (partição cronológica só para manter as chaves: train 2016 a 2021, val 2022,
test 2023 a 2025) e ../dataset/folds/fold_{Y}.h5, Y de 2017 a 2023 (teste Y, validação Y+1 cíclica, treino nos demais;
cada split com a grade inteira da forçante e a vazão só nos anos do split), mais ../dataset/folds/folds.json.
Com --convencao p1_literal usa a vazão e a máscara da variante do item 1.4 e grava com sufixo _p1_literal.

Cópia para a V2c (critério 8.1 do chuva/v2c/CRITERIOS_V2C.md): --chuva (h5 da chuva) e --saida (pasta do h5 base e dos
folds) viram parâmetros; a vazão e a máscara de pulsos seguem lidas da pasta da etapa 4; --descricao (JSON com
precip_fonte, versao e pendencias) troca só esses três atributos descritivos; --log dá o sufixo do log.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dataset_lib as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--convencao", default="utc", choices=["utc", "p1_literal"])
ap.add_argument("--chuva", required=True)
ap.add_argument("--saida", required=True)
ap.add_argument("--descricao", default=None)
ap.add_argument("--log", default="")
args = ap.parse_args()
suf = "" if args.convencao == "utc" else "_p1_literal"
L.configura(Path(args.chuva), Path(args.saida))
desc = json.loads(Path(args.descricao).read_text(encoding="utf-8")) if args.descricao else {}
L.inicia_log("d03" + suf + args.log)
GZ = dict(compression="gzip", compression_opts=4)


def dec(a) -> list[str]:
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


# ---------------------------------------------------------------- entradas
grade = L.grade_utc()
ts = L.grade_epoch()
with h5py.File(L.CHUVA_H5, "r") as f:
    assert (f["timestamps"][:] == ts).all(), "grade da chuva difere"
    precip = f["precipitation"][:]
    cob_chuva = dec(f["cobacia"][:])
    attrs_chuva = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
with h5py.File(L.FORCANTES_H5, "r") as f:
    assert (f["timestamps"][:] == ts).all(), "grade das forçantes difere"
    pet = f["pet"][:]
    cob_forc = dec(f["cobacia"][:])
with h5py.File(L.ESTATICOS_H5, "r") as f:
    otto = {k: f[f"ottobacia/{k}"][:] for k in ("area_km2", "cn_2022", "tc_base_h", "tc_manning_h",
                                                "twi_dist", "twi_centers", "twi_mean")}
    cob = dec(f["ottobacia/cobacia"][:])
    attrs_otto = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f["ottobacia"].attrs.items()}
    area_total = float(f.attrs["area_total_km2"])
assert cob == cob_chuva == cob_forc, "ordem das ottobacias difere entre estaticos, chuva e forcantes"
n_otto = len(cob)
assert precip.shape == pet.shape == (len(ts), n_otto)
for k, v in otto.items():
    assert v.dtype == np.float32, (k, v.dtype)
assert precip.dtype == np.float32 and pet.dtype == np.float32

alvo = pd.read_csv(L.DATASET / f"vazao_62776800_horaria{suf}.csv", index_col=0, parse_dates=True)
assert (L.para_epoch(alvo.index) == ts).all() and (alvo.timestamp_s.to_numpy() == ts).all()
vazao = alvo.vazao_m3s.to_numpy().astype(np.float32)
mas = pd.read_csv(L.PULSOS_JG / f"pulsos_mascara_62776800{suf}.csv", index_col=0)
assert (mas.timestamp_s.to_numpy() == ts).all()
pulse = mas.pulse_mask.to_numpy().astype(np.uint8)
ano = grade.year.to_numpy()

fontes = {"chuva_v2": (L.CHUVA_H5, L.sha256(L.CHUVA_H5)), "forcantes": (L.FORCANTES_H5, L.sha256(L.FORCANTES_H5)),
          "estaticos": (L.ESTATICOS_H5, L.sha256(L.ESTATICOS_H5)),
          "vazao": (L.DATASET / f"vazao_62776800_horaria{suf}.csv", L.sha256(L.DATASET / f"vazao_62776800_horaria{suf}.csv")),
          "pulsos": (L.PULSOS_JG / f"pulsos_mascara_62776800{suf}.csv",
                     L.sha256(L.PULSOS_JG / f"pulsos_mascara_62776800{suf}.csv"))}
conv_txt = ("utc: media das leituras de 15 min (Vazao_Adotada finita) com carimbo da ANA lido como UTC-3 fixo e "
            "convertido para UTC, rotulo no inicio da hora UTC (convencao escrita do P1)" if args.convencao == "utc" else
            "p1_literal: media das leituras de 15 min na hora LOCAL (UTC-3) gravada com rotulo de UTC, como o h5 do P1 "
            "praticou no Preto; Q_lit(t) = Q_utc(t + 3 h)")
attrs_raiz = {
    "codigo": "62776800",
    "bacia": "Jacare-Guacu em Gaviao Peixoto (SP)",
    "area_total_km2": area_total,
    "n_ottobacias": np.int64(n_otto),
    "description": ("Dataset da JG no formato do P1: chuva V2 (telemqc da JG), ETP Hargreaves-Samani do P1, Tc base "
                    "(Maidment modificado do P1) e Tc Manning (MapBiomas C9 2022), CN BHAE 2022, TWI corrigido"),
    "version": "2.0",
    "versao": desc.get("versao", f"jg-etapa4-2026-11-21{suf}"),
    "created": L.agora_local(),
    "periodo_inicio": "2016-01-01", "periodo_fim": "2025-12-31",
    "periodo_vazao_inicio": "2017-01-01", "periodo_vazao_fim": "2023-12-31",
    "grade": ("horaria UTC, int64 em segundos, rotulo no inicio da hora, passo 3600 s, 2016-01-01 00:00 a "
              "2025-12-31 23:00 (87.672 h)"),
    "cap_mm_h": float(attrs_chuva["cap_mm_h"]),
    "qc_params": attrs_chuva["qc_params"],
    "postos_fora_r4": attrs_chuva.get("postos_fora_r4", ""),
    "precip_fonte": desc.get("precip_fonte", (
        "V2 da JG (" + str(attrs_chuva["versao"]) + "): volume diario da rede convencional (IDW p=2), "
        "padrao horario da V1 (telem QC), IMERG ou uniforme. RECUSADA pelos criterios gravados da etapa 3 "
        "(A1, A2 e A3: abr/2018 e 2020); uso pendente de decisao do Vinicius")),
    "precip_criterios_sha256": attrs_chuva.get("criterios_sha256", ""),
    "convencao_vazao": conv_txt,
    "defeito_2017": ("vazao NaN de 2017-03-13 01:00 a 2017-04-05 15:00 UTC, inclusive (12/03 22:00 a 05/04 12:00 em "
                     "hora local; 567 h, 424 com leitura)" if args.convencao == "utc" else
                     "vazao NaN de 2017-03-12 22:00 a 2017-04-05 12:00 no rotulo local da variante, inclusive "
                     "(2017-03-13 01:00 a 2017-04-05 15:00 UTC; 567 h, 424 com leitura)"),
    "pulsos": ("{split}/pulse_mask (uint8): 1 = hora em evento de pulso de manobra (fator 1,5, J 3 h, margem 1 h; "
               "estudo de pulsos de 21/11/2026); sai da perda e das metricas horarias; a vazao nao muda"),
    "split_mask": "{split}/split_mask (uint8): 1 = hora dos anos do split (a vazao so existe ai)",
    "pendencias": desc.get("pendencias", (
        "chuva V2 recusada (etapa 3); TWI do Preto (d2082522 ou rasters do CABra-H, etapa 1); cauda do Tc "
        "da JG (etapa 1); fuso da vazao do Preto no P1 (hora local com rotulo de UTC, etapa 4)")),
    "plano": str(L.CRITERIOS),
    "criterios_sha256": L.sha_criterios(),
    "fontes": json.dumps({k: {"arquivo": str(p), "sha256": h} for k, (p, h) in fontes.items()}, ensure_ascii=False),
}


def escreve_ottobacia(g: h5py.File, comprime: bool) -> None:
    grp = g.create_group("ottobacia")
    for k, v in otto.items():
        grp.create_dataset(k, data=v, **(GZ if comprime else {}))
    grp.create_dataset("cobacia", data=np.array(cob, dtype="S8"), **(GZ if comprime else {}))
    for k, v in attrs_otto.items():
        grp.attrs[k] = v


def escreve_split(g: h5py.File, nome: str, sel: np.ndarray, anos_split: list[int], comprime_ts: bool) -> dict:
    grp = g.create_group(nome)
    q = np.where(np.isin(ano[sel], anos_split), vazao[sel], np.float32(np.nan)).astype(np.float32)
    sm = np.isin(ano[sel], anos_split).astype(np.uint8)
    grp.create_dataset("precipitation", data=precip[sel], **GZ)
    grp.create_dataset("streamflow", data=q, **GZ)
    grp.create_dataset("timestamps", data=ts[sel], **(GZ if comprime_ts else {}))
    grp.create_dataset("pet", data=pet[sel], **GZ)
    grp.create_dataset("pulse_mask", data=pulse[sel], **GZ)
    grp.create_dataset("split_mask", data=sm, **GZ)
    gi = grade[sel]
    grp.attrs["start"] = gi[0].tz_localize("UTC").isoformat()
    grp.attrs["end"] = gi[-1].tz_localize("UTC").isoformat()
    grp.attrs["n_samples"] = np.int64(sel.sum())
    grp.attrs["anos_vazao"] = ",".join(map(str, anos_split))
    validas = np.isfinite(q)
    return {"anos": anos_split, "horas_grade": int(sel.sum()), "horas_anos_split": int(sm.sum()),
            "horas_com_vazao": int(validas.sum()), "horas_pulso_com_vazao": int((pulse[sel].astype(bool) & validas).sum()),
            "q_media_m3s": float(np.nanmean(q)) if validas.any() else None}


# ---------------------------------------------------------------- h5 base
L.SAIDA.mkdir(parents=True, exist_ok=True)
base = L.SAIDA / f"dataset_62776800_v2{suf}.h5"
part = {"train": (ano <= 2021, [a for a in L.ANOS_VAZAO if a <= 2021]),
        "val": (ano == 2022, [2022]),
        "test": (ano >= 2023, [2023])}
resumo_base = {}
with h5py.File(base, "w") as g:
    for k, v in attrs_raiz.items():
        g.attrs[k] = v
    g.attrs["estrutura"] = ("particao cronologica so para manter as chaves do P1: train 2016 a 2021 (vazao 2017 a 2021),"
                            " val 2022, test 2023 a 2025 (vazao 2023); cada hora uma vez; o desenho sao os folds")
    escreve_ottobacia(g, comprime=False)
    for nome, (sel, anos_split) in part.items():
        resumo_base[nome] = escreve_split(g, nome, sel, anos_split, comprime_ts=False)
print("base:", base.name, {k: (v["horas_grade"], v["horas_com_vazao"]) for k, v in resumo_base.items()})

# ---------------------------------------------------------------- folds
dir_folds = L.SAIDA / f"folds{suf}"
dir_folds.mkdir(parents=True, exist_ok=True)
tudo = np.ones(len(ts), bool)
resumo = {"origem": str(base), "regra": ("teste no ano Y (2017 a 2023); validacao no ano Y+1, ciclica (2023 valida em "
                                         "2017); treino nos 5 anos restantes; cada split com a grade inteira da "
                                         "forcante (2016 a 2025) e a vazao so nos anos do split; sem vao de NaN"),
          "convencao_vazao": args.convencao, "criterios_sha256": L.sha_criterios(), "folds": {}}
for y in L.ANOS_VAZAO:
    y_val = y + 1 if y < L.ANOS_VAZAO[-1] else L.ANOS_VAZAO[0]
    y_trn = [a for a in L.ANOS_VAZAO if a not in (y, y_val)]
    arq = dir_folds / f"fold_{y}.h5"
    info = {}
    with h5py.File(arq, "w") as g:
        for k, v in attrs_raiz.items():
            g.attrs[k] = v
        g.attrs["estrutura"] = ("fold por ano civil: cada split guarda a grade inteira da forcante (2016-01-01 00:00 a "
                                "2025-12-31 23:00 UTC) e a vazao so nos anos do split (split_mask); a forcante de outro "
                                "split entra so como lead-in de janelas, canais e estado")
        g.attrs["base"] = str(base)
        g.attrs["cv_ano_teste"] = np.int64(y)
        g.attrs["cv_ano_validacao"] = np.int64(y_val)
        g.attrs["cv_anos_treino"] = ",".join(map(str, y_trn))
        escreve_ottobacia(g, comprime=True)
        for nome, anos_split in (("test", [y]), ("val", [y_val]), ("train", y_trn)):
            info[nome] = escreve_split(g, nome, tudo, anos_split, comprime_ts=True)
    resumo["folds"][str(y)] = info
    tam = arq.stat().st_size / 1e6
    print(f"fold {y}: teste {y} | validacao {y_val} | treino {y_trn} | Q media teste {info['test']['q_media_m3s']:.2f} "
          f"m3/s | horas com vazao treino {info['train']['horas_com_vazao']} | {tam:.1f} MB")
    resumo["folds"][str(y)]["arquivo"] = {"nome": arq.name, "sha256": L.sha256(arq), "mb": round(tam, 2)}
resumo["base"] = {"arquivo": base.name, "sha256": L.sha256(base), "mb": round(base.stat().st_size / 1e6, 2),
                  "splits": resumo_base}
(dir_folds / "folds.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
L.grava_json(L.SAIDA / f"relatorio_d03_monta{suf}.json", {"script": "d03_monta_dataset.py",
             "rodado_em": L.agora_local(), **{k: v for k, v in resumo.items() if k != "folds"},
             "folds": {k: v["arquivo"] for k, v in resumo["folds"].items()}})
print("ok")
