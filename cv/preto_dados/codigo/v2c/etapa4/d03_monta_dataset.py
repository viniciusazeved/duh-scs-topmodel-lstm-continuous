"""d03: h5 base e folds por ano civil do Preto (58585000) na estrutura da JG (critérios 3.1 a 3.5 de
../dataset/CRITERIOS_ETAPA4.md). Base: jg_dados/codigo/d03_monta_dataset.py (cópia em origem/jg_d03_monta_dataset.py).

Entradas (sem transformação): chuva V2 (../chuva/chuva_v2_58585000.h5), ETP (../forcantes/forcantes_58585000.h5),
estáticos (../estaticos/estaticos_58585000.h5), vazão-alvo (d01) e máscara de pulsos gravada (d02, lida, não recalculada).
Saídas: ../dataset/dataset_58585000_v2.h5 (partição cronológica só para manter as chaves: train 2020 a 2023, val 2024,
test 2025) e ../dataset/folds/fold_{Y}.h5, Y de 2021 a 2025 (teste Y, validação Y+1 cíclica, treino nos demais; cada
split com a grade inteira da forçante e a vazão só nos anos do split), mais ../dataset/folds/folds.json e
../dataset/relatorio_d03_monta.json. Só roda se o d01 passou no critério 1.4 a.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B d03_monta_dataset.py

Cópia para a V2c_P (codigo/v2c/etapa4/, critério 1.3 de ../../../chuva_v2c/CRITERIOS_V2C_P.md): --chuva (h5 da
chuva) e --saida (pasta do h5 base, dos folds e do relatório) viram parâmetros; a vazão-alvo, a máscara de pulsos e
os relatórios d01 e d02 seguem lidos de ../dataset/; --descricao (JSON com precip_fonte, versao e pendencias) troca
só esses três atributos descritivos; --log dá o sufixo do log.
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

ap = argparse.ArgumentParser()                    # V2c_P
ap.add_argument("--chuva", required=True)
ap.add_argument("--saida", required=True)
ap.add_argument("--descricao", default=None)
ap.add_argument("--log", default="")
args = ap.parse_args()
L.configura(Path(args.chuva), Path(args.saida))
desc = json.loads(Path(args.descricao).read_text(encoding="utf-8")) if args.descricao else {}
L.inicia_log("d03" + args.log)
GZ = dict(compression="gzip", compression_opts=4)
COB_DTYPE = "S9"                                  # critério 3.1: o maior código do Preto tem 9 caracteres

r01 = json.loads((L.DATASET / "relatorio_d01_vazao.json").read_text(encoding="utf-8"))
assert r01["criterio_1_4a"]["passa"], "d01 não passou no critério 1.4 a: o d03 não roda"
r02 = json.loads((L.DATASET / "relatorio_d02_pulsos.json").read_text(encoding="utf-8"))


def dec(a) -> list[str]:
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


def at(v):
    return v.decode() if isinstance(v, bytes) else v


# ---------------------------------------------------------------- entradas
grade = L.grade_utc()
ts = L.grade_epoch()
with h5py.File(L.CHUVA_H5, "r") as f:
    assert (f["timestamps"][:] == ts).all(), "grade da chuva difere"
    precip = f["precipitation"][:]
    cob_chuva = dec(f["cobacia"][:])
    attrs_chuva = {k: at(v) for k, v in f.attrs.items()}
with h5py.File(L.FORCANTES_H5, "r") as f:
    assert (f["timestamps"][:] == ts).all(), "grade das forçantes difere"
    pet = f["pet"][:]
    cob_forc = dec(f["cobacia"][:])
with h5py.File(L.ESTATICOS_H5, "r") as f:
    otto = {k: f[f"ottobacia/{k}"][:] for k in ("area_km2", "cn_2022", "tc_base_h", "tc_manning_h",
                                                "twi_dist", "twi_centers", "twi_mean")}
    cob = dec(f["ottobacia/cobacia"][:])
    attrs_otto = {k: at(v) for k, v in f["ottobacia"].attrs.items()}
    area_total = float(f.attrs["area_total_km2"])
assert cob == cob_chuva == cob_forc, "ordem das unidades difere entre estaticos, chuva e forcantes"
assert max(len(c) for c in cob) <= 9 and len(set(cob)) == len(cob)
n_otto = len(cob)
assert n_otto == 182 and precip.shape == pet.shape == (len(ts), n_otto)
for k, v in otto.items():
    assert v.dtype == np.float32, (k, v.dtype)
assert precip.dtype == np.float32 and pet.dtype == np.float32

alvo = pd.read_csv(L.DATASET / "vazao_58585000_horaria.csv", index_col=0, parse_dates=True)
assert (L.para_epoch(alvo.index) == ts).all() and (alvo.timestamp_s.to_numpy() == ts).all()
vazao = alvo.vazao_m3s.to_numpy().astype(np.float32)
arq_mas = L.PULSOS_PRETO / "pulsos_mascara_58585000.csv"
assert L.sha256(arq_mas) == r02["mascara_oficial"]["sha256"], "máscara gravada difere da registrada pelo d02"
mas = pd.read_csv(arq_mas, index_col=0)
assert (mas.timestamp_s.to_numpy() == ts).all()
pulse = mas.pulse_mask.to_numpy().astype(np.uint8)
ano = grade.year.to_numpy()

fontes = {"chuva_v2": (L.CHUVA_H5, L.sha256(L.CHUVA_H5)), "forcantes": (L.FORCANTES_H5, L.sha256(L.FORCANTES_H5)),
          "estaticos": (L.ESTATICOS_H5, L.sha256(L.ESTATICOS_H5)),
          "vazao": (L.DATASET / "vazao_58585000_horaria.csv", L.sha256(L.DATASET / "vazao_58585000_horaria.csv")),
          "pulsos": (arq_mas, L.sha256(arq_mas)), "csv_vazao_15min": (L.CSV_VAZAO, r01["entrada"]["sha256"])}
sha_orig = (L.DATASET / "CRITERIOS_ETAPA4.sha256").read_text(encoding="utf-8").split()[0]
attrs_raiz = {
    "codigo": "58585000",
    "bacia": "Rio Preto em Manuel Duarte (RJ/MG)",
    "area_total_km2": area_total,
    "n_ottobacias": np.int64(n_otto),
    "description": ("Dataset do Preto no formato do P1, refeito com o pipeline da JG: chuva V2 (telemqc do Preto, 2020 "
                    "como lead-in), ETP Hargreaves-Samani do P1, Tc base (Maidment modificado do P1) e Tc Manning "
                    "(MapBiomas C9 2022), CN BHAE 2022, TWI dos rasters do CABra-H; 182 unidades (regra do CABra-H)"),
    "version": "2.0",
    "versao": desc.get("versao", "preto-etapa4-2026-11-22"),
    "created": L.agora_local(),
    "periodo_inicio": "2020-01-01", "periodo_fim": "2025-12-31",
    "periodo_vazao_inicio": "2021-01-01", "periodo_vazao_fim": "2025-12-31",
    "grade": ("horaria UTC, int64 em segundos, rotulo no inicio da hora, passo 3600 s, 2020-01-01 00:00 a "
              "2025-12-31 23:00 (52.608 h)"),
    "cap_mm_h": float(attrs_chuva["cap_mm_h"]),
    "qc_params": attrs_chuva["qc_params"],
    "postos_fora_r4": attrs_chuva.get("postos_fora_r4", ""),
    "precip_fonte": desc.get("precip_fonte", (
        "V2 do Preto (" + str(attrs_chuva["versao"]) + "): volume diario da rede convencional (IDW p=2), "
        "padrao horario da V1 (telem QC em duas janelas, 2020 e P1), IMERG ou uniforme; ACEITA pelos "
        "criterios gravados da etapa 3 (A1 a A4 de 2021 a 2025, limites do P1); 2020 e lead-in de "
        "forcante, construido pelas mesmas regras e declarado; NaN so em 2025-12-31 10:00 a 23:00 UTC")),
    "precip_criterios_sha256": attrs_chuva.get("criterios_sha256", ""),
    "convencao_vazao": ("utc: media das leituras de 15 min com vazao numerica e finita do CSV da ANA "
                        "(58585000-MANUEL DUARTE.csv, lido como no 01_vazao_eda.py do P1), carimbo lido como UTC-3 "
                        "fixo e convertido para UTC, rotulo no inicio da hora UTC; o h5 do P1 tinha a hora local com "
                        "rotulo de UTC, e Q_nova(t + 3 h) = Q_P1(t) em todas as horas (diferenca 0,0); vazao de "
                        "2021-01-01 00:00 a 2025-12-31 03:00 UTC (ultima leitura do CSV), NaN fora disso"),
    "defeito_sensor": "nenhum defeito de sensor registrado no 58585000; sem corte de trecho",
    "pulsos": ("{split}/pulse_mask (uint8): 1 = hora em evento de pulso de manobra (fator 1,5, J 3 h, margem 1 h; "
               "detector do estudo de pulsos de 21/11/2026, o mesmo da JG); no Preto, nenhum evento de 2021 a 2025 "
               "(mascara toda zero); sai da perda e das metricas horarias; a vazao nao muda; mascara gravada "
               "pulsos/pulsos_mascara_58585000.csv, sha256 " + fontes["pulsos"][1]),
    "split_mask": "{split}/split_mask (uint8): 1 = hora dos anos do split (a vazao so existe ai)",
    "pendencias": desc.get("pendencias", (
        "conferencia independente das etapas 1 a 4 do Preto ainda nao feita; IMERG de out a dez/2025 "
        "provisional no GEE (entra no padrao de reserva da V2)")),
    "plano": str(L.CRITERIOS),
    "criterios_sha256": L.sha_criterios(),
    "criterios_sha256_texto_original": sha_orig,
    "fontes": json.dumps({k: {"arquivo": str(p), "sha256": h} for k, (p, h) in fontes.items()}, ensure_ascii=False),
}


def escreve_ottobacia(g: h5py.File, comprime: bool) -> None:
    grp = g.create_group("ottobacia")
    for k, v in otto.items():
        grp.create_dataset(k, data=v, **(GZ if comprime else {}))
    grp.create_dataset("cobacia", data=np.array(cob, dtype=COB_DTYPE), **(GZ if comprime else {}))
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
base = L.SAIDA / "dataset_58585000_v2.h5"
part = {"train": (ano <= 2023, [a for a in L.ANOS_VAZAO if a <= 2023]),
        "val": (ano == 2024, [2024]),
        "test": (ano >= 2025, [2025])}
resumo_base = {}
with h5py.File(base, "w") as g:
    for k, v in attrs_raiz.items():
        g.attrs[k] = v
    g.attrs["estrutura"] = ("particao cronologica so para manter as chaves do P1: train 2020 a 2023 (vazao 2021 a 2023),"
                            " val 2024, test 2025; cada hora uma vez; o desenho sao os folds")
    escreve_ottobacia(g, comprime=False)
    for nome, (sel, anos_split) in part.items():
        resumo_base[nome] = escreve_split(g, nome, sel, anos_split, comprime_ts=False)
print("base:", base.name, {k: (v["horas_grade"], v["horas_com_vazao"]) for k, v in resumo_base.items()})

# ---------------------------------------------------------------- folds
dir_folds = L.FOLDS
dir_folds.mkdir(parents=True, exist_ok=True)
tudo = np.ones(len(ts), bool)
resumo = {"origem": str(base), "regra": ("teste no ano Y (2021 a 2025); validacao no ano Y+1, ciclica (2025 valida em "
                                         "2021); treino nos 3 anos restantes; cada split com a grade inteira da "
                                         "forcante (2020 a 2025) e a vazao so nos anos do split; sem vao de NaN"),
          "convencao_vazao": "utc", "criterios_sha256": L.sha_criterios(), "folds": {}}
for y in L.ANOS_VAZAO:
    y_val = y + 1 if y < L.ANOS_VAZAO[-1] else L.ANOS_VAZAO[0]
    y_trn = [a for a in L.ANOS_VAZAO if a not in (y, y_val)]
    arq = dir_folds / f"fold_{y}.h5"
    info = {}
    with h5py.File(arq, "w") as g:
        for k, v in attrs_raiz.items():
            g.attrs[k] = v
        g.attrs["estrutura"] = ("fold por ano civil: cada split guarda a grade inteira da forcante (2020-01-01 00:00 a "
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
          f"m3/s | horas com vazao (teste, validacao, treino) {info['test']['horas_com_vazao']}, "
          f"{info['val']['horas_com_vazao']}, {info['train']['horas_com_vazao']} | {tam:.1f} MB")
    resumo["folds"][str(y)]["arquivo"] = {"nome": arq.name, "sha256": L.sha256(arq), "mb": round(tam, 2)}
resumo["base"] = {"arquivo": base.name, "sha256": L.sha256(base), "mb": round(base.stat().st_size / 1e6, 2),
                  "splits": resumo_base}
(dir_folds / "folds.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
L.grava_json(L.SAIDA / "relatorio_d03_monta.json", {"script": "d03_monta_dataset.py",
             "rodado_em": L.agora_local(), **{k: v for k, v in resumo.items() if k != "folds"},
             "fontes": {k: {"arquivo": str(p), "sha256": h} for k, (p, h) in fontes.items()},
             "folds": {k: {**{s: v[s] for s in ("test", "val", "train")}, "arquivo": v["arquivo"]}
                       for k, v in resumo["folds"].items()}})
print("ok")
