"""Gera as listas do executor: teste T0b, teste T1 e as grades do Preto e da JG (plano final.md, 2.2 e 2.5).

Uso: python -B gerar_listas.py   (de dentro de grade_cv_p1; sobrescreve listas/*.json)
A ordem da lista é a ordem de execução e espelha a ordem de corte (o que se corta primeiro fica no fim).
"""

import json
import os
from pathlib import Path

AQUI = Path(__file__).resolve().parent
NV = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
FOLD = {
    "preto": str(NV / "preto_dados" / "dataset_v2c" / "folds" / "fold_{ano}.h5"),
    "jg": str(NV / "jg_dados" / "dataset_v2c3" / "folds" / "fold_{ano}.h5"),
}
ANOS = {"preto": [2021, 2022, 2023, 2024, 2025], "jg": [2017, 2018, 2019, 2020, 2021, 2022, 2023]}
H5_P1 = r"D:\TTD_SCS_LSTM\ablacao_skill\data\dataset_58585000_telem.h5"

MT = {
    "LSTM_Lumped_CalOnly": "lstm_lumped_calonly",
    "LSTM_Lumped_RainOnly": "lstm_lumped_rainonly",
    "LSTM_Lumped": "lstm_lumped_wmean",
    "LSTM": "lstm",
    "LSTM_PET": "lstm_pet",
    "LSTM_PETdist": "lstm_petdist",
    "LSTM_DUH": "lstm_duh_base",
    "LSTM_DUH_Fixed": "lstm_duh_base_fixed",
    "LSTM_DUH_SCS": "lstm_duh_base_scs",
    "LSTM_DUH_SCS_PeOnly": "lstm_duh_base_scs_peonly",
    "LSTM_DUH_Topmodel": "lstm_duh_base_topmodel",
    "LSTM_DUH_Topmodel_PeOnly": "lstm_duh_base_topmodel_peonly",
    "LSTM_DUH_Topmodel_PeDist": "lstm_duh_base_topmodel_pedist",
    "LSTM_DUH_Topmodel_Baseflow": "lstm_duh_base_topmodel_baseflow",
    "Phys_DUH_SCS": "phys_duh_base_scs",
    "Phys_DUH_Topmodel": "phys_duh_base_topmodel",
}
PRINCIPAL = ["LSTM", "LSTM_DUH_Topmodel_PeOnly", "LSTM_DUH_Topmodel_PeDist", "LSTM_PETdist", "LSTM_PET",
             "LSTM_DUH_Topmodel", "LSTM_DUH_SCS", "LSTM_DUH_SCS_PeOnly"]
PRINCIPAL_JG = [c for c in PRINCIPAL if c != "LSTM_DUH_Topmodel_PeDist"]
DESCRITIVOS = ["LSTM_Lumped_CalOnly", "LSTM_Lumped_RainOnly", "LSTM_Lumped", "LSTM_DUH", "LSTM_DUH_Fixed"]


SOBRA_VRAM_MB = 1000  # contexto CUDA e folga do alocador: ~980 MB por processo no teste de paralelo (7.358 MB na placa com 2 PeOnly de pico 2.581)


def vram_t1():
    """Pico de VRAM medido no T1 por (bacia, nome da pasta), mais a sobra; vazio se o T1 não rodou."""
    est = {}
    for rj in (AQUI / "runs_teste" / "t1").glob("*/fold_*/*/seed42/results.json"):
        try:
            r = json.loads(rj.read_text(encoding="utf-8"))
            est[(rj.parts[-5], rj.parts[-3])] = round(float(r["vram_pico_mb"]) + SOBRA_VRAM_MB)
        except Exception:
            pass
    return est


VRAM = vram_t1()


def rodada(bacia, ano, config, seed, lookback=240, raiz="runs", extra=None, camada=""):
    nome = config if lookback == 240 else f"{config}_L{lookback}"
    r = {
        "id": f"{bacia}/fold_{ano}/{nome}/seed{seed}",
        "camada": camada,
        "bacia": bacia, "fold": ano, "config": config, "model_type": MT[config], "seed": seed,
        "lookback": lookback, "data_path": FOLD[bacia].format(ano=ano),
        "saida": f"{raiz}/{bacia}/fold_{ano}/{nome}/seed{seed}",
    }
    if (bacia, nome) in VRAM:
        r["vram_mb"] = VRAM[(bacia, nome)]
    if extra:
        r["extra"] = extra
    return r


def gravar(nome, rodadas, paralelo=1, vram_padrao_mb=4000):
    ids = [r["id"] for r in rodadas]
    assert len(ids) == len(set(ids)), f"id repetido em {nome}"
    (AQUI / "listas").mkdir(exist_ok=True)
    destino = AQUI / "listas" / f"{nome}.json"
    tmp = destino.with_name(destino.name + ".tmp")   # gravação atômica: o executor relê a lista a cada 5 s
    tmp.write_text(json.dumps({"nome": nome, "paralelo": paralelo, "vram_padrao_mb": vram_padrao_mb,
                               "rodadas": rodadas}, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, destino)
    sem = sum(1 for r in rodadas if "vram_mb" not in r)
    print(f"{nome}: {len(rodadas)} rodadas ({sem} sem medida de VRAM do T1, que usam {vram_padrao_mb} MB)")


# T0b: LSTM, semente 42, no h5 do P1 (protocolo completo), para comparar com a grade antiga
gravar("teste_t0b", [{
    "id": "t0b/LSTM/seed42", "camada": "T0b", "bacia": "p1", "fold": 0, "config": "LSTM",
    "model_type": "lstm", "seed": 42, "lookback": 240, "data_path": H5_P1,
    "saida": "runs_teste/t0b/LSTM/seed42"}])

# T1: 2 épocas de cada configuração no primeiro fold de cada bacia (mais 1b e janela de 720 h)
dois = ["--epochs", "2", "--patience", "2"]
t1 = []
for c in PRINCIPAL + DESCRITIVOS + ["LSTM_DUH_Topmodel_Baseflow", "Phys_DUH_SCS", "Phys_DUH_Topmodel"]:
    t1.append(rodada("preto", 2021, c, 42, raiz="runs_teste/t1", extra=dois, camada="T1"))
for c in ["LSTM", "LSTM_PETdist"]:
    t1.append(rodada("preto", 2021, c, 42, lookback=720, raiz="runs_teste/t1", extra=dois, camada="T1"))
for c in PRINCIPAL + DESCRITIVOS:
    t1.append(rodada("jg", 2017, c, 42, raiz="runs_teste/t1", extra=dois, camada="T1"))
for c in ["LSTM", "LSTM_PETdist"]:
    t1.append(rodada("jg", 2017, c, 42, lookback=720, raiz="runs_teste/t1", extra=dois, camada="T1"))
gravar("teste_t1", t1)

# Preto (RTX 3000)
I0 = {b: json.loads((AQUI / "i0" / "listas_i0" / f"i0_{b}_entradas.json").read_text(encoding="utf-8"))
      for b in ("preto", "jg")}                               # gerado por i0/gerar_lista_i0.py (com depende_de)
preto = []
for s in (42, 43, 44):                                        # 1. camada 1
    for a in ANOS["preto"]:
        for c in PRINCIPAL + DESCRITIVOS:
            preto.append(rodada("preto", a, c, s, camada="1"))
preto += I0["preto"]                                          # 2. I0 nos 15 PeOnly (espera cada um)
for s in (42, 43, 44):                                        # 3. janela de 720 h
    for a in ANOS["preto"]:
        for c in ("LSTM", "LSTM_PETdist"):
            preto.append(rodada("preto", a, c, s, lookback=720, camada="2_L720"))
for s in (42, 43, 44):                                        # 4. Phys_DUH_SCS
    for a in ANOS["preto"]:
        preto.append(rodada("preto", a, "Phys_DUH_SCS", s, camada="1b"))
for s in (42, 43, 44):                                        # 5. Baseflow (42 primeiro)
    for a in ANOS["preto"]:
        preto.append(rodada("preto", a, "LSTM_DUH_Topmodel_Baseflow", s, camada="1b"))
for a in ANOS["preto"]:                                       # 6. Phys_DUH_Topmodel, só 42
    preto.append(rodada("preto", a, "Phys_DUH_Topmodel", 42, camada="1b"))
ABC = {b: json.loads((AQUI / "listas" / f"abc_{b}.json").read_text(encoding="utf-8"))["rodadas"]
       for b in ("preto", "jg")}                              # gerado por abc/gerar_lista_abc.py
preto += ABC["preto"]                                         # 7. ABC, 5 redes (corte 2: fica no fim)
gravar("preto", preto, paralelo=2)   # RTX 3000: 2 simultâneas, ganho de vazão 1,76 no teste de paralelo

# JG (RTX 2000)
jg = []
for a in ANOS["jg"]:                                          # 1. semente 42 inteira
    for c in PRINCIPAL_JG + DESCRITIVOS:
        jg.append(rodada("jg", a, c, 42, camada="1"))
for s in (43, 44):                                            # 2. família principal, 43 e 44
    for a in ANOS["jg"]:
        for c in PRINCIPAL_JG:
            jg.append(rodada("jg", a, c, s, camada="1"))
jg += I0["jg"]                                                # 3. I0 nos 21 PeOnly (espera cada um; nunca é cortado)
for s in (43, 44):                                            # 4. descritivos, 43 e 44 (corte 6)
    for a in ANOS["jg"]:
        for c in DESCRITIVOS:
            jg.append(rodada("jg", a, c, s, camada="1"))
for a in ANOS["jg"]:                                          # 5. PeDist, só 42 (condicional, P3)
    jg.append(rodada("jg", a, "LSTM_DUH_Topmodel_PeDist", 42, camada="1c"))
for s in (42, 43, 44):                                        # 6. janela de 720 h
    for a in ANOS["jg"]:
        for c in ("LSTM", "LSTM_PETdist"):
            jg.append(rodada("jg", a, c, s, lookback=720, camada="2_L720"))
jg += ABC["jg"]                                               # 7. ABC, 5 redes (corte 2: fica no fim)
gravar("jg", jg, paralelo=4)         # RTX 2000 (16 GB): até 4, limitadas pelo orçamento de VRAM
