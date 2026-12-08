#!/usr/bin/env python
"""Gera listas/abc_preto.json, listas/abc_jg.json e listas/teste_abc.json (tipo "abc").

Não mexe nas listas existentes. Formato das rodadas igual ao do gerar_listas.py da grade.
Uso (de qualquer pasta): python abc/gerar_lista_abc.py
"""
import json
import os
from pathlib import Path

AQUI = Path(__file__).resolve().parent.parent          # grade_cv_p1
NV = AQUI.parent
REDES = ["lstm", "gru", "transformer", "dlinear", "mlp"]
FOLDS = {"preto": list(range(2021, 2026)), "jg": list(range(2017, 2024))}
FOLD = {
    "preto": str(NV / "preto_dados" / "dataset_v2c" / "folds" / "fold_{ano}.h5"),
    "jg": str(NV / "jg_dados" / "dataset_v2c3" / "folds" / "fold_{ano}.h5"),
}


# pico de VRAM medido no teste (max_memory_allocated) + 700 MB de contexto, em MB
VRAM = {"lstm": 3000, "gru": 3200, "transformer": 3200, "dlinear": 800, "mlp": 800}


def rodada(bacia, ano, rede, seed, raiz="runs", extra=None, camada="ABC"):
    cfg = f"ABC_{rede}"
    r = {"id": f"{bacia}/fold_{ano}/{cfg}/seed{seed}", "tipo": "abc", "camada": camada,
         "bacia": bacia, "fold": ano, "config": cfg, "model_type": rede, "seed": seed,
         "lookback": 240, "data_path": FOLD[bacia].format(ano=ano),
         "saida": f"{raiz}/{bacia}/fold_{ano}/{cfg}/seed{seed}", "vram_mb": VRAM[rede]}
    if extra:
        r["extra"] = extra
    return r


def gravar(nome, rodadas, paralelo=1):
    caminho = AQUI / "listas" / f"{nome}.json"
    tmp = caminho.with_name(caminho.name + ".tmp")
    tmp.write_text(json.dumps({"nome": nome, "paralelo": paralelo, "vram_padrao_mb": 4000, "rodadas": rodadas},
                              indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, caminho)
    print(f"{nome}: {len(rodadas)} rodadas")


for bacia in ("preto", "jg"):
    # por semente, depois fold, depois rede: se cortar no meio, ficam sementes completas
    rod = [rodada(bacia, a, r, s) for s in (42, 43, 44) for a in FOLDS[bacia] for r in REDES]
    gravar(f"abc_{bacia}", rod)

dois = ["--epochs", "2", "--patience", "2"]
teste = ([rodada("preto", 2021, r, 42, raiz="runs_teste/abc", extra=dois, camada="Tabc") for r in REDES]
         + [rodada("jg", 2017, r, 42, raiz="runs_teste/abc", extra=dois, camada="Tabc") for r in REDES])
gravar("teste_abc", teste)
