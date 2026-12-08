"""Degrau 1, passo s00b: conferência do critério 2.1, o arquivo de prefixos de 21/11/2026 (universo) contra o pedido
novo ao `station_prefixes` feito no início do s01 (22/11/2026). Só relato.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B s00b_confere_metadados.py
Saída: ../../chuva/degrau1/relatorio_s00b_metadados.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import deg1_lib as dl  # noqa: E402

dl.inicia_log("s00b")
novo = dl.BRUTOS / "meta_sibh_2026-11-22" / "station_prefixes_pluviometricas.json"
a = dl.universo(dl.META_SIBH)
b = dl.universo(novo)
ka, kb = set(zip(a.id, a.prefixo)), set(zip(b.id, b.prefixo))
m = a.merge(b, on="id", suffixes=("_a", "_b"))
dif = m[(m.lat_a != m.lat_b) | (m.lon_a != m.lon_b) | (m.measurement_gap_a != m.measurement_gap_b)]
rel = {"arquivo_21_11": {"registros": len(json.loads(dl.META_SIBH.read_text(encoding="utf-8"))),
                         "sha256": dl.sha256(dl.META_SIBH), "universo": len(a)},
       "arquivo_22_11": {"registros": len(json.loads(novo.read_text(encoding="utf-8"))), "sha256": dl.sha256(novo),
                         "universo": len(b)},
       "so_em_21_11": sorted(map(list, ka - kb)), "so_em_22_11": sorted(map(list, kb - ka)),
       "coordenada_ou_intervalo_diferente": dif.prefixo_a.tolist(), "fim": dl.agora_local()}
dl.grava_json(dl.D1 / "relatorio_s00b_metadados.json", rel)
print(rel)
