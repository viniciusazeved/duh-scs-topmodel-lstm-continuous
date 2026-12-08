"""d07: MANIFESTO.tsv (caminho, bytes, SHA-256) de ../dataset/ e de ../../preto_dados/pulsos/.

Cópia para a V2c (critério 8.1 do chuva/v2c/CRITERIOS_V2C.md): só a pasta --saida (dataset_v2c/ ou dataset_s2/); os
pulsos do Preto não são desta tarefa.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dataset_lib as L  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--saida", required=True)
args = ap.parse_args()
L.configura(L.CHUVA_H5, Path(args.saida))
sys.stdout.reconfigure(encoding="utf-8")
for raiz in (L.SAIDA,):
    linhas = [f"# MANIFESTO gerado em {L.agora_local()} por d07_manifesto.py", "caminho\tbytes\tsha256"]
    for p in sorted(raiz.rglob("*")):
        if p.is_file() and p.name != "MANIFESTO.tsv":
            linhas.append(f"{p.relative_to(raiz).as_posix()}\t{p.stat().st_size}\t{L.sha256(p)}")
    (raiz / "MANIFESTO.tsv").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(raiz, len(linhas) - 2, "arquivos")
