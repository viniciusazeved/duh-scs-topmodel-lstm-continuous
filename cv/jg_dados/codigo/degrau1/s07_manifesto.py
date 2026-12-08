"""Degrau 1, passo s07: MANIFESTO.tsv (caminho relativo, tamanho em bytes e SHA-256) de tudo o que o degrau gravou em
`chuva/degrau1/` e `codigo/degrau1/` (sem __pycache__).

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B s07_manifesto.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import deg1_lib as dl  # noqa: E402

linhas = ["caminho\tbytes\tsha256"]
for raiz in (dl.D1, dl.D1COD):
    for p in sorted(raiz.rglob("*")):
        if p.is_dir() or "__pycache__" in p.parts or p.name == "MANIFESTO.tsv":
            continue
        rel = p.relative_to(dl.JG).as_posix()
        linhas.append(f"{rel}\t{p.stat().st_size}\t{dl.sha256(p)}")
(dl.D1 / "MANIFESTO.tsv").write_text("\n".join(linhas) + "\n", encoding="utf-8")
print(len(linhas) - 1, "arquivos no manifesto")
