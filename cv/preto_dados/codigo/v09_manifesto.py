"""Etapa 3 do Preto, v09: MANIFESTO.tsv (caminho, bytes, SHA-256) de ../chuva/ e desta pasta, no formato do f07 da
etapa 2. Os de ../estaticos/ e ../forcantes/ não são tocados. O MANIFESTO.tsv desta pasta é regravado com todos os
arquivos (etapas 1 a 3); o SHA-256 da versão anterior fica registrado no LEIA-ME desta pasta, seção da etapa 3.
Rodar por último.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B v09_manifesto.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chuva_comum import CHUVA, COD, sha256  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
agora = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
for raiz in (CHUVA, COD):
    linhas = [f"# MANIFESTO gerado em {agora} por v09_manifesto.py", "caminho\tbytes\tsha256"]
    for p in sorted(raiz.rglob("*")):
        if p.is_file() and p.name != "MANIFESTO.tsv" and "__pycache__" not in p.parts:
            linhas.append(f"{p.relative_to(raiz).as_posix()}\t{p.stat().st_size}\t{sha256(p)}")
    (raiz / "MANIFESTO.tsv").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(raiz, len(linhas) - 2, "arquivos")
