"""Etapa 2 do Preto, f07: MANIFESTO.tsv (caminho, bytes, SHA-256) de ../forcantes/ e desta pasta, no formato do e07 da
etapa 1. O de ../estaticos/ nao e tocado. O MANIFESTO.tsv desta pasta e regravado com todos os arquivos (etapas 1 e
2); o SHA-256 da versao da etapa 1 fica registrado no LEIA-ME da etapa 2."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
agora = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
for raiz in (L.PRETO / "forcantes", L.PRETO / "codigo"):
    linhas = [f"# MANIFESTO gerado em {agora} por f07_manifesto.py", "caminho\tbytes\tsha256"]
    for p in sorted(raiz.rglob("*")):
        if p.is_file() and p.name != "MANIFESTO.tsv" and "__pycache__" not in p.parts:
            linhas.append(f"{p.relative_to(raiz).as_posix()}\t{p.stat().st_size}\t{L.sha256(p)}")
    (raiz / "MANIFESTO.tsv").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(raiz, len(linhas) - 2, "arquivos")
