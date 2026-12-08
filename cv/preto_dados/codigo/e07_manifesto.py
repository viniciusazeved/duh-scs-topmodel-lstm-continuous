"""Etapa 1 do Preto, passo 7: MANIFESTO.tsv (caminho, bytes, SHA-256) de ../estaticos/ e desta pasta, no formato do
d07 da JG."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
agora = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
for raiz in (L.PRETO / "estaticos", L.PRETO / "codigo"):
    linhas = [f"# MANIFESTO gerado em {agora} por e07_manifesto.py", "caminho\tbytes\tsha256"]
    for p in sorted(raiz.rglob("*")):
        if p.is_file() and p.name != "MANIFESTO.tsv" and "__pycache__" not in p.parts:
            linhas.append(f"{p.relative_to(raiz).as_posix()}\t{p.stat().st_size}\t{L.sha256(p)}")
    (raiz / "MANIFESTO.tsv").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(raiz, len(linhas) - 2, "arquivos")
