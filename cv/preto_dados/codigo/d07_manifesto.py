"""d07: MANIFESTO.tsv (caminho, bytes, SHA-256) de ../dataset/ e desta pasta, no formato do v09 da etapa 3.
Base: jg_dados/codigo/d07_manifesto.py (cópia em origem/jg_d07_manifesto.py). Os de ../estaticos/, ../forcantes/,
../chuva/ e ../pulsos/ não são tocados. O MANIFESTO.tsv desta pasta é regravado com todos os arquivos (etapas 1 a 4);
o SHA-256 da versão anterior fica registrado no LEIA-ME desta pasta, seção da etapa 4. Rodar por último.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B d07_manifesto.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dataset_lib as L  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
agora = L.agora_local()
for raiz in (L.DATASET, L.COD):
    linhas = [f"# MANIFESTO gerado em {agora} por d07_manifesto.py", "caminho\tbytes\tsha256"]
    for p in sorted(raiz.rglob("*")):
        if p.is_file() and p.name != "MANIFESTO.tsv" and "__pycache__" not in p.parts:
            linhas.append(f"{p.relative_to(raiz).as_posix()}\t{p.stat().st_size}\t{L.sha256(p)}")
    (raiz / "MANIFESTO.tsv").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(raiz, len(linhas) - 2, "arquivos")
