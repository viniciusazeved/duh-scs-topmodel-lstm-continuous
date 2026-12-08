"""V2c_P, w09: MANIFESTO.tsv (caminho, bytes, SHA-256) de ../../chuva_v2c/, ../../dataset_v2c/ e desta pasta, no
formato do v09 e do d07 do Preto. Rodar por último.

    ..\\..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w09_manifesto.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chuva_comum import CHUVA_V2C, COD, PRETO, sha256  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
agora = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
for raiz in (CHUVA_V2C, PRETO / "dataset_v2c", COD):
    linhas = [f"# MANIFESTO gerado em {agora} por w09_manifesto.py", "caminho\tbytes\tsha256"]
    for p in sorted(raiz.rglob("*")):
        if p.is_file() and p.name != "MANIFESTO.tsv" and "__pycache__" not in p.parts:
            linhas.append(f"{p.relative_to(raiz).as_posix()}\t{p.stat().st_size}\t{sha256(p)}")
    (raiz / "MANIFESTO.tsv").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(raiz, len(linhas) - 2, "arquivos")
