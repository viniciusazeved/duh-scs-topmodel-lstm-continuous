"""V2c, passo w09: MANIFESTO.tsv (caminho, bytes, SHA-256) de ../../chuva/v2c/ e desta pasta (codigo/v2c/).
Cópia para a V2c3: ../../chuva/v2c3/ e codigo/v2c3/.
Os de dataset_v2c/ e dataset_s2/ saem do etapa4/d07_manifesto.py.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w09_manifesto.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import v2c_lib as vl  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
for raiz in (vl.V2C3, vl.V2C_COD):                     # V2c3: chuva/v2c3/ e codigo/v2c3/
    linhas = [f"# MANIFESTO gerado em {vl.agora_local()} por w09_manifesto.py", "caminho\tbytes\tsha256"]
    for p in sorted(raiz.rglob("*")):
        if p.is_file() and p.name != "MANIFESTO.tsv" and "__pycache__" not in p.parts:
            linhas.append(f"{p.relative_to(raiz).as_posix()}\t{p.stat().st_size}\t{vl.sha256(p)}")
    (raiz / "MANIFESTO.tsv").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(raiz, len(linhas) - 2, "arquivos")
