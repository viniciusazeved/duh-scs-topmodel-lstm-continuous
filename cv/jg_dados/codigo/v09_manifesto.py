"""Etapa 3, passo v09: MANIFESTO.tsv da pasta ../chuva (caminho relativo, tamanho e SHA-256 de cada arquivo, exceto o
próprio manifesto). Rodar por último.

    ..\\ambiente\\.venv\\Scripts\\python.exe -I v09_manifesto.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chuva_comum import CHUVA, agora_local, sha256  # noqa: E402


def main() -> None:
    linhas = ["arquivo\tbytes\tsha256"]
    for p in sorted(CHUVA.rglob("*")):
        if p.is_file() and p.name != "MANIFESTO.tsv":
            linhas.append(f"{p.relative_to(CHUVA).as_posix()}\t{p.stat().st_size}\t{sha256(p)}")
    (CHUVA / "MANIFESTO.tsv").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f"ok {len(linhas) - 1} arquivos {agora_local()}")


if __name__ == "__main__":
    main()
