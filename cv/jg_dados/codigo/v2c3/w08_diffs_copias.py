"""V2c3, passo w08: diff de cada cópia contra a origem em `../v2c/` (item 1.3 do `../../chuva/v2c3/CRITERIOS_V2C3.md`).
Código novo da V2c3. Grava `DIFF_<arquivo>.txt` nesta pasta e `etapa4/DIFF_copia_v2c_<arquivo>.txt` (vazios quando a
cópia é igual), e confere o SHA-256 de origem contra o `COPIA_ORIGEM.tsv`.

    ..\\..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B w08_diffs_copias.py
"""

from __future__ import annotations

import difflib
import hashlib
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
ORIG = AQUI.parent / "v2c"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    copia = {}
    for linha in (AQUI / "COPIA_ORIGEM.tsv").read_text(encoding="utf-8").splitlines()[2:]:
        dest, orig, h0, h1 = linha.split("\t")
        copia[dest] = (orig, h0, h1)
    out = {}
    for dest, (orig, h0, _) in copia.items():
        a, b = ORIG / dest, AQUI / dest
        dif = list(difflib.unified_diff(a.read_text(encoding="utf-8").splitlines(keepends=True),
                                        b.read_text(encoding="utf-8").splitlines(keepends=True),
                                        fromfile=f"codigo/v2c/{dest}", tofile=f"codigo/v2c3/{dest}"))
        nome = (AQUI / dest).parent / (("DIFF_copia_v2c_" if dest.startswith("etapa4/") else "DIFF_") + Path(dest).stem + ".txt")
        nome.write_text("".join(dif), encoding="utf-8")
        out[dest] = {"origem": orig, "sha256_origem_agora": sha(a), "sha256_origem_no_ato": h0,
                     "origem_nao_mudou": sha(a) == h0, "sha256_copia": sha(b), "igual_a_origem": sha(a) == sha(b),
                     "linhas_mudadas": sum(1 for x in dif if x[:1] in "+-" and x[:3] not in ("+++", "---")),
                     "diff": str(nome.relative_to(AQUI).as_posix())}
        print(dest, {k: v for k, v in out[dest].items() if k != "origem"})
    (AQUI / "relatorio_w08_diffs.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
