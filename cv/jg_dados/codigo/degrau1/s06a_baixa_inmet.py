"""Degrau 1, passo s06a: só o download dos arquivos anuais do INMET (2016 a 2023) para a pasta do scratchpad, com a
mesma função `baixa` do s06 (até 3 tentativas). O s06 reaproveita o que já estiver baixado.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B s06a_baixa_inmet.py <pasta_zip_no_scratchpad>
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import deg1_lib as dl  # noqa: E402
from s06_inmet import ANOS, baixa  # noqa: E402

dl.inicia_log("s06a")
pasta = Path(sys.argv[1])
pasta.mkdir(parents=True, exist_ok=True)
for ano in ANOS:
    print(ano, baixa(ano, pasta), dl.agora_local())
