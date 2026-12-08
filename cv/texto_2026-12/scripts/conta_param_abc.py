#!/usr/bin/env python
"""Conta os parametros das cinco redes do ABC (backbones.py da grade, so leitura), com 3 canais,
horizonte 1 e lookback 240, como em treinar_abc.py (make_backbone(a.model, 3, H=1, L=240)).
Uso: python -B scripts/conta_param_abc.py
"""
import sys
from pathlib import Path

ABC = Path(__file__).resolve().parents[2] / "grade_cv_p1" / "abc"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ABC))
from backbones import make_backbone, n_params  # noqa: E402

for rede in ["lstm", "gru", "transformer", "mlp", "dlinear"]:
    print(rede, n_params(make_backbone(rede, 3, H=1, L=240)))
