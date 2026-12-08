"""Código da nova versão do P1: híbrido diferenciável TOPMODEL e LSTM, simulação horária em duas bacias.

Ao ser importado, o pacote confere o SHA-256 das cópias de `origem/importados` (o pacote do P1,
`ttd_scs_lstm`, e o `gpuq_progress.py`) contra o `ORIGEM.md` e só então põe essa pasta no início do
`sys.path`; uma cópia ausente ou alterada faz a importação falhar (DESENHO_CODIGO.md, seção 1.1).
Mapa dos subpacotes: seção 1.2 do desenho. O que cada tarefa entregou: `LEIA-ME.md` da pasta do modelo.
"""

import logging

from p1nv.origem import preparar_importados

__version__ = "0.1.0"
__all__ = ["DIR_IMPORTADOS", "__version__"]

logging.getLogger(__name__).addHandler(logging.NullHandler())

DIR_IMPORTADOS = preparar_importados()
