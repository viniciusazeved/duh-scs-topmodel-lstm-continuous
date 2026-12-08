"""Etapa 1, passo 5 do pedido: copia sem alteracao, para nova_versao/preto_dados, o npz do TWI corrigido do Preto
(d2082522...) e o h5 V2 do P1, com o SHA-256 da origem e da copia (criterio 5a). Copia tambem o twi_verif.json que
acompanha o npz, para registro."""
from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estaticos_lib as L  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
DEST = L.RAIZ / "preto_dados"
DEST.mkdir(parents=True, exist_ok=True)
FONTES = [
    (Path(r"D:\Artigo_JOH\artigo_simulacao\zenodo_v110\_inventario_2026-10-14\lacuna_2\twi_attrs_corrigido_percentual.npz"),
     "twi_attrs_58585000_corrigido_percentual.npz", "TWI do Preto com a declividade em porcentagem tratada certo (gerado por twi_verif.py)"),
    (Path(r"D:\Artigo_JOH\artigo_simulacao\zenodo_v110\_inventario_2026-10-14\lacuna_2\twi_verif.json"),
     "twi_verif_58585000.json", "saida de conferencia do twi_verif.py que gerou o npz"),
    (Path(r"D:\Tese\experimentos\chuva_qc\saida\dataset_58585000_telemqc.h5"),
     "dataset_58585000_telemqc.h5", "h5 do P1 com a chuva corrigida V2 (sem TWI dentro; o treinador le o TWI do npz)"),
]
linhas = ["| Cópia | O que é | Origem | SHA-256 da origem | Cópia igual |", "|---|---|---|---|---|"]
for src, nome, desc in FONTES:
    dst = DEST / nome
    shutil.copy2(src, dst)
    hs, hd = L.sha256(src), L.sha256(dst)
    linhas.append(f"| `{nome}` | {desc} | `{src}` | `{hs}` | {'sim' if hs == hd else 'NÃO'} |")
    print(nome, hs[:16], hs == hd)
(DEST / "COPIAS.md").write_text(
    f"# Cópias sem alteração\n\nFeitas em {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')} por "
    "`jg_dados/codigo/p01_copia_preto.py`.\n\n" + "\n".join(linhas) + "\n", encoding="utf-8")
print("ok")
