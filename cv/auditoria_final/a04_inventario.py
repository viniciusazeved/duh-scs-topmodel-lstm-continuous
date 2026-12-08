"""Estrutura do inventário REST da ANA (CaBRA_H) e do inventário do portão (somente leitura)."""
import json
from pathlib import Path
import pandas as pd

p = Path(r"<CABRA_H_ROOT>\data\raw\rest_inventario_por_uf\ana_rest_inventario_RJ.json")
d = json.loads(p.read_text(encoding="utf-8"))
print(type(d))
if isinstance(d, dict):
    print(list(d.keys())[:20])
    for k, v in d.items():
        if isinstance(v, list):
            print(k, len(v))
            print(json.dumps(v[0], ensure_ascii=False)[:1500])
            break
else:
    print(len(d))
    print(json.dumps(d[0], ensure_ascii=False)[:1500])
inv = pd.read_parquet(Path(r"D:\Artigo_JOH\artigo_simulacao\revisao_joh\rodada1_2026-11-17\portao_JG\dados\inventario\inventario_SP_PR.parquet"))
print(inv.shape)
print(inv.columns.tolist())
print(inv.head(2).T)
