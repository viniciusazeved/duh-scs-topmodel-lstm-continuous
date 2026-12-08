"""Auditoria final: inspeção de estrutura (somente leitura)."""
import sys
from pathlib import Path
import h5py
import numpy as np
import pandas as pd

NV = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
arqs_h5 = [
    NV / "jg_dados/chuva/v2c3/chuva_v2c3_62776800.h5",
    NV / "preto_dados/chuva_v2c/chuva_v2c_58585000.h5",
]
for a in arqs_h5:
    print("=" * 100)
    print(a)
    with h5py.File(a, "r") as f:
        print("attrs do arquivo:")
        for k, v in f.attrs.items():
            s = str(v)
            print(f"  {k}: {s[:600]}{'...' if len(s) > 600 else ''}")
        def vis(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  DS {name}: shape={obj.shape} dtype={obj.dtype} comp={obj.compression}")
                for k, v in obj.attrs.items():
                    s = str(v)
                    print(f"     attr {k}: {s[:300]}")
            else:
                print(f"  GRP {name}")
        f.visititems(vis)

pq = [
    NV / "jg_dados/chuva/v2c3/rede_final_v2c3_62776800.parquet",
    NV / "jg_dados/chuva/v2c3/meta_rede_v2c_62776800.parquet",
    NV / "preto_dados/chuva_v2c/rede_final_v2c_58585000.parquet",
]
for p in pq:
    print("=" * 100)
    print(p)
    df = pd.read_parquet(p)
    print(df.shape)
    print(df.dtypes.head(50))
    print(df.head(5).T.head(60))
    print("index:", type(df.index), df.index[:3], df.index[-3:])
