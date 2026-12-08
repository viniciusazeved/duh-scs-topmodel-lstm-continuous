"""Estrutura dos folds e do h5 base (somente leitura)."""
from pathlib import Path
import h5py

NV = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
arqs = [
    NV / "jg_dados/dataset_v2c3/dataset_62776800_v2.h5",
    NV / "jg_dados/dataset_v2c3/folds/fold_2020.h5",
    NV / "preto_dados/dataset_v2c/dataset_58585000_v2.h5",
    NV / "preto_dados/dataset_v2c/folds/fold_2024.h5",
]
for a in arqs:
    print("=" * 100)
    print(a)
    with h5py.File(a, "r") as f:
        for k, v in f.attrs.items():
            s = str(v)
            print(f"  attr {k}: {s[:300]}")
        def vis(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  DS {name}: shape={obj.shape} dtype={obj.dtype}")
                for k, v in obj.attrs.items():
                    s = str(v)
                    print(f"     attr {k}: {s[:200]}")
            else:
                print(f"  GRP {name}")
                for k, v in obj.attrs.items():
                    s = str(v)
                    print(f"     gattr {k}: {s[:200]}")
        f.visititems(vis)
