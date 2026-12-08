"""Estrutura de estáticos, forçantes e gpkg (somente leitura)."""
from pathlib import Path
import h5py
import pandas as pd
import pyogrio

NV = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
for a in [NV / "jg_dados/estaticos/estaticos_62776800.h5", NV / "preto_dados/estaticos/estaticos_58585000.h5",
          NV / "jg_dados/forcantes/forcantes_62776800.h5", NV / "preto_dados/forcantes/forcantes_58585000.h5"]:
    print("=" * 80)
    print(a)
    with h5py.File(a, "r") as f:
        for k, v in f.attrs.items():
            print(f"  attr {k}: {str(v)[:250]}")
        def vis(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  DS {name}: shape={obj.shape} dtype={obj.dtype}")
                for k, v in obj.attrs.items():
                    print(f"     attr {k}: {str(v)[:200]}")
        f.visititems(vis)
for g in [NV / "jg_dados/estaticos/ottobacias_62776800.gpkg", NV / "preto_dados/estaticos/ottobacias_58585000.gpkg"]:
    print("=" * 80)
    print(g)
    print(pyogrio.list_layers(g))
    info = pyogrio.read_info(g)
    print(info)
    gdf = pyogrio.read_dataframe(g)
    print(gdf.crs)
    print(gdf.head())
    print(gdf.columns.tolist())
