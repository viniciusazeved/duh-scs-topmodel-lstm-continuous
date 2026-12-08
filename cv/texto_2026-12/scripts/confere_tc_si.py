"""Confere no h5 base de cada bacia as médias ponderadas pela área do Tc topográfico e do Tc de Manning (S1 do SI).

Uso (de texto_2026-12): D:/TTD_SCS_LSTM/.venv/Scripts/python.exe -I -B scripts/confere_tc_si.py
"""
import h5py
import numpy as np

H5 = {
    "Preto": r"D:\Artigo_JOH\artigo_simulacao\nova_versao\preto_dados\dataset_v2c\dataset_58585000_v2.h5",
    "JG": r"D:\Artigo_JOH\artigo_simulacao\nova_versao\jg_dados\dataset_v2c3\dataset_62776800_v2.h5",
}

for bacia, caminho in H5.items():
    with h5py.File(caminho, "r") as h:
        g = h["ottobacia"]
        area = g["area_km2"][:].astype(float)
        print(bacia, "chaves:", list(g.keys()), "área total %.2f km2, n = %d" % (area.sum(), len(area)))
        for k in g.keys():
            if "tc" in k.lower() or "manning" in k.lower():
                v = g[k][:].astype(float)
                print("  %s: média ponderada %.2f h; mín %.2f; máx %.2f" % (k, np.sum(v * area) / area.sum(), v.min(), v.max()))
