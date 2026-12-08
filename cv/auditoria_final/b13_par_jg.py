"""b13: par 02248005 x 02248110 nos dias comuns; razão da cópia da ANA do 02248005 na etapa 3 (relato do item h)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import comum as C

b = C.bacia_jg()
rede = C.le_rede(b.rede_final)
a = rede["02248005"]; c = rede["02248110"]
m = a.notna() & c.notna()
for y in range(2016, 2024):
    k = m & (rede.index.year == y)
    if k.sum():
        print(y, "dias comuns", int(k.sum()), "02248005", round(float(a[k].sum()), 1), "02248110", round(float(c[k].sum()), 1),
              "razão", round(float(a[k].sum() / c[k].sum()), 2), "r", round(float(np.corrcoef(a[k], c[k])[0, 1]), 3))
e3 = pd.read_csv(C.NV / "jg_dados/chuva/convencionais_deixa_um_fora_62776800.csv", dtype={"codigo": str})
print("etapa 3 (cópia da ANA), razão deixa um fora:")
print(e3[e3.codigo.isin(["02248005", "02248110", "02148043"])].to_string(index=False))
# cópia da ANA do 02248005: soma anual e dias, contra a do SIBH
ana = pd.read_parquet(C.NV / "jg_dados/chuva/postos/postos_series_62776800.parquet")
ana["codigo"] = ana["codigo"].astype(str)
x = ana[ana.codigo == "02248005"].copy(); x["data"] = pd.to_datetime(x["data"])
x = x.set_index("data")["chuva_mm"].sort_index()
x = x[~x.index.duplicated()]
for y in range(2016, 2024):
    k = (x.index.year == y) & x.notna()
    s2 = a[(a.index.year == y) & a.notna()]
    print(y, "ANA dias", int(k.sum()), "soma", round(float(x[k].sum()), 1), "| SIBH dias", int(s2.size), "soma", round(float(s2.sum()), 1))
