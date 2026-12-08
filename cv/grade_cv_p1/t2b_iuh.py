"""T2b: fracao da massa do IUH de cada unidade dentro da janela de 240 h.

Usa a DUHLayer congelada do vendor (compute_iuh), em CPU, com tc_scale fixo
(learnable=False -> buffer _tc_scale_fixed) para cada valor de s_tc. sigma = 3 h
(valor inicial do codigo, l. 184/188). Tc em horas (ottobacia/tc_base_h do h5),
como em AblationDataset (21_train.py l. 81) e dataset.py (l. 67), dt = 1 h.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "vendor"))
import h5py
import numpy as np
import pandas as pd
import torch
from ttd_scs_lstm.models.models import DUHLayer

BASE = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
FOLDS = {
    "Preto": BASE + r"\preto_dados\dataset_v2c\folds\fold_2021.h5",
    "Jacare-Guacu": BASE + r"\jg_dados\dataset_v2c3\folds\fold_2017.h5",
}
S_TC = [1.0, 2.0, 2.8, 5.0]
JANELA = 240
OUT = BASE + r"\grade_cv_p1\resultados\t2b"
os.makedirs(OUT, exist_ok=True)

linhas = []
for bacia, path in FOLDS.items():
    with h5py.File(path, "r") as f:
        g = f["ottobacia"]
        area = torch.tensor(g["area_km2"][:], dtype=torch.float32)
        cob = [c.decode() if isinstance(c, bytes) else str(c) for c in g["cobacia"][:]]
        tcs = {"base": torch.tensor(g["tc_base_h"][:], dtype=torch.float32),
               "manning": torch.tensor(g["tc_manning_h"][:], dtype=torch.float32)}
    for tc_tipo, tc in tcs.items():
        # padrao do treinador: DUHLayer(tc_values, area_km2, learnable=...), n_bins default 120
        layer = DUHLayer(tc, area, learnable=False)
        nb = layer.n_bins
        for s in S_TC:
            layer._tc_scale_fixed.fill_(s)
            with torch.no_grad():
                iuh = layer.compute_iuh().numpy().astype(np.float64)  # normalizado nos n_bins
                # massa antes do corte pela normalizacao: mesmos pesos, soma bruta na grade infinita
                tc_s = (tc * s).numpy().astype(np.float64)[:, None]
                t_full = np.arange(0, 4000)[None, :].astype(np.float64)
                w_full = np.exp(-0.5 * ((t_full - tc_s) / (3.0 + 1e-6)) ** 2)
                w_in = w_full[:, :nb]
                massa_nbins = w_in.sum(1) / w_full.sum(1)
            fr240 = iuh[:, :JANELA].sum(1) if nb >= JANELA else iuh.sum(1)
            # fracao dentro de 240 h em relacao a massa total da gaussiana (sem normalizar nos n_bins)
            fr240_total = w_full[:, :JANELA].sum(1) / w_full.sum(1)
            for i in range(len(tc)):
                linhas.append(dict(bacia=bacia, tc_tipo=tc_tipo, s_tc=s, cobacia=cob[i],
                                   area_km2=float(area[i]), tc_h=float(tc[i]), tc_efetivo_h=float(tc_s[i, 0]),
                                   n_bins=nb, frac_240h=float(fr240[i]),
                                   frac_240h_massa_total=float(fr240_total[i]),
                                   massa_dentro_n_bins=float(massa_nbins[i]),
                                   pico=float(iuh[i].max()), t_pico_h=int(iuh[i].argmax())))
df = pd.DataFrame(linhas)
df.to_csv(OUT + r"\t2b_iuh.csv", index=False)

def resumo(d):
    return pd.Series(dict(n_unid=len(d), n_bins=int(d.n_bins.iloc[0]), min=d.frac_240h.min(),
                          mediana=d.frac_240h.median(), max=d.frac_240h.max(),
                          abaixo_099=int((d.frac_240h < 0.99).sum()), abaixo_095=int((d.frac_240h < 0.95).sum()),
                          min_massa_n_bins=d.massa_dentro_n_bins.min(), tc_max_h=d.tc_h.max(),
                          tc_efetivo_max_h=d.tc_efetivo_h.max()))
res = df.groupby(["tc_tipo", "bacia", "s_tc"]).apply(resumo, include_groups=False).reset_index()
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res.to_string())
res.to_csv(OUT + r"\t2b_resumo.csv", index=False)
# unidades mais criticas (base, s=2.8)
for b in FOLDS:
    d = df[(df.bacia == b) & (df.tc_tipo == "base") & (df.s_tc == 2.8)].nsmallest(5, "frac_240h")
    print(b); print(d[["cobacia", "area_km2", "tc_h", "tc_efetivo_h", "n_bins", "frac_240h", "massa_dentro_n_bins"]].to_string())
