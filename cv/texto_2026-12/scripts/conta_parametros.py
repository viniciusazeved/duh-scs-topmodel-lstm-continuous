"""Conta os parametros de cada configuracao com o codigo da grade (grade_cv_p1/vendor + models_ext), em CPU.

Instancia os modelos com os estaticos do h5 de um fold de cada bacia (so leitura) e grava
../numeros_parametros.json. Uso: CUDA_VISIBLE_DEVICES= python -B conta_parametros.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path

GRADE = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao\grade_cv_p1")
sys.path.insert(0, str(GRADE / "vendor"))
sys.path.insert(1, str(GRADE))
import h5py  # noqa: E402
import torch  # noqa: E402
from models_ext import create_model_ext  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
NV = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
H5 = {"preto": NV / "preto_dados/dataset_v2c/folds/fold_2021.h5", "jg": NV / "jg_dados/dataset_v2c3/folds/fold_2017.h5"}
CONFIGS = {
    "LSTM_Lumped_CalOnly": "lstm_lumped_calonly", "LSTM_Lumped_RainOnly": "lstm_lumped_rainonly",
    "LSTM_Lumped": "lstm_lumped_wmean", "LSTM": "lstm", "LSTM_PET": "lstm_pet", "LSTM_PETdist": "lstm_petdist",
    "LSTM_DUH": "lstm_duh_base", "LSTM_DUH_Fixed": "lstm_duh_base_fixed", "LSTM_DUH_SCS": "lstm_duh_base_scs",
    "LSTM_DUH_SCS_PeOnly": "lstm_duh_base_scs_peonly", "LSTM_DUH_Topmodel": "lstm_duh_base_topmodel",
    "LSTM_DUH_Topmodel_PeOnly": "lstm_duh_base_topmodel_peonly",
    "LSTM_DUH_Topmodel_PeDist": "lstm_duh_base_topmodel_pedist",
    "LSTM_DUH_Topmodel_Baseflow": "lstm_duh_base_topmodel_baseflow",
    "Phys_DUH_SCS": "phys_duh_base_scs", "Phys_DUH_Topmodel": "phys_duh_base_topmodel",
}
out = {"gerado_em": datetime.now().astimezone().isoformat(timespec="seconds"), "script": str(Path(__file__).resolve())}
for bacia, h5 in H5.items():
    with h5py.File(h5, "r") as f:
        o = f["ottobacia"]
        kw = dict(cn_values=torch.tensor(o["cn_2022"][:]), tc_base_values=torch.tensor(o["tc_base_h"][:]),
                  tc_manning_values=torch.tensor(o["tc_manning_h"][:]), area_km2=torch.tensor(o["area_km2"][:]),
                  twi_dist=torch.tensor(o["twi_dist"][:]), twi_centers=torch.tensor(o["twi_centers"][:]),
                  twi_mean=torch.tensor(o["twi_mean"][:]))
    res = {"n_unidades": int(len(kw["cn_values"]))}
    for nome, mt in CONFIGS.items():
        torch.manual_seed(0)
        m = create_model_ext(mt, **kw, hidden_size=64, num_layers=2, dropout=0.1, horizon=1, device="cpu")
        tot = sum(p.numel() for p in m.parameters())
        fis = sum(p.numel() for n, p in m.named_parameters() if not (n.startswith("lstm.") or n.startswith("decoder.")))
        res[nome] = {"total": int(tot), "fisicos_e_outros": int(fis),
                     "nomes_fisicos": [n for n, _ in m.named_parameters() if not (n.startswith("lstm.") or n.startswith("decoder."))]}
        print(bacia, nome, tot, fis)
    out[bacia] = res
(Path(__file__).resolve().parent.parent / "numeros_parametros.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
