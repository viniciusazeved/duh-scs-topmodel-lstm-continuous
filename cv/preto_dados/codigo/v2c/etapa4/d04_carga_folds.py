"""d04: checagem de carga dos folds do Preto (critérios 4.1 a 4.5 de ../dataset/CRITERIOS_ETAPA4.md).
Base: jg_dados/codigo/d04_carga_folds.py (cópia em origem/jg_d04_carga_folds.py), com 182 unidades e os folds de 2021 a
2025.

Usa a classe AblationDataset do próprio treinador (origem/21_train.py, cópia sem edição do piloto_ssm/train.py,
carregado como módulo, com DEVICE trocado para CPU) e a fábrica create_model do pacote do P1 (vendor/ttd_scs_lstm,
cópia sem edição do vendor do mclstm_p3). Em cada fold: carrega os três splits com lookback 240 e horizonte 1, confere
o número de janelas válidas contra uma contagem independente e contra as horas com vazão do split, e faz forward em CPU
com pesos aleatórios (semente 42), sem treino, de `lstm` e `lstm_duh_base_topmodel_peonly`, mais a perda do
train_epoch e um backward (sem passo do otimizador). Controle: o mesmo no fold_2022 da tese (só leitura).
Saída: ../dataset/relatorio_d04_carga.json.

    ..\\..\\ambiente\\.venv\\Scripts\\python.exe -I -B d04_carga_folds.py

Cópia para a V2c_P (codigo/v2c/etapa4/, critério 1.3 de ../../../chuva_v2c/CRITERIOS_V2C_P.md): --saida (pasta dos
folds e do relatório) vira parâmetro; o treinador (origem/21_train.py) e o pacote do P1 (vendor/) seguem lidos da
pasta codigo/ da etapa 4; --log dá o sufixo do log.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

COD = Path(__file__).resolve().parents[2]       # V2c_P: a pasta codigo/ da etapa 4 (origem/ e vendor/, só leitura)
sys.path.insert(0, str(COD / "vendor"))          # ttd_scs_lstm (pacote do P1)
sys.path.insert(0, str(Path(__file__).resolve().parent))   # V2c_P: o dataset_lib copiado

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import dataset_lib as L  # noqa: E402

ap = argparse.ArgumentParser()                    # V2c_P
ap.add_argument("--saida", required=True)
ap.add_argument("--log", default="")
args = ap.parse_args()
L.configura(L.CHUVA_H5, Path(args.saida))
L.inicia_log("d04" + args.log)

spec = importlib.util.spec_from_file_location("treinador_p1_copia", COD / "origem" / "21_train.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
tr.DEVICE = torch.device("cpu")                  # critério 4.1: o dataset do treinador em CPU
import ttd_scs_lstm  # noqa: E402
from ttd_scs_lstm.models.models import _load_twi_attrs, create_model  # noqa: E402

assert Path(ttd_scs_lstm.__file__).resolve().is_relative_to(COD / "vendor"), "ttd_scs_lstm não veio do vendor"
torch.set_num_threads(max(1, torch.get_num_threads()))
LOOKBACK, HORIZON, LOTE = 240, 1, 64
N_OTTO = 182
MODELOS = ["lstm", "lstm_duh_base_topmodel_peonly"]
CFG = {"hidden_size": 64, "num_layers": 2, "dropout": 0.1, "horizon": HORIZON}
P1_PARAMETROS = {"lstm": 117633, "lstm_duh_base_topmodel_peonly": 117895}   # controle na JG (critério 4.4)
rel = {"script": "d04_carga_folds.py", "rodado_em": L.agora_local(), "convencao": "utc",
       "criterios_sha256": L.sha_criterios(), "torch": torch.__version__,
       "treinador": {"arquivo": "origem/21_train.py", "sha256": L.sha256(COD / "origem" / "21_train.py")},
       "pacote_p1": str(Path(ttd_scs_lstm.__file__).resolve().parent),
       "lookback": LOOKBACK, "horizon": HORIZON, "lote": LOTE, "modelos": MODELOS, "config": CFG,
       "folds": {}, "controle_p1": {}}


def contagem_independente(ds) -> tuple[np.ndarray, int]:
    """Alvos válidos pela regra do AblationDataset, por soma acumulada de horas com NaN na chuva."""
    q, p = ds.streamflow, ds.precip
    nan_h = np.isnan(p).any(axis=1).astype(np.int64)
    cs = np.concatenate([[0], np.cumsum(nan_h)])
    t = np.arange(LOOKBACK, len(q) - HORIZON + 1)
    ok = np.ones(len(t), bool)
    for h in range(HORIZON):
        ok &= np.isfinite(q[t + h])
    ok &= (cs[t] - cs[t - LOOKBACK]) == 0
    return t[ok] - LOOKBACK, int(ok.sum())


def chama(model, b):
    pet = b.get("pet")
    if pet is not None and (hasattr(model, "topmodel") or getattr(model, "use_pet", False)):
        return model(b["precip"], b["hour"], b["month"], pet=pet)
    return model(b["precip"], b["hour"], b["month"])


def forward_e_backward(ds_tr, ds_te, static, twi=None) -> dict:
    out = {}
    rng = np.random.default_rng(42)
    lotes = {"test": np.sort(rng.choice(ds_te.valid_indices, LOTE, replace=False)),
             "train": np.sort(rng.choice(ds_tr.valid_indices, LOTE, replace=False))}
    for mt in MODELOS:
        torch.manual_seed(42)
        tw = twi or {}
        model = create_model(mt, cn_values=static["cn_values"], tc_base_values=static["tc_base_values"],
                             tc_manning_values=static["tc_manning_values"], area_km2=static["area_km2"],
                             twi_dist=tw.get("twi_dist", static.get("twi_dist")),
                             twi_centers=tw.get("twi_centers", static.get("twi_centers")),
                             twi_mean=tw.get("twi_mean", static.get("twi_mean")), device="cpu", **CFG)
        r = {"nome": model.name, "parametros": int(sum(p.numel() for p in model.parameters())),
             "usa_pet": bool(hasattr(model, "topmodel") or getattr(model, "use_pet", False))}
        if hasattr(model, "duh"):
            r["duh_n_bins"] = int(model.duh.n_bins)
        model.eval()
        for nome, starts in lotes.items():
            ds = ds_te if nome == "test" else ds_tr
            b = ds.collate(list(map(int, starts)))
            t0 = time.perf_counter()
            with torch.no_grad():
                o = chama(model, b)
            r[f"forward_{nome}"] = {"segundos": round(time.perf_counter() - t0, 3),
                                    "forma_pred": list(o["pred"].shape), "forma_pred_exp": list(o["pred_exp"].shape),
                                    "pred_finito": bool(torch.isfinite(o["pred"]).all()),
                                    "pred_exp_finito": bool(torch.isfinite(o["pred_exp"]).all()),
                                    "pred_exp_min": float(o["pred_exp"].min()), "pred_exp_max": float(o["pred_exp"].max()),
                                    "alvo_finito": bool(torch.isfinite(b["target"]).all()),
                                    "pet_no_lote": "pet" in b}
        # perda do train_epoch e backward num lote de treino
        model.train()
        b = ds_tr.collate(list(map(int, lotes["train"])))
        model.zero_grad()
        o = chama(model, b)
        target = b["target"]
        loss = F.mse_loss(o["pred"], torch.log1p(target)) + F.mse_loss(torch.expm1(F.relu(o["pred"])), target) * 0.01
        loss.backward()
        params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        r["perda_treino"] = float(loss)
        r["perda_finita"] = bool(torch.isfinite(loss))
        r["parametros_com_gradiente"] = int(sum(p.grad is not None for _, p in params))
        r["parametros_sem_gradiente"] = int(sum(p.grad is None for _, p in params))
        r["nomes_sem_gradiente"] = [n for n, p in params if p.grad is None]
        r["gradientes_finitos"] = bool(all(torch.isfinite(p.grad).all() for _, p in params if p.grad is not None))
        r["passa"] = bool(all(r[f"forward_{n}"]["pred_finito"] and r[f"forward_{n}"]["pred_exp_finito"]
                              and r[f"forward_{n}"]["forma_pred"] == [LOTE, HORIZON]
                              and r[f"forward_{n}"]["forma_pred_exp"] == [LOTE, HORIZON] for n in lotes)
                          and r["perda_finita"] and r["gradientes_finitos"])
        out[mt] = r
        print(f"   {mt}: {r['nome']} | {r['parametros']} parametros | bins {r.get('duh_n_bins')} | perda "
              f"{r['perda_treino']:.4f} | sem gradiente {r['nomes_sem_gradiente']} | passa {r['passa']}")
    return out


def carrega(arq: Path, conferir_vazao: bool) -> tuple[dict, dict]:
    dss, info = {}, {}
    for s in ("train", "val", "test"):
        t0 = time.perf_counter()
        ds = tr.AblationDataset(arq, s, lookback=LOOKBACK, horizon=HORIZON)
        seg = time.perf_counter() - t0
        idx_ind, n_ind = contagem_independente(ds)
        mesmo_conjunto = bool(len(idx_ind) == len(ds.valid_indices) and (idx_ind == ds.valid_indices).all())
        d = {"segundos_carga": round(seg, 2), "horas": int(len(ds.streamflow)),
             "janelas_validas": int(len(ds)), "contagem_independente": n_ind, "mesmo_conjunto": mesmo_conjunto,
             "horas_com_vazao": int(np.isfinite(ds.streamflow).sum())}
        if conferir_vazao:
            with h5py.File(arq, "r") as f:
                sm = f[f"{s}/split_mask"][:].astype(bool)
            d["horas_com_vazao_nos_anos_do_split"] = int(np.isfinite(ds.streamflow[sm]).sum())
            d["vazao_fora_dos_anos_do_split"] = int(np.isfinite(ds.streamflow[~sm]).sum())
            d["passa"] = bool(mesmo_conjunto and len(ds) == n_ind == d["horas_com_vazao_nos_anos_do_split"]
                              and d["vazao_fora_dos_anos_do_split"] == 0)
        else:
            d["horas_com_vazao_sem_janela"] = d["horas_com_vazao"] - int(len(ds))
            d["passa"] = mesmo_conjunto and len(ds) == n_ind
        dss[s] = ds
        info[s] = d
        print(f"   {s}: {d['janelas_validas']} janelas | independente {n_ind} | vazao {d['horas_com_vazao']} | "
              f"{seg:.1f} s | passa {d['passa']}")
    return dss, info


for y in L.ANOS_VAZAO:
    arq = L.FOLDS / f"fold_{y}.h5"
    print(f"fold {y}: {arq.name}")
    dss, info = carrega(arq, conferir_vazao=True)
    st = dss["train"].get_static_features()
    with h5py.File(arq, "r") as f:
        twi_h5 = f["ottobacia/twi_dist"][:]
    info["estaticos"] = {"n_otto": int(st["n_otto"]), "tem_twi": "twi_dist" in st,
                         "twi_igual_ao_h5": bool("twi_dist" in st and np.array_equal(st["twi_dist"].numpy(), twi_h5))}
    info["estaticos"]["passa"] = bool(st["n_otto"] == N_OTTO and info["estaticos"]["twi_igual_ao_h5"])
    info["modelos"] = forward_e_backward(dss["train"], dss["test"], st)
    info["passa"] = bool(all(info[s]["passa"] for s in ("train", "val", "test")) and info["estaticos"]["passa"]
                         and all(v["passa"] for v in info["modelos"].values()))
    rel["folds"][str(y)] = info
    del dss

print("controle: fold_2022 da tese (cv_anual, so leitura)")
dss, info = carrega(L.PRETO_FOLD_CONTROLE, conferir_vazao=False)
st = dss["train"].get_static_features()
td, tc, tm = _load_twi_attrs(npz_path=str(L.PRETO_TWI_NPZ))
info["estaticos"] = {"n_otto": int(st["n_otto"]), "tem_twi_no_h5": "twi_dist" in st,
                     "twi_do_npz": {"arquivo": L.PRETO_TWI_NPZ.name, "sha256": L.sha256(L.PRETO_TWI_NPZ),
                                    "forma": list(td.shape)}}
info["modelos"] = forward_e_backward(dss["train"], dss["test"], st,
                                     twi={"twi_dist": td, "twi_centers": tc, "twi_mean": tm})
info["parametros_iguais_aos_da_jg"] = bool(all(info["modelos"][m]["parametros"] == P1_PARAMETROS[m] for m in MODELOS))
info["passa"] = bool(all(info[s]["passa"] for s in ("train", "val", "test"))
                     and all(v["passa"] for v in info["modelos"].values()) and info["parametros_iguais_aos_da_jg"])
rel["controle_p1"] = {"arquivo": str(L.PRETO_FOLD_CONTROLE), "sha256": L.sha256(L.PRETO_FOLD_CONTROLE), **info}
par = {m: sorted({rel["folds"][str(y)]["modelos"][m]["parametros"] for y in L.ANOS_VAZAO}) for m in MODELOS}
rel["parametros_com_182_unidades"] = par
rel["parametros_controle_245"] = {m: info["modelos"][m]["parametros"] for m in MODELOS}
rel["passa"] = bool(all(v["passa"] for v in rel["folds"].values()) and rel["controle_p1"]["passa"])
L.grava_json(L.SAIDA / "relatorio_d04_carga.json", rel)
print("parametros com 182 unidades:", par, "| controle 245:", rel["parametros_controle_245"])
print("passa geral:", rel["passa"])
