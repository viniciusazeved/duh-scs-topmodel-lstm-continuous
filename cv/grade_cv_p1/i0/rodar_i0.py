"""I0 da nova versão do P1: quanto a previsão do PeOnly depende do estado inicial do TOPMODEL (um checkpoint por chamada).

Adaptado em 02/12/2026 pelo Claude Code (Opus 5.5) do piloto I0 de 18/11/2026
(revisao_joh/rodada1_2026-11-17/piloto_I0/codigo/rodar_i0.py). SÓ INFERÊNCIA, nada de treino. Desvios do piloto e
leitura em i0/LEIA-ME.md.

Para UM checkpoint do LSTM_DUH_Topmodel_PeOnly da grade (bacia, ano de teste, semente):
  1. portão: o evaluate() do treinador da grade (treinar_cv.py), com o déficit inicial padrão (70 mm), contra o
     predictions.npz e o results.json do checkpoint (mesmas janelas, alvos, horários e máscara; |ΔNSE| < 0,0005 nas
     horas pontuadas e em todas; r > 0,9999). Se falhar, PARA antes dos braços (código 2, grava portao_falhou.json);
  2. passada contínua do TOPMODEL com os parâmetros do checkpoint sobre a grade da forçante do fold, de 70 mm no
     início da grade até a última hora com forçante completa; provas contra a camada original: A (trecho de 240 h
     mais chuvoso do teste, a partir de 70 mm) e B (janelas de 240 h a cada 24 h por todo o registro, cada uma a
     partir do estado da passada; com --prova-b-completa, também a B do piloto, a camada num trecho só);
  3. braços, nas mesmas janelas, ordem e lotes de 512 do evaluate():
       padrao        70 mm no início de cada janela (o do treino); tem de ser idêntico, bit a bit, ao evaluate();
       nivel         por unidade, a média do déficit da passada contínua nas horas dos anos de treino do fold;
       transportado  por unidade, o déficit da passada contínua no fim da hora anterior ao início da janela
                     (prova C em todos os lotes);
     mais o controle de 70 mm passados explicitamente, que tem de ser idêntico ao padrao (não é gravado);
  4. grava, em <saida>/<bacia>/fold_<ano>/seed<s>/: predictions_padrao.npz, predictions_nivel.npz e
     predictions_transportado.npz (mesmo formato do predictions.npz do treino), estado_i0.npz (resumo do estado por
     janela e série contínua média) e, POR ÚLTIMO e de forma atômica, i0.json, que é o produto para o executor.

Uso (de dentro de grade_cv_p1, com o python do ambiente da grade, sempre com -B):
  python -B i0/rodar_i0.py --bacia preto --ano 2021 --seed 42                      (runs/ e i0/saida/, padrões)
  python -B i0/rodar_i0.py --bacia preto --ano 2021 --seed 42 --runs runs_teste/t1 --saida runs_teste/i0
Códigos de saída: 0 ok (ou produto já existente, sem --refazer); 2 portão falhou; 3 prova ou controle falhou;
4 código, ambiente ou dado não conferem; 5 checkpoint incompleto (sem .done, results.json ou predictions.npz).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

AQUI = Path(__file__).resolve().parent            # grade_cv_p1/i0
GRADE = AQUI.parent                               # grade_cv_p1
sys.path.insert(0, str(GRADE / "vendor"))         # pacote congelado da grade (mesma ordem do treinar_cv.py)
sys.path.insert(1, str(GRADE))                    # treinar_cv, models_ext e gpuq_progress da grade
sys.path.insert(2, str(AQUI))                     # i0_nucleo

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

import gpuq_progress as progress  # noqa: E402  (o da grade; no-op fora da fila)
import i0_nucleo as nuc  # noqa: E402
import treinar_cv as TR  # noqa: E402  (treinador da grade; só import, nada é alterado)
from models_ext import create_model_ext  # noqa: E402
import ttd_scs_lstm  # noqa: E402
import ttd_scs_lstm.models.models as vendor_models  # noqa: E402
import ttd_scs_lstm.models.topmodel_diff as vendor_topmodel  # noqa: E402

VERSAO = "i0-grade_cv_p1-2026-12-02"
CONFIG = "LSTM_DUH_Topmodel_PeOnly"
MODEL_TYPE = "lstm_duh_base_topmodel_peonly"
NOME_MODELO = "LSTM_DUH_Base_Topmodel_PeOnly"
LOOKBACK, HORIZON, BATCH = 240, 1, 512
NV = Path(r"D:\Artigo_JOH\artigo_simulacao\nova_versao")
PASTA_FOLDS = {"preto": NV / "preto_dados" / "dataset_v2c" / "folds",
               "jg": NV / "jg_dados" / "dataset_v2c3" / "folds"}
ANOS = {"preto": [2021, 2022, 2023, 2024, 2025], "jg": [2017, 2018, 2019, 2020, 2021, 2022, 2023]}
SHA_VENDOR = {"models.py": "20f9a42f9d34ce4b6ffed9f7fc9435df7fff2df6ee0c6d22da50ea544fef4a59",
              "topmodel_diff.py": "e2e166cd4eecd4bf316b608178df5d1761dac87facd8756862b0e0e38b227d6c"}
BRACOS = (("padrao", "I0_padrao"), ("nivel", "I0_nivel"), ("transportado", "I0_transportado"))
PRODUTO = "i0.json"
TOL_NSE, TOL_R = 5e-4, 0.9999
TOL_PROVA_S_MM, TOL_PROVA_PE_MM_H = 1e-3, 1e-4   # arredondamento de float32 fica abaixo; erro de lógica, muito acima
PASSO_B = 24                                      # passo entre os inícios das janelas da prova B


class Falha(Exception):
    """Falha com código de saída e detalhes para o JSON de falha."""

    def __init__(self, codigo: int, msg: str, detalhes: dict | None = None):
        super().__init__(msg)
        self.codigo = codigo
        self.detalhes = detalhes or {}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def sincroniza() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if torch.is_tensor(o):
        return o.detach().cpu().tolist()
    raise TypeError(f"não serializável: {type(o)}")


def grava_json_atomico(caminho: Path, obj: dict) -> None:
    tmp = caminho.with_name(caminho.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_json_default), encoding="utf-8")
    os.replace(tmp, caminho)


def grava_npz_atomico(caminho: Path, comprimir: bool = False, **arrays) -> None:
    tmp = caminho.with_name(caminho.name + ".tmp")
    with open(tmp, "wb") as f:
        (np.savez_compressed if comprimir else np.savez)(f, **arrays)
    os.replace(tmp, caminho)


def caminho_da_grade(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else (GRADE / q)


def mesmo_arquivo(a, b) -> bool:
    return os.path.normcase(str(Path(a).resolve())) == os.path.normcase(str(Path(b).resolve()))


def ts_utc(t: int) -> str:
    return str(np.datetime64(int(t), "s"))


def pct(x: np.ndarray, q: float) -> float:
    return float(np.percentile(np.asarray(x, dtype=np.float64), q))


# ---------------------------------------------------------------------------------------------------------------
# Conferências de código, checkpoint e dado
# ---------------------------------------------------------------------------------------------------------------

def confere_codigo() -> dict:
    origem = Path(ttd_scs_lstm.__file__).resolve()
    if (GRADE / "vendor").resolve() not in origem.parents:
        raise Falha(4, f"o pacote ttd_scs_lstm veio de {origem}, não de {GRADE / 'vendor'}")
    sha = {
        "models.py": sha256(Path(vendor_models.__file__)),
        "topmodel_diff.py": sha256(Path(vendor_topmodel.__file__)),
        "treinar_cv.py": sha256(Path(TR.__file__)),
        "models_ext.py": sha256(Path(sys.modules["models_ext"].__file__)),
        "i0_nucleo.py": sha256(Path(nuc.__file__)),
        "rodar_i0.py": sha256(Path(__file__)),
    }
    for k, esperado in SHA_VENDOR.items():
        if sha[k] != esperado:
            raise Falha(4, f"SHA-256 de {k} = {sha[k]}, esperado {esperado}")
    if not nuc.confere_trecho_original(Path(vendor_models.__file__).read_text(encoding="utf-8")):
        raise Falha(4, "o trecho original do forward não foi achado no models.py do vendor")
    return {"sha256": sha, "pacote_ttd_scs_lstm": str(origem), "treinar_cv": str(Path(TR.__file__).resolve()),
            "diff_forward_d0_vs_original": nuc.diff_forward_vs_original()}


def prepara(bacia: str, ano: int, seed: int, runs: Path, exige_done: bool) -> dict:
    """Confere o checkpoint e o fold, carrega o dataset de teste (classe do treinador) e o modelo."""
    run_dir = runs / bacia / f"fold_{ano}" / CONFIG / f"seed{seed}"
    faltam = [n for n in ("config.json", "results.json", "predictions.npz", "best_model.pt")
              if not (run_dir / n).exists()]
    if exige_done and not (run_dir / ".done").exists():
        faltam.append(".done")
    if faltam:
        raise Falha(5, f"checkpoint incompleto em {run_dir}: faltam {faltam}")
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    res = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    done = json.loads((run_dir / ".done").read_text(encoding="utf-8")) if (run_dir / ".done").exists() else None
    c = cfg["config"]
    erros = []
    if cfg.get("model_types") != [MODEL_TYPE]:
        erros.append(f"model_types {cfg.get('model_types')}")
    if int(cfg.get("seed", -1)) != seed:
        erros.append(f"seed {cfg.get('seed')}")
    if (c["lookback"], c["horizon"], c["batch_size"]) != (LOOKBACK, HORIZON, BATCH):
        erros.append(f"lookback/horizon/lote {(c['lookback'], c['horizon'], c['batch_size'])}")
    if res.get("model_name") != NOME_MODELO or res.get("model_type") != MODEL_TYPE:
        erros.append(f"results.json de {res.get('model_name')}/{res.get('model_type')}")
    h5 = PASTA_FOLDS[bacia] / f"fold_{ano}.h5"
    if not mesmo_arquivo(cfg["data_path"], h5):
        erros.append(f"data_path {cfg['data_path']} não é {h5}")
    if erros:
        raise Falha(4, "checkpoint não confere: " + "; ".join(erros))

    # o fold tem de ser o mesmo do treino: SHA-256 do h5 contra o folds.json e contra o .done do executor
    sha_h5 = sha256(h5)
    folds_json = json.loads((PASTA_FOLDS[bacia] / "folds.json").read_text(encoding="utf-8"))
    sha_folds = folds_json["folds"][str(ano)]["arquivo"]["sha256"]
    sha_done = (done or {}).get("fold_sha256")
    if sha_h5 != sha_folds or (sha_done is not None and sha_done != sha_h5):
        raise Falha(4, f"SHA-256 do fold {sha_h5} não confere (folds.json {sha_folds}; .done {sha_done})")

    TR.set_seed(seed)   # mesmas flags do treino (cuDNN determinístico, sem benchmark)
    ds = TR.AblationDataset(h5, "test", LOOKBACK, HORIZON, excluir_mascara=False)
    st = ds.get_static_features()
    model = create_model_ext(   # mesma chamada do run_experiment do treinador
        model_type=MODEL_TYPE, cn_values=st["cn_values"], tc_base_values=st["tc_base_values"],
        tc_manning_values=st["tc_manning_values"], area_km2=st["area_km2"],
        twi_dist=st.get("twi_dist"), twi_centers=st.get("twi_centers"), twi_mean=st.get("twi_mean"),
        hidden_size=c["hidden_size"], num_layers=c["num_layers"], dropout=c["dropout"],
        horizon=c["horizon"], device=TR.DEVICE,
    )
    sd = torch.load(run_dir / "best_model.pt", map_location=TR.DEVICE, weights_only=True)
    model.load_state_dict(sd)   # strict=True
    model.eval()
    if not (model.name == NOME_MODELO and model.pe_only and not model.continuous and not model.baseflow
            and model.learnable and not model.training and not model.topmodel.training):
        raise Falha(4, f"modelo carregado não é o PeOnly esperado ({model.name})")
    if int(res.get("n_test_janelas", -1)) != len(ds):
        raise Falha(4, f"janelas de teste {len(ds)} contra {res.get('n_test_janelas')} do results.json")
    return {"bacia": bacia, "ano": ano, "seed": seed, "run_dir": run_dir, "cfg": cfg, "res": res, "done": done,
            "h5": h5, "sha_h5": sha_h5, "ds": ds, "model": model}


# ---------------------------------------------------------------------------------------------------------------
# Portão
# ---------------------------------------------------------------------------------------------------------------

def portao(ctx: dict, n: int) -> tuple[dict, np.ndarray, dict]:
    """evaluate() do treinador (déficit padrão) contra o predictions.npz e o results.json do checkpoint."""
    ds, model = ctx["ds"], ctx["model"]
    n_tot = len(ds)
    parcial = n < n_tot
    dset = Subset(ds, range(n)) if parcial else ds
    loader = DataLoader(dset, batch_size=BATCH, shuffle=False, num_workers=0, collate_fn=ds.collate)
    t0 = time.perf_counter()
    _, _, preds, targets = TR.evaluate(model, loader, TR.DEVICE)
    sincroniza()
    t_eval = time.perf_counter() - t0

    z = np.load(ctx["run_dir"] / "predictions.npz")
    zp, zt, zi, zts, zm = (z["pred"][:n], z["target"][:n], z["target_idx"][:n], z["target_ts"][:n],
                           z["pulse_mask"][:n])
    tidx = ds.valid_indices[:n] + LOOKBACK            # como no run_experiment do treinador
    ts_alvo = ds.timestamps[tidx]
    mask = (ds.pulse_mask[tidx] if ds.pulse_mask is not None else np.zeros(len(tidx), dtype=bool))
    pont = ~mask
    met = lambda p, o: float(TR.compute_metrics(p, o)["nse"])  # noqa: E731
    nse_rep_pont, nse_rep_todas = met(preds[pont, 0], targets[pont, 0]), met(preds[:, 0], targets[:, 0])
    if parcial:   # referência: o próprio npz salvo, nas mesmas n janelas
        nse_ref_pont, nse_ref_todas = met(zp[pont, 0], zt[pont, 0]), met(zp[:, 0], zt[:, 0])
        fonte = "predictions.npz (primeiras n janelas)"
    else:
        nse_ref_pont = float(ctx["res"]["test_metrics"]["nse"])
        nse_ref_todas = float(ctx["res"]["test_metrics_todas"]["nse"])
        fonte = "results.json (test_metrics e test_metrics_todas)"
    p64, z64 = preds[:, 0].astype(np.float64), zp[:, 0].astype(np.float64)
    r = float(np.corrcoef(p64, z64)[0, 1])
    dif = np.abs(p64 - z64)
    g = {
        "parcial": parcial, "n_janelas": int(n), "n_janelas_total": int(n_tot),
        "n_janelas_no_npz": int(len(z["target_idx"])),
        "n_pontuadas": int(pont.sum()), "n_fora_pela_mascara": int(mask.sum()),
        "janelas_iguais": bool(np.array_equal(tidx, zi) and (parcial or len(z["target_idx"]) == n_tot)),
        "alvos_iguais": bool(np.array_equal(targets, zt)),
        "horarios_iguais": bool(np.array_equal(ts_alvo, zts)),
        "mascara_igual": bool(np.array_equal(mask, zm)),
        "referencia_nse": fonte,
        "nse_pontuadas_referencia": nse_ref_pont, "nse_pontuadas_reproduzido": nse_rep_pont,
        "dif_nse_pontuadas": nse_rep_pont - nse_ref_pont,
        "nse_todas_referencia": nse_ref_todas, "nse_todas_reproduzido": nse_rep_todas,
        "dif_nse_todas": nse_rep_todas - nse_ref_todas,
        "nse_pontuadas_do_npz_salvo": met(zp[pont, 0], zt[pont, 0]),
        "r_pred": r,
        "dif_max_abs_m3s": float(dif.max()), "dif_media_abs_m3s": float(dif.mean()),
        "n_identicos_bit_a_bit": int(np.sum(preds[:, 0] == zp[:, 0])),
        "previsoes_finitas": bool(np.isfinite(preds).all()),
        "gpu_treino": ctx["res"].get("gpu_name"),
        "t_evaluate_s": t_eval,
        "criterio": f"janelas, alvos, horários e máscara iguais; |dif_nse| < {TOL_NSE} (pontuadas e todas); r > {TOL_R}",
    }
    g["passou"] = bool(g["janelas_iguais"] and g["alvos_iguais"] and g["horarios_iguais"] and g["mascara_igual"]
                       and abs(g["dif_nse_pontuadas"]) < TOL_NSE and abs(g["dif_nse_todas"]) < TOL_NSE
                       and r > TOL_R and g["previsoes_finitas"])
    comuns = {"target": targets, "target_idx": tidx, "target_ts": ts_alvo, "pulse_mask": mask}
    return g, preds, comuns


# ---------------------------------------------------------------------------------------------------------------
# Registro da forçante
# ---------------------------------------------------------------------------------------------------------------

def carrega_registro(ctx: dict) -> dict:
    """Grade da forçante do fold (a do split de teste, conferida contra treino e validação), cortada antes da primeira
    hora com chuva ou ETP ausente; horas dos anos de treino e do ano de teste pelo split_mask."""
    ds = ctx["ds"]
    ts = ds.timestamps.astype(np.int64)
    P, E = ds.precip, ds.pet
    with h5py.File(ctx["h5"], "r") as f:
        iguais = {}
        for s in ("train", "val"):
            iguais[s] = bool(np.array_equal(f[f"{s}/timestamps"][:], ts)
                             and np.array_equal(f[f"{s}/precipitation"][:], P, equal_nan=True)
                             and np.array_equal(f[f"{s}/pet"][:], E, equal_nan=True))
        sm_tr = f["train/split_mask"][:].astype(bool)
        sm_te = f["test/split_mask"][:].astype(bool)
        q_tr = f["train/streamflow"][:]
        pm_tr = (f["train/pulse_mask"][:].astype(bool) if "pulse_mask" in f["train"]
                 else np.zeros(len(ts), dtype=bool))
        anos_treino = [int(a) for a in str(f.attrs["cv_anos_treino"]).split(",")]
        ano_teste = int(f.attrs["cv_ano_teste"])
        ano_val = int(f.attrs["cv_ano_validacao"])
        cob = f["ottobacia/cobacia"][:] if "cobacia" in f["ottobacia"] else None
    if not all(iguais.values()):
        raise Falha(4, f"forçante diferente entre splits: {iguais}")
    if not np.all(np.diff(ts) == 3600):
        raise Falha(4, "grade não é horária e contígua")
    if ano_teste != ctx["ano"]:
        raise Falha(4, f"cv_ano_teste {ano_teste} != {ctx['ano']}")
    ano_utc = ts.astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970
    if not (np.array_equal(sm_tr, np.isin(ano_utc, anos_treino)) and np.array_equal(sm_te, ano_utc == ano_teste)):
        raise Falha(4, "split_mask não é o calendário UTC de cv_anos_treino e cv_ano_teste")

    falta = np.isnan(P).any(axis=1) | np.isnan(E).any(axis=1)
    F = int(np.argmax(falta)) if falta.any() else len(ts)     # primeira hora sem forçante completa
    h = hashlib.sha256()
    h.update(ts[:F].tobytes())
    h.update(np.ascontiguousarray(P[:F]).tobytes())
    h.update(np.ascontiguousarray(E[:F]).tobytes())
    info = {
        "n_horas_grade": int(len(ts)), "inicio_grade_utc": ts_utc(ts[0]), "fim_grade_utc": ts_utc(ts[-1]),
        "n_horas_passada": F, "fim_passada_utc": ts_utc(ts[F - 1]),
        "n_horas_cortadas_no_fim": int(len(ts) - F),
        "horas_cortadas_sem_forcante": int(falta[F:].sum()),
        "horas_cortadas_com_forcante": int((~falta[F:]).sum()),
        "primeira_hora_sem_forcante_utc": ts_utc(ts[F]) if F < len(ts) else None,
        "forcante_igual_nos_tres_splits": True,
        "sha256_forcante_da_passada": h.hexdigest(),
        "anos_treino": anos_treino, "ano_teste": ano_teste, "ano_validacao": ano_val,
    }
    return {"ts": ts, "F": F, "P": P[:F], "E": E[:F], "falta": falta, "sm_tr": sm_tr, "sm_te": sm_te,
            "q_tr": q_tr, "pm_tr": pm_tr, "cobacia": cob, "info": info}


# ---------------------------------------------------------------------------------------------------------------
# Braços
# ---------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def roda_braco(model, ds, n: int, modo: str, s_nivel=None, s_ini=None, passada=None) -> tuple[np.ndarray, dict | None]:
    """Previsões do ano de teste nas mesmas janelas, ordem e lotes de 512 do evaluate() do treinador.

    modo: 'padrao' (None, 70 mm do buffer), 'explicito_70', 'nivel' (s_nivel (1, N)) ou 'transportado'
    (s_ini (n, N)). Com passada=(S_pos, Pe_c, g_ini_t), faz a prova C em todos os lotes.
    """
    N = model.n_otto
    vi = ds.valid_indices
    preds = []
    pc = None
    if passada is not None:
        S_pos, Pe_c, g_ini_t = passada
        ar = torch.arange(LOOKBACK, device=S_pos.device)
        pc = {"n_janelas": 0, "dif_max_S_bar_mm": 0.0, "dif_max_Pe_mm_h": 0.0,
              "bit_a_bit_S_bar": True, "bit_a_bit_Pe": True}
    for b0 in range(0, n, BATCH):
        starts = [int(v) for v in vi[b0:min(b0 + BATCH, n)]]
        batch = ds.collate(starts)
        precip = batch["precip"].to(TR.DEVICE)
        hour = batch["hour"].to(TR.DEVICE)
        month = batch["month"].to(TR.DEVICE)
        pet = batch["pet"].to(TR.DEVICE)
        B = precip.shape[0]
        if modo == "padrao":
            sbi = None
        elif modo == "explicito_70":
            sbi = torch.full((B, N), 70.0, device=TR.DEVICE, dtype=torch.float32)
        elif modo == "nivel":
            sbi = s_nivel
        elif modo == "transportado":
            sbi = s_ini[b0:b0 + B]
        else:
            raise ValueError(modo)
        out = nuc.forward_d0(model, precip, hour, month, pet=pet, s_bar_init=sbi)
        preds.append(out["pred_exp"].cpu())
        if pc is not None:
            idx = g_ini_t[b0:b0 + B][:, None] + ar[None, :]
            S_ref, Pe_ref = S_pos[idx], Pe_c[idx]
            pc["n_janelas"] += B
            pc["dif_max_S_bar_mm"] = max(pc["dif_max_S_bar_mm"], float((out["S_bar"] - S_ref).abs().max()))
            pc["dif_max_Pe_mm_h"] = max(pc["dif_max_Pe_mm_h"], float((out["Pe"] - Pe_ref).abs().max()))
            pc["bit_a_bit_S_bar"] &= bool(torch.equal(out["S_bar"], S_ref))
            pc["bit_a_bit_Pe"] &= bool(torch.equal(out["Pe"], Pe_ref))
            del S_ref, Pe_ref
    return torch.cat(preds).numpy(), pc


# ---------------------------------------------------------------------------------------------------------------
# Um checkpoint
# ---------------------------------------------------------------------------------------------------------------

def executa(args, out_dir: Path, info: dict, tr) -> None:
    t_ck = time.perf_counter()
    tempos = {}
    ctx = prepara(args.bacia, args.ano, args.seed, caminho_da_grade(args.runs), not args.ignorar_done)
    ds, model = ctx["ds"], ctx["model"]
    tm = model.topmodel
    N = model.n_otto
    n_tot = len(ds)
    n = n_tot if args.max_janelas is None else min(args.max_janelas, n_tot)
    info["checkpoint"] = {
        "dir": str(ctx["run_dir"]), "best_model_sha256": sha256(ctx["run_dir"] / "best_model.pt"),
        "predictions_sha256": sha256(ctx["run_dir"] / "predictions.npz"),
        "gpu_treino": ctx["res"].get("gpu_name"), "torch_treino": ctx["res"].get("torch"),
        "epochs_trained": ctx["res"].get("epochs_trained"), "best_val_nse": ctx["res"].get("best_val_nse"),
        "done": ctx["done"],
    }
    info["dados"] = {"h5": str(ctx["h5"]), "sha256": ctx["sha_h5"], "confere_folds_json_e_done": True,
                     "n_unidades": int(N)}
    info["ambiente"]["mesma_placa_do_treino"] = info["ambiente"]["gpu_i0"] == ctx["res"].get("gpu_name")
    log(f"checkpoint {ctx['run_dir']} | treino em {ctx['res'].get('gpu_name')} | {n} de {n_tot} janelas | "
        f"{N} unidades")

    # --- 1. portão
    g, p_eval, comuns = portao(ctx, n)
    info["portao"] = g
    log(f"PORTÃO: NSE pontuadas ref {g['nse_pontuadas_referencia']:.6f} | reproduzido "
        f"{g['nse_pontuadas_reproduzido']:.6f} | dif {g['dif_nse_pontuadas']:+.2e} | todas dif {g['dif_nse_todas']:+.2e}"
        f" | r {g['r_pred']:.9f} | dif máx {g['dif_max_abs_m3s']:.5f} m3/s | bit a bit {g['n_identicos_bit_a_bit']}"
        f"/{n} | janelas {g['janelas_iguais']} alvos {g['alvos_iguais']} horários {g['horarios_iguais']} máscara "
        f"{g['mascara_igual']} | {'PASSOU' if g['passou'] else 'FALHOU'}")
    if not g["passou"]:
        raise Falha(2, "portão falhou", {"portao": g})
    tr.epoch(1, metrics={"fase": "portao"})

    # --- 2. registro e passada contínua
    reg = carrega_registro(ctx)
    info["registro"] = reg["info"]
    F, ts = reg["F"], reg["ts"]
    if reg["cobacia"] is not None:
        info["unidades_cobacia"] = [x.decode() if isinstance(x, bytes) else str(x) for x in reg["cobacia"]]
    Pg = torch.as_tensor(reg["P"], dtype=torch.float32, device=TR.DEVICE)
    Eg = torch.as_tensor(reg["E"], dtype=torch.float32, device=TR.DEVICE)
    s0 = tm.S_bar_init_learned.detach()
    t0 = time.perf_counter()
    S_pos, Pe_c = nuc.passada_continua(tm, Pg, Eg, s0=s0)
    sincroniza()
    tempos["passada_continua"] = time.perf_counter() - t0
    S_prev = nuc.estado_no_inicio(S_pos, s0)
    log(f"passada contínua: {F} h ({reg['info']['inicio_grade_utc']} a {reg['info']['fim_passada_utc']}), "
        f"{tempos['passada_continua']:.1f} s; cortadas no fim {reg['info']['n_horas_cortadas_no_fim']} h")

    # janelas do teste na grade (o split de teste guarda a grade inteira: índice do split = hora global)
    vi = ds.valid_indices[:n].astype(np.int64)
    g_ini = vi
    if g_ini.max() + LOOKBACK - 1 >= F:
        raise Falha(4, "há janela do teste fora da passada contínua")
    tidx = comuns["target_idx"]
    info["aquecimento"] = {
        "inicio_passada_utc": ts_utc(ts[0]), "s0_mm": float(s0),
        "h_antes_da_primeira_janela": int(g_ini.min()), "inicio_primeira_janela_utc": ts_utc(ts[g_ini.min()]),
        "h_antes_do_primeiro_alvo": int(tidx.min()), "primeiro_alvo_utc": ts_utc(ts[tidx.min()]),
    }

    # --- provas A e B
    chuva_media = reg["P"].mean(axis=1).astype(np.float64)
    cs = np.concatenate([[0.0], np.cumsum(chuva_media)])
    soma_jan = cs[g_ini + LOOKBACK] - cs[g_ini]
    a = int(g_ini[int(np.argmax(soma_jan))])
    segP, segE = Pg[a:a + LOOKBACK], Eg[a:a + LOOKBACK]
    S_seg, Pe_seg = nuc.passada_continua(tm, segP, segE, s0=s0)
    with torch.no_grad():
        o_seg = tm(segP[None], segE[None])            # camada original, inicial padrão (70 mm), tbptt 24
    prova_a = {
        "inicio_utc": ts_utc(ts[a]), "chuva_media_240h_mm": float(soma_jan.max()),
        "dif_max_S_bar_mm": float((o_seg["S_bar"][0] - S_seg).abs().max()),
        "dif_max_Pe_mm_h": float((o_seg["Pe"][0] - Pe_seg).abs().max()),
        "bit_a_bit_S_bar": bool(torch.equal(o_seg["S_bar"][0], S_seg)),
        "bit_a_bit_Pe": bool(torch.equal(o_seg["Pe"][0], Pe_seg)),
        "Pe_max_mm_h": float(Pe_seg.max()), "S_bar_min_max_mm": [float(S_seg.min()), float(S_seg.max())],
    }
    del o_seg
    # prova B por janelas: janelas de 240 h a cada PASSO_B h ao longo de toda a passada (mais a última, que fecha o
    # registro), cada uma começando no estado da passada; a camada original, em lotes de 512 como nos braços, contra a
    # passada em todas as horas de cada janela. Toda hora do registro cai em ao menos uma janela.
    t0 = time.perf_counter()
    inicios = np.arange(0, F - LOOKBACK + 1, PASSO_B, dtype=np.int64)
    if inicios[-1] != F - LOOKBACK:
        inicios = np.append(inicios, np.int64(F - LOOKBACK))
    ar_lb = torch.arange(LOOKBACK, device=S_pos.device)
    prova_b = {"modo": f"janelas de {LOOKBACK} h a cada {PASSO_B} h, iniciadas no estado da passada, em lotes de "
                       f"{BATCH}", "n_janelas": int(len(inicios)), "horas_cobertas": int(F),
               "dif_max_S_bar_mm": 0.0, "dif_max_Pe_mm_h": 0.0, "bit_a_bit_S_bar": True, "bit_a_bit_Pe": True}
    with torch.no_grad():
        for b0 in range(0, len(inicios), BATCH):
            st = torch.as_tensor(inicios[b0:b0 + BATCH], device=S_pos.device)
            idx = st[:, None] + ar_lb[None, :]
            o_b = tm(Pg[idx], Eg[idx], S_bar_init=S_prev.index_select(0, st))   # camada original, tbptt 24
            S_ref, Pe_ref = S_pos[idx], Pe_c[idx]
            prova_b["dif_max_S_bar_mm"] = max(prova_b["dif_max_S_bar_mm"], float((o_b["S_bar"] - S_ref).abs().max()))
            prova_b["dif_max_Pe_mm_h"] = max(prova_b["dif_max_Pe_mm_h"], float((o_b["Pe"] - Pe_ref).abs().max()))
            prova_b["bit_a_bit_S_bar"] &= bool(torch.equal(o_b["S_bar"], S_ref))
            prova_b["bit_a_bit_Pe"] &= bool(torch.equal(o_b["Pe"], Pe_ref))
            del o_b, S_ref, Pe_ref
    sincroniza()
    tempos["prova_B_janelas"] = time.perf_counter() - t0
    prova_b_completa = None
    if args.prova_b_completa:   # a do piloto: a camada num trecho só sobre o registro inteiro (custa uma passada)
        t0 = time.perf_counter()
        with torch.no_grad():
            o_full = tm(Pg[None], Eg[None], tbptt_steps=0)
        sincroniza()
        prova_b_completa = {
            "modo": "camada original num trecho só sobre o registro inteiro (a prova B do piloto)",
            "n_horas": int(F),
            "dif_max_S_bar_mm": float((o_full["S_bar"][0] - S_pos).abs().max()),
            "dif_max_Pe_mm_h": float((o_full["Pe"][0] - Pe_c).abs().max()),
            "bit_a_bit_S_bar": bool(torch.equal(o_full["S_bar"][0], S_pos)),
            "bit_a_bit_Pe": bool(torch.equal(o_full["Pe"][0], Pe_c)),
        }
        del o_full
        tempos["prova_B_completa"] = time.perf_counter() - t0
    log(f"prova A: dif S {prova_a['dif_max_S_bar_mm']:.2e} Pe {prova_a['dif_max_Pe_mm_h']:.2e} | prova B "
        f"({prova_b['n_janelas']} janelas): dif S {prova_b['dif_max_S_bar_mm']:.2e} Pe "
        f"{prova_b['dif_max_Pe_mm_h']:.2e} ({tempos['prova_B_janelas']:.1f} s)"
        + ("" if prova_b_completa is None else
           f" | prova B completa: dif S {prova_b_completa['dif_max_S_bar_mm']:.2e} Pe "
           f"{prova_b_completa['dif_max_Pe_mm_h']:.2e} ({tempos['prova_B_completa']:.1f} s)"))
    tr.epoch(2, metrics={"fase": "passada"})

    # --- estados iniciais: nível (horas dos anos de treino) e transportado (início de cada janela)
    horas_nivel = np.where(reg["sm_tr"][:F])[0]
    nivel = nuc.nivel_por_unidade(S_prev, horas_nivel)                     # (N,) float64
    s_nivel = torch.as_tensor(nivel, dtype=torch.float32, device=TR.DEVICE).reshape(1, N)
    g_ini_t = torch.as_tensor(g_ini, device=TR.DEVICE)
    s_ini = S_prev.index_select(0, g_ini_t).contiguous()                  # (n, N)

    # diagnóstico da definição do nível: início das janelas de treino (as do treinador, máscara de pulsos fora)
    i_all = np.arange(len(ts) - LOOKBACK - HORIZON + 1)
    nan_h = np.concatenate([[0], np.cumsum(np.isnan(ds.precip).any(axis=1))])
    ok_tr = (~np.isnan(reg["q_tr"][i_all + LOOKBACK]) & ((nan_h[i_all + LOOKBACK] - nan_h[i_all]) == 0)
             & ~reg["pm_tr"][i_all + LOOKBACK])
    starts_tr = i_all[ok_tr]
    nivel_alt = nuc.nivel_por_unidade(S_prev, starts_tr) if (len(starts_tr) and starts_tr.max() < F) else None

    # --- 3. braços
    t0 = time.perf_counter()
    p_padrao, _ = roda_braco(model, ds, n, "padrao")
    tempos["braco_padrao"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_70, _ = roda_braco(model, ds, n, "explicito_70")
    tempos["controle_70_explicito"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_nivel, _ = roda_braco(model, ds, n, "nivel", s_nivel=s_nivel)
    tempos["braco_nivel"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_transp, prova_c = roda_braco(model, ds, n, "transportado", s_ini=s_ini, passada=(S_pos, Pe_c, g_ini_t))
    tempos["braco_transportado"] = time.perf_counter() - t0
    sincroniza()
    info["provas"] = {"A": prova_a, "B": prova_b, "C": prova_c,
                      "tolerancia": {"S_bar_mm": TOL_PROVA_S_MM, "Pe_mm_h": TOL_PROVA_PE_MM_H}}
    if prova_b_completa is not None:
        info["provas"]["B_completa"] = prova_b_completa
    controles = {
        "padrao_igual_evaluate_bit_a_bit": bool(np.array_equal(p_padrao, p_eval)),
        "padrao_dif_max_evaluate": float(np.max(np.abs(p_padrao.astype(np.float64) - p_eval))),
        "s0_igual_70_exato": bool(float(s0) == 70.0),
        "explicito_70_igual_padrao_bit_a_bit": bool(np.array_equal(p_70, p_padrao)),
        "explicito_70_dif_max": float(np.max(np.abs(p_70.astype(np.float64) - p_padrao))),
        "previsoes_finitas": {k: bool(np.isfinite(v).all()) for k, v in
                              (("padrao", p_padrao), ("nivel", p_nivel), ("transportado", p_transp))},
    }
    info["controles"] = controles
    pont = ~comuns["pulse_mask"]
    obs = comuns["target"][:, 0]
    for nome, p in (("padrao", p_padrao), ("nivel", p_nivel), ("transportado", p_transp)):
        log(f"  braço {nome}: NSE nas horas pontuadas {TR.compute_metrics(p[pont, 0], obs[pont])['nse']:.4f} "
            f"(conferência rápida; as métricas do estudo são do consolida)")
    log(f"prova C ({prova_c['n_janelas']} janelas): dif S {prova_c['dif_max_S_bar_mm']:.2e} Pe "
        f"{prova_c['dif_max_Pe_mm_h']:.2e} | padrão = evaluate bit a bit {controles['padrao_igual_evaluate_bit_a_bit']}"
        f" | 70 explícito = padrão bit a bit {controles['explicito_70_igual_padrao_bit_a_bit']}")
    problemas = []
    for nome, pv in (("A", prova_a), ("B", prova_b), ("C", prova_c), ("B completa", prova_b_completa)):
        if pv is None:
            continue
        if not (pv["dif_max_S_bar_mm"] <= TOL_PROVA_S_MM and pv["dif_max_Pe_mm_h"] <= TOL_PROVA_PE_MM_H):
            problemas.append(f"prova {nome} acima da tolerância")
    if not controles["padrao_igual_evaluate_bit_a_bit"]:
        problemas.append("braço padrão diferente do evaluate()")
    if not controles["explicito_70_igual_padrao_bit_a_bit"]:
        problemas.append("70 mm explícito diferente do padrão")
    if not all(controles["previsoes_finitas"].values()):
        problemas.append("previsão não finita")
    if problemas:
        raise Falha(3, "; ".join(problemas), {"provas": info["provas"], "controles": controles})
    tr.epoch(3, metrics={"fase": "bracos"})

    # --- 4. diagnósticos do estado
    area = tm.area_km2.double().cpu().numpy()
    w = area / area.sum()
    s_ini_np = s_ini.double().cpu().numpy()
    s_media = s_ini_np.mean(axis=1)
    s_area = s_ini_np @ w
    mes = nuc.mes_local(comuns["target_ts"])
    a_sat_ini = nuc.a_sat_area(tm, s_ini)
    a_sat_nivel = float(nuc.a_sat_area(tm, s_nivel)[0])
    a_sat_70 = float(nuc.a_sat_area(tm, torch.full((1, N), 70.0, device=TR.DEVICE))[0])
    horas_teste = np.where(reg["sm_te"][:F])[0]
    media_teste = nuc.nivel_por_unidade(S_prev, horas_teste)
    S_t = S_pos.index_select(0, torch.as_tensor(horas_teste, device=TR.DEVICE))
    nivel_media = float(nivel.mean())
    info["parametros"] = {
        "m_mm": float(tm.m), "T_0_mm_h": float(tm.T_0), "sigmoid_temp": float(tm.sigmoid_temp),
        "et_scale_mm": float(tm.et_scale), "S_bar_init_mm": float(s0),
        "S_bar_min_mm": float(tm.S_bar_min), "S_bar_max_mm": float(tm.S_bar_max),
        "learned_params_results_json": ctx["res"].get("learned_params"),
    }
    info["nivel"] = {
        "definicao": ("por unidade, média (float64) do déficit no início de cada hora (S_prev) da passada contínua, "
                      "nas horas dos anos de treino do fold (train/split_mask = calendário UTC de cv_anos_treino) "
                      "com forçante completa; o mesmo vetor é o estado inicial de toda janela do teste"),
        "anos_treino": reg["info"]["anos_treino"], "n_horas": int(len(horas_nivel)),
        "horas_dos_anos_de_treino_sem_forcante_excluidas": int(reg["sm_tr"][F:].sum()),
        "h_antes_da_primeira_hora_de_treino": int(horas_nivel.min()),
        "por_unidade_mm": nivel,
        "media_unidades_mm": nivel_media, "media_area_mm": float(nivel @ w),
        "min_mm": float(nivel.min()), "max_mm": float(nivel.max()),
        "a_sat_area": a_sat_nivel, "a_sat_area_70mm": a_sat_70,
        "media_ano_teste_mm": {"media_unidades": float(media_teste.mean()), "media_area": float(media_teste @ w),
                               "n_horas": int(len(horas_teste))},
        "alternativo_inicio_janelas_treino": None if nivel_alt is None else {
            "definicao": "média de S_prev no início das janelas de treino do treinador (alvo com vazão, fora da "
                         "máscara de pulsos, sem chuva ausente no lookback)",
            "n_janelas": int(len(starts_tr)),
            "confere_n_train_janelas_results_json": int(len(starts_tr)) == int(ctx["res"].get("n_train_janelas", -1)),
            "media_unidades_mm": float(nivel_alt.mean()), "media_area_mm": float(nivel_alt @ w),
            "dif_max_abs_por_unidade_mm": float(np.max(np.abs(nivel_alt - nivel))),
        },
    }
    por_mes = []
    for mth in range(1, 13):
        sel = mes == mth
        if sel.any():
            por_mes.append({"mes": mth, "n_janelas": int(sel.sum()), "p10_mm": pct(s_media[sel], 10),
                            "mediana_mm": pct(s_media[sel], 50), "p90_mm": pct(s_media[sel], 90),
                            "fracao_acima_70": float(np.mean(s_media[sel] > 70.0)),
                            "fracao_acima_do_nivel": float(np.mean(s_media[sel] > nivel_media))})
    info["transportado"] = {
        "definicao": "por unidade, S_prev na hora de início da janela (déficit no fim da hora anterior)",
        "media_entre_unidades_no_inicio_das_janelas_mm": {
            "p10": pct(s_media, 10), "mediana": pct(s_media, 50), "p90": pct(s_media, 90),
            "media": float(s_media.mean()), "min": float(s_media.min()), "max": float(s_media.max())},
        "media_por_area_mm": {"media": float(s_area.mean()), "mediana": pct(s_area, 50)},
        "fracao_janelas_acima_de_70": float(np.mean(s_media > 70.0)),
        "fracao_janelas_acima_do_nivel": float(np.mean(s_media > nivel_media)),
        "a_sat_area_no_inicio": {"media": float(a_sat_ini.mean()), "p10": pct(a_sat_ini, 10),
                                 "p90": pct(a_sat_ini, 90)},
        "por_mes_do_alvo_utc3": por_mes,
        "batente": {
            "frac_no_min_passada": float((S_pos == tm.S_bar_min).float().mean()),
            "frac_no_max_passada": float((S_pos == tm.S_bar_max).float().mean()),
            "frac_no_min_ano_teste": float((S_t == tm.S_bar_min).float().mean()),
            "frac_no_max_ano_teste": float((S_t == tm.S_bar_max).float().mean()),
            "frac_horas_alguma_unidade_no_min_passada": float((S_pos == tm.S_bar_min).any(dim=1).float().mean()),
            "S_min_passada_mm": float(S_pos.min()), "S_max_passada_mm": float(S_pos.max()),
        },
    }
    del S_t

    # --- 5. gravação: previsões dos braços, estado e, por último, o produto
    gravados = {}
    for braco, p in (("padrao", p_padrao), ("nivel", p_nivel), ("transportado", p_transp)):
        arq = out_dir / f"predictions_{braco}.npz"
        grava_npz_atomico(arq, pred=p.astype(np.float32), target=comuns["target"], target_idx=comuns["target_idx"],
                          target_ts=comuns["target_ts"], pulse_mask=comuns["pulse_mask"])
        gravados[arq.name] = sha256(arq)
    arq = out_dir / "estado_i0.npz"
    w_t = torch.as_tensor(w, dtype=S_pos.dtype, device=S_pos.device)
    grava_npz_atomico(
        arq, comprimir=True,
        target_idx=comuns["target_idx"], target_ts=comuns["target_ts"], g_ini=g_ini,
        s_ini_media=s_media.astype(np.float32), s_ini_area=s_area.astype(np.float32),
        s_ini_min=s_ini_np.min(axis=1).astype(np.float32), s_ini_max=s_ini_np.max(axis=1).astype(np.float32),
        a_sat_ini_area=a_sat_ini.astype(np.float32),
        nivel=nivel, nivel_alt_janelas_treino=(nivel_alt if nivel_alt is not None else np.zeros(0)),
        area_km2=area,
        ts_passada=ts[:F], s_cont_media=S_pos.mean(dim=1).cpu().numpy(),
        s_cont_area=(S_pos * w_t).sum(dim=1).cpu().numpy(),
    )
    gravados[arq.name] = sha256(arq)
    info["arquivos"] = gravados
    info["configuracoes"] = {cfg: f"predictions_{b}.npz" for b, cfg in BRACOS}
    info["tempos_s"] = {**tempos, "checkpoint": time.perf_counter() - t_ck}
    info["vram_pico_mb"] = (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None
    tr.epoch(4, metrics={"fase": "gravacao"})


def main() -> int:
    ap = argparse.ArgumentParser(description="I0 de um checkpoint do PeOnly da grade (padrão, nível e transportado)")
    ap.add_argument("--bacia", required=True, choices=sorted(PASTA_FOLDS))
    ap.add_argument("--ano", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--runs", default="runs", help="pasta dos checkpoints (relativa a grade_cv_p1)")
    ap.add_argument("--saida", default="i0/saida", help="pasta de saída (relativa a grade_cv_p1)")
    ap.add_argument("--refazer", action="store_true", help="refaz mesmo se o produto (i0.json) já existir")
    ap.add_argument("--ignorar-done", action="store_true", help="não exige o .done do executor no checkpoint")
    ap.add_argument("--max-janelas", type=int, default=None, help="só teste de lógica: primeiras n janelas")
    ap.add_argument("--prova-b-completa", action="store_true",
                    help="roda também a prova B do piloto (camada num trecho só sobre o registro inteiro)")
    args = ap.parse_args()
    try:  # o gpuq e o executor gravam o stdout em arquivo; sem isto os acentos saem truncados no Windows
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    if args.ano not in ANOS[args.bacia]:
        log(f"ERRO: ano {args.ano} fora dos folds da bacia {args.bacia} ({ANOS[args.bacia]})")
        return 4

    t_total = time.perf_counter()
    saida = caminho_da_grade(args.saida)
    if args.max_janelas is not None and mesmo_arquivo(saida, GRADE / "i0" / "saida"):
        log("ERRO: --max-janelas é só para teste de lógica; use outra --saida")
        return 4
    out_dir = saida / args.bacia / f"fold_{args.ano}" / f"seed{args.seed}"
    produto = out_dir / PRODUTO
    if produto.exists() and not args.refazer:
        log(f"produto já existe ({produto}); nada a fazer (use --refazer para refazer)")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    if produto.exists():
        os.remove(produto)
    if not torch.cuda.is_available() and args.max_janelas is None:
        log("ERRO: sem CUDA (CPU só para teste de lógica, com --max-janelas)")
        return 4
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tr = progress.track(total_epochs=4, name=f"i0_{args.bacia}_{args.ano}_s{args.seed}")
    tr.epoch(0, metrics={"fase": "inicio"})
    info = {
        "versao": VERSAO, "status": "em execução", "bacia": args.bacia, "ano_teste": args.ano, "semente": args.seed,
        "config_checkpoint": CONFIG, "parcial": args.max_janelas is not None,
        # mesma chave do results.json do treinador: o consolida confere a placa dos três braços por aqui
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "ambiente": {
            "gpu_i0": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "python": platform.python_version(), "argv": sys.argv, "cwd": os.getcwd(),
            "inicio": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
    try:
        info["codigo"] = confere_codigo()
        log(f"GPU {info['ambiente']['gpu_i0']} | torch {torch.__version__} | pacote {info['codigo']['pacote_ttd_scs_lstm']}")
        executa(args, out_dir, info, tr)
    except Falha as e:
        info["status"] = f"falhou (código {e.codigo})"
        info["erro"] = str(e)
        info.update(e.detalhes)
        nome = "portao_falhou.json" if e.codigo == 2 else "i0_falhou.json"
        grava_json_atomico(out_dir / nome, info)
        log(f"FALHA (código {e.codigo}): {e}; detalhes em {out_dir / nome}")
        tr.done(metrics={"falha": e.codigo})
        return e.codigo
    except Exception as e:  # noqa: BLE001  (qualquer outra exceção: registra e sai com 1, sem produto)
        info["status"] = "falhou (exceção)"
        info["erro"] = f"{type(e).__name__}: {e}"
        info["traceback"] = traceback.format_exc()
        traceback.print_exc()
        try:
            grava_json_atomico(out_dir / "i0_falhou.json", info)
        except Exception:  # noqa: BLE001
            pass
        tr.done(metrics={"falha": 1})
        return 1
    info["ambiente"].update({
        "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "fim": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    info["tempos_s"]["total"] = time.perf_counter() - t_total
    info["status"] = "ok"
    grava_json_atomico(produto, info)    # produto do executor: gravado por último, de forma atômica
    tr.done(metrics={"t_total_s": info["tempos_s"]["total"]})
    log(f"FIM: {produto} | {info['tempos_s']['total']:.1f} s | VRAM pico "
        f"{(info['vram_pico_mb'] or 0):.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
