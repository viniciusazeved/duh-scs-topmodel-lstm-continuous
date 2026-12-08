#!/usr/bin/env python
"""Treino de UMA rodada da validação cruzada anual do P1 (nova versão, 12/2026).

Adaptação mínima de `_21_train_referencia.py` (cópia sem edição de
nova_versao/jg_dados/codigo/origem/21_train.py, SHA-256 5bbaffbc..., que por sua vez é a
adaptação do scripts/train.py da grade do P1 submetido). O protocolo é o MESMO do texto
submetido: perda log1p + 0,01 linear, AdamW (física com lr 10x), ReduceLROnPlateau 0,5/7,
parada antecipada pela validação, sementes, determinismo do cuDNN, FP32, janelas e filtro
de NaN.

Mudanças, todas marcadas com [CV] no código (itens do plano final.md, seção 3.3):
 a) imports: o pacote congelado sai de ./vendor (sys.path[0]), nunca do .pth editável do
    ambiente congelado; o ajudante de progresso é o ./gpuq_progress.py;
 b) fábrica: models_ext.create_model_ext (LSTM_PETdist; o resto vai ao create_model
    congelado); saem os ramos do piloto SSM;
 c) dados: --data-path obrigatório (o h5 do fold);
 d) máscara de pulsos ({split}/pulse_mask, 1 = hora em evento de manobra): janelas de
    treino e de validação com alvo na máscara ficam de fora; no teste a previsão sai para
    todas as horas, a máscara vai para o predictions.npz e as métricas do results.json
    (test_metrics) são as das horas pontuadas (máscara 0); test_metrics_todas guarda as de
    todas as horas;
 e) métricas: as do treinador ficam como estão; KGE, logNSE, PBIAS e FLV do artigo saem do
    consolida a partir do predictions.npz;
 f) saem --align-eval-from e --n-age;
 g) saída direto em --output-dir (sem subpasta com o nome do modelo); results.json ganha o
    pico de VRAM, os lotes pulados por época, a contagem de lotes e se as previsões são
    finitas; predictions.npz ganha target_ts (epoch UTC do alvo) e pulse_mask;
 h) sem --anos-treino;
 i) janela longa pelo --lookback que já existia.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from datetime import datetime
import warnings

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI / "vendor"))   # [CV] a) pacote congelado da grade_cv_p1
sys.path.insert(1, str(AQUI))              # [CV] a) models_ext e gpuq_progress locais

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import h5py

warnings.filterwarnings('ignore')

# ==============================================================================
# SEED PARA REPRODUTIBILIDADE (idêntico ao original)
# ==============================================================================
DEFAULT_SEED = 42

def set_seed(seed: int = DEFAULT_SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==============================================================================
# DATASET (idêntico ao original, mais a máscara de pulsos [CV] d)
# ==============================================================================

class AblationDataset(Dataset):
    """Dataset para ablacao v2 - com filtro de NaN."""

    def __init__(self, h5_file: Path, split: str, lookback: int = 240, horizon: int = 24,
                 excluir_mascara: bool = False):
        self.h5_file = h5_file
        self.split = split
        self.lookback = lookback
        self.horizon = horizon
        self.excluir_mascara = excluir_mascara   # [CV] d)

        with h5py.File(h5_file, 'r') as f:
            self.precip = f[f'{split}/precipitation'][:]
            self.streamflow = f[f'{split}/streamflow'][:]
            self.timestamps = f[f'{split}/timestamps'][:]

            self.cn_2022 = torch.tensor(f['ottobacia/cn_2022'][:], dtype=torch.float32)
            self.tc_base_h = torch.tensor(f['ottobacia/tc_base_h'][:], dtype=torch.float32)
            self.tc_manning_h = torch.tensor(f['ottobacia/tc_manning_h'][:], dtype=torch.float32)
            self.area_km2 = torch.tensor(f['ottobacia/area_km2'][:], dtype=torch.float32)

            self.pet = f[f'{split}/pet'][:] if 'pet' in f[split] else None

            # [CV] d) máscara de pulsos (uint8, 1 = hora em evento); ausente nos h5 antigos
            self.pulse_mask = (f[f'{split}/pulse_mask'][:].astype(bool)
                               if 'pulse_mask' in f[split] else None)

            if 'twi_dist' in f['ottobacia']:
                self.twi_dist = torch.tensor(f['ottobacia/twi_dist'][:], dtype=torch.float32)
                self.twi_centers = torch.tensor(f['ottobacia/twi_centers'][:], dtype=torch.float32)
                self.twi_mean = torch.tensor(f['ottobacia/twi_mean'][:], dtype=torch.float32)
            else:
                self.twi_dist = self.twi_centers = self.twi_mean = None

        from ttd_scs_lstm.data.temporal import features_temporais
        self.hours, self.months = features_temporais(self.timestamps)

        self._create_valid_indices()
        self._preload_gpu_tensors()

    def _preload_gpu_tensors(self):
        self.precip_g = torch.as_tensor(self.precip, dtype=torch.float32, device=DEVICE)
        self.hours_g = torch.as_tensor(self.hours, dtype=torch.float32, device=DEVICE)
        self.months_g = torch.as_tensor(self.months, dtype=torch.float32, device=DEVICE)
        self.pet_g = (torch.as_tensor(self.pet, dtype=torch.float32, device=DEVICE)
                      if self.pet is not None else None)
        self.flow_t = torch.as_tensor(self.streamflow, dtype=torch.float32)
        self._ar_lb_g = torch.arange(self.lookback, device=DEVICE)
        self._ar_h_cpu = torch.arange(self.horizon)

    def _create_valid_indices(self):
        n_total = len(self.streamflow) - self.lookback - self.horizon + 1
        valid_indices = []
        self.n_excluidas_mascara = 0   # [CV] d)
        for i in range(n_total):
            target_start = i + self.lookback
            target = self.streamflow[target_start:target_start + self.horizon]
            if np.isnan(target).any():
                continue
            if np.isnan(self.precip[i:i + self.lookback]).any():
                continue
            # [CV] d) treino e validação: alvo dentro da máscara de pulsos fica de fora
            if (self.excluir_mascara and self.pulse_mask is not None
                    and self.pulse_mask[target_start:target_start + self.horizon].any()):
                self.n_excluidas_mascara += 1
                continue
            valid_indices.append(i)
        self.valid_indices = np.array(valid_indices)

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        return int(self.valid_indices[idx])

    def collate(self, batch_starts):
        starts_cpu = torch.tensor(batch_starts, dtype=torch.long)
        win = starts_cpu.to(DEVICE)[:, None] + self._ar_lb_g
        out = {
            'precip': self.precip_g[win],
            'hour': self.hours_g[win],
            'month': self.months_g[win],
        }
        if self.pet_g is not None:
            out['pet'] = self.pet_g[win]
        twin = (starts_cpu + self.lookback)[:, None] + self._ar_h_cpu
        out['target'] = self.flow_t[twin]
        return out

    def get_static_features(self):
        feats = {
            'cn_values': self.cn_2022,
            'tc_base_values': self.tc_base_h,
            'tc_manning_values': self.tc_manning_h,
            'area_km2': self.area_km2,
            'n_otto': len(self.cn_2022)
        }
        if self.twi_dist is not None:
            feats['twi_dist'] = self.twi_dist
            feats['twi_centers'] = self.twi_centers
            feats['twi_mean'] = self.twi_mean
        return feats


def create_dataloaders(h5_file, lookback, horizon, batch_size):
    # [CV] d) treino e validação sem as horas da máscara; teste com todas
    train_ds = AblationDataset(h5_file, 'train', lookback, horizon, excluir_mascara=True)
    val_ds = AblationDataset(h5_file, 'val', lookback, horizon, excluir_mascara=True)
    test_ds = AblationDataset(h5_file, 'test', lookback, horizon, excluir_mascara=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=train_ds.collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=val_ds.collate)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=test_ds.collate)

    return train_loader, val_loader, test_loader, train_ds.get_static_features()


# ==============================================================================
# MÉTRICAS (idêntico ao original)
# ==============================================================================

def compute_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    mask = ~np.isnan(target) & ~np.isnan(pred)
    pred = pred[mask]
    target = target[mask]

    if len(pred) == 0:
        return {'nse': np.nan, 'kge': np.nan, 'rmse': np.nan, 'pbias': np.nan}

    ss_res = np.sum((target - pred) ** 2)
    ss_tot = np.sum((target - np.mean(target)) ** 2)
    nse = 1 - ss_res / (ss_tot + 1e-10)

    r = np.corrcoef(pred, target)[0, 1] if len(pred) > 1 else 0
    alpha = np.std(pred) / (np.std(target) + 1e-10)
    beta = np.mean(pred) / (np.mean(target) + 1e-10)
    kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)

    rmse = np.sqrt(np.mean((pred - target) ** 2))
    pbias = 100 * np.sum(pred - target) / (np.sum(target) + 1e-10)

    return {'nse': nse, 'kge': kge, 'rmse': rmse, 'pbias': pbias, 'r': r}


# ==============================================================================
# TREINAMENTO (loss idêntica; [CV] g) conta os lotes pulados)
# ==============================================================================

def train_epoch(model, dataloader, optimizer, device, grad_clip=1.0):
    model.train()
    total_loss = 0
    n_batches = 0
    n_pulados = 0   # [CV] g) lotes pulados por NaN ou perda não finita
    n_vistos = 0

    for batch in dataloader:
        n_vistos += 1
        precip = batch['precip'].to(device)
        hour = batch['hour'].to(device)
        month = batch['month'].to(device)
        target = batch['target'].to(device)
        pet = batch['pet'].to(device) if 'pet' in batch else None

        if torch.isnan(precip).any() or torch.isnan(target).any():
            n_pulados += 1
            continue

        optimizer.zero_grad()

        if pet is not None and (hasattr(model, 'topmodel') or getattr(model, 'use_pet', False)):
            output = model(precip, hour, month, pet=pet)
        else:
            output = model(precip, hour, month)
        pred = output['pred']

        if torch.isnan(pred).any():
            n_pulados += 1
            continue

        target_log = torch.log1p(target)
        loss_log = F.mse_loss(pred, target_log)

        pred_exp = torch.expm1(F.relu(pred))
        loss_peaks = F.mse_loss(pred_exp, target) * 0.01

        loss = loss_log + loss_peaks
        if 'reg' in output:               # inerte nos modelos do P1 (herdado do piloto)
            loss = loss + output['reg']

        if torch.isnan(loss) or torch.isinf(loss):
            n_pulados += 1
            continue

        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1), n_pulados, n_vistos


def evaluate(model, dataloader, device):
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in dataloader:
            precip = batch['precip'].to(device)
            hour = batch['hour'].to(device)
            month = batch['month'].to(device)
            target = batch['target']
            pet = batch['pet'].to(device) if 'pet' in batch else None

            if pet is not None and (hasattr(model, 'topmodel') or getattr(model, 'use_pet', False)):
                output = model(precip, hour, month, pet=pet)
            else:
                output = model(precip, hour, month)
            pred_exp = output['pred_exp']

            all_preds.append(pred_exp.cpu())
            all_targets.append(target)

    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_targets = torch.cat(all_targets, dim=0).numpy()

    horizons = {'1h': 0, '3h': 2, '6h': 5, '12h': 11, '24h': 23}
    metrics_by_horizon = {}
    for name, idx in horizons.items():
        if idx < all_preds.shape[1]:
            metrics_by_horizon[name] = compute_metrics(all_preds[:, idx], all_targets[:, idx])
        else:
            metrics_by_horizon[name] = {'nse': np.nan, 'kge': np.nan, 'rmse': np.nan}

    main_idx = min(5, all_preds.shape[1] - 1)
    metrics_main = compute_metrics(all_preds[:, main_idx], all_targets[:, main_idx])

    return metrics_main, metrics_by_horizon, all_preds, all_targets


def create_optimizer(model, config: dict):
    """Cria optimizer com learning rates diferenciados (idêntico ao original)."""
    physics_params = []
    lstm_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if ('scs' in name or 'ttd' in name or 'duh' in name or 'topmodel' in name
                or 'baseflow' in name):
            physics_params.append(param)
        else:
            lstm_params.append(param)

    param_groups = []
    if lstm_params:
        param_groups.append({'params': lstm_params, 'lr': config['lr'], 'name': 'lstm'})
    if physics_params:
        param_groups.append({'params': physics_params, 'lr': config['lr'] * 10, 'name': 'physics'})

    return torch.optim.AdamW(param_groups, weight_decay=config['weight_decay'])


def train_model(model, train_loader, val_loader, config: dict, device, output_dir: Path,
                verbose: bool = True):
    optimizer = create_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=7, min_lr=1e-6
    )

    best_val_nse = -np.inf
    patience_counter = 0
    history = {'train_loss': [], 'val_nse': [], 'val_kge': [], 'epoch_time_s': [],
               'lotes_pulados': [], 'lotes_total': []}   # [CV] g)

    # ETA na fila gpuq (no-op fora dela; o executor tira o GPUQ_JOB_ID do treinador)
    import gpuq_progress as progress   # [CV] a)
    tr = progress.track(total_epochs=config['epochs'], name=model.name)

    iterator = range(config['epochs'])
    if verbose:
        iterator = tqdm(iterator, desc=f"Training {model.name}", mininterval=30)

    for epoch in iterator:
        t0 = time.perf_counter()
        train_loss, n_pulados, n_vistos = train_epoch(model, train_loader, optimizer, device,
                                                      grad_clip=config['grad_clip'])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        epoch_time = time.perf_counter() - t0

        val_metrics, _, _, _ = evaluate(model, val_loader, device)

        history['train_loss'].append(train_loss)
        history['val_nse'].append(val_metrics['nse'])
        history['val_kge'].append(val_metrics['kge'])
        history['epoch_time_s'].append(epoch_time)
        history['lotes_pulados'].append(n_pulados)
        history['lotes_total'].append(n_vistos)

        scheduler.step(val_metrics['nse'])
        tr.epoch(epoch + 1, metrics={'val_nse': float(val_metrics['nse']),
                                     'loss': float(train_loss)})

        if val_metrics['nse'] > best_val_nse:
            best_val_nse = val_metrics['nse']
            patience_counter = 0
            torch.save(model.state_dict(), output_dir / 'best_model.pt')
        else:
            patience_counter += 1

        if verbose:
            postfix = {'loss': f"{train_loss:.4f}", 'val_nse': f"{val_metrics['nse']:.3f}",
                       's/ep': f"{epoch_time:.1f}"}
            iterator.set_postfix(postfix)

        if patience_counter >= config['patience']:
            if verbose:
                print(f"\n  Early stopping at epoch {epoch+1}")
            break

    # Guard A1 (auditoria): falha explícita se nenhuma época salvou best_model.pt
    if not np.isfinite(best_val_nse) or not (output_dir / 'best_model.pt').exists():
        raise RuntimeError(
            f"Treino degenerado: best_val_nse={best_val_nse} (nenhuma epoca salvou best_model.pt)."
        )
    model.load_state_dict(torch.load(output_dir / 'best_model.pt', weights_only=True))
    tr.done(metrics={'best_val_nse': float(best_val_nse)})

    return history, best_val_nse


# ==============================================================================
# EXPERIMENTO ÚNICO
# ==============================================================================

def run_experiment(model_type: str, config: dict, train_loader, val_loader, test_loader,
                   static_features: dict, output_dir: Path, verbose: bool = True) -> dict:
    from models_ext import create_model_ext   # [CV] b) fábrica estendida

    t_run0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model = create_model_ext(
        model_type=model_type,
        cn_values=static_features['cn_values'],
        tc_base_values=static_features['tc_base_values'],
        tc_manning_values=static_features['tc_manning_values'],
        area_km2=static_features['area_km2'],
        twi_dist=static_features.get('twi_dist'),
        twi_centers=static_features.get('twi_centers'),
        twi_mean=static_features.get('twi_mean'),
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        horizon=config['horizon'],
        device=DEVICE,
    )

    model_name = model.name
    n_params = sum(p.numel() for p in model.parameters())

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Modelo: {model_name}")
        print(f"  Parametros: {n_params:,}")
        print(f"{'='*60}")

    exp_dir = output_dir            # [CV] g) sem subpasta com o nome do modelo
    exp_dir.mkdir(parents=True, exist_ok=True)

    history, best_val_nse = train_model(model, train_loader, val_loader, config, DEVICE,
                                        exp_dir, verbose)

    test_metrics_todas, test_by_horizon, test_preds, test_targets = evaluate(model, test_loader, DEVICE)

    # [CV] d) horas pontuadas: alvo fora da máscara de pulsos (horizonte 1)
    test_ds = test_loader.dataset
    target_idx = test_ds.valid_indices + test_ds.lookback          # hora absoluta do alvo
    target_ts = test_ds.timestamps[target_idx]
    if test_ds.pulse_mask is not None:
        mask_alvo = test_ds.pulse_mask[target_idx]
    else:
        mask_alvo = np.zeros(len(target_idx), dtype=bool)
    pont = ~mask_alvo
    test_metrics = compute_metrics(test_preds[pont, 0], test_targets[pont, 0])

    learned_params = {}
    if hasattr(model, 'get_learned_params'):
        learned_params = model.get_learned_params()

    if verbose:
        print(f"\n  Test NSE (horas pontuadas, {int(pont.sum())} de {len(pont)}): "
              f"{test_metrics['nse']:.4f}; todas as horas: {test_metrics_todas['nse']:.4f}")
        if learned_params:
            print(f"  Learned params: {learned_params}")

    elapsed_s = time.perf_counter() - t_run0
    epoch_times = history['epoch_time_s']
    fracao_pulada = [p / t if t else 0.0 for p, t in zip(history['lotes_pulados'], history['lotes_total'])]

    results = {
        'model_name': model_name,
        'model_type': model_type,
        'n_params': n_params,
        'config': config,
        'test_metrics': test_metrics,                  # [CV] d) horas pontuadas
        'test_metrics_todas': test_metrics_todas,      # [CV] d) todas as horas com vazão
        'n_test_janelas': int(len(pont)),
        'n_test_pontuadas': int(pont.sum()),
        'n_train_janelas': int(len(train_loader.dataset)),
        'n_val_janelas': int(len(val_loader.dataset)),
        'n_train_excluidas_mascara': int(train_loader.dataset.n_excluidas_mascara),
        'n_val_excluidas_mascara': int(val_loader.dataset.n_excluidas_mascara),
        'test_by_horizon': test_by_horizon,
        'learned_params': learned_params,
        'best_val_nse': best_val_nse,
        'epochs_trained': len(history['train_loss']),
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'vram_pico_mb': (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
        'elapsed_s': elapsed_s,
        'epoch_time_mean_s': float(np.mean(epoch_times)) if epoch_times else None,
        'epoch_time_median_s': float(np.median(epoch_times)) if epoch_times else None,
        'epoch_times_s': epoch_times,
        'val_nse_por_epoca': history['val_nse'],
        'train_loss_por_epoca': history['train_loss'],
        'lotes_pulados_por_epoca': history['lotes_pulados'],   # [CV] g)
        'lotes_total_por_epoca': history['lotes_total'],
        'fracao_pulada_max': max(fracao_pulada) if fracao_pulada else 0.0,
        'previsoes_finitas': bool(np.isfinite(test_preds).all()),
        'torch': torch.__version__,
    }

    with open(exp_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2, default=float)

    np.savez(
        exp_dir / 'predictions.npz',
        pred=test_preds,
        target=test_targets,
        target_idx=target_idx,
        target_ts=target_ts,          # [CV] g) epoch UTC do alvo
        pulse_mask=mask_alvo,         # [CV] d) 1 = hora fora das métricas
    )

    return results


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Uma rodada da CV anual do P1 (protocolo do submetido)")

    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--lookback", type=int, default=240)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--model", type=str, required=True, help="model_type")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--data-path", type=str, required=True)   # [CV] c)

    args = parser.parse_args()

    dataset_file = Path(args.data_path)
    if not dataset_file.exists():
        print(f"[ERRO] Dataset não encontrado: {dataset_file}")
        return 1

    config = {
        'hidden_size': args.hidden_size,
        'num_layers': args.num_layers,
        'dropout': 0.1,
        'lr': args.lr,
        'weight_decay': 1e-5,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'patience': args.patience,
        'grad_clip': 1.0,
        'lookback': args.lookback,
        'horizon': args.horizon
    }

    set_seed(args.seed)

    import ttd_scs_lstm
    origem_pacote = Path(ttd_scs_lstm.__file__).resolve()
    print("=" * 70)
    print("  CV anual do P1: uma rodada")
    print("=" * 70)
    print(f"\nDevice: {DEVICE}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    print(f"Pacote: {origem_pacote}")
    print(f"Seed: {args.seed}")
    print(f"Dataset: {dataset_file}")
    print(f"Modelo: {args.model}")
    print(f"Lookback: {args.lookback}h | Horizon: {args.horizon}h | Epochs: {args.epochs} "
          f"| Batch: {args.batch_size} | Patience: {args.patience}")
    if (AQUI / "vendor") not in origem_pacote.parents:
        print(f"[ERRO] o pacote ttd_scs_lstm não veio de {AQUI / 'vendor'}")
        return 1

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / 'config.json', 'w') as f:
        json.dump({'config': config, 'model_types': [args.model], 'timestamp': timestamp,
                   'seed': args.seed, 'data_path': str(dataset_file),
                   'pacote': str(origem_pacote)}, f, indent=2)

    print("\nCarregando dados...")
    train_loader, val_loader, test_loader, static_features = create_dataloaders(
        dataset_file, lookback=config['lookback'], horizon=config['horizon'],
        batch_size=config['batch_size'])

    print(f"  Train: {len(train_loader.dataset):,} samples "
          f"(fora pela máscara: {train_loader.dataset.n_excluidas_mascara})")
    print(f"  Val: {len(val_loader.dataset):,} samples "
          f"(fora pela máscara: {val_loader.dataset.n_excluidas_mascara})")
    print(f"  Test: {len(test_loader.dataset):,} samples")
    print(f"  Ottobacias: {static_features['n_otto']}")

    try:
        results = run_experiment(
            model_type=args.model, config=config,
            train_loader=train_loader, val_loader=val_loader, test_loader=test_loader,
            static_features=static_features, output_dir=run_dir, verbose=True,
        )
    except Exception as e:
        print(f"  [ERRO] {e}")
        import traceback
        traceback.print_exc()
        return 1

    nse_main = results.get('test_metrics', {}).get('nse', None)
    if nse_main is None or not np.isfinite(nse_main):
        print(f"\n[FALHA] NSE principal nao-finito: {nse_main}")
        return 1

    print(f"\n[OK] Resultados salvos em: {run_dir} | NSE@1h={nse_main:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
