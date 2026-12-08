#!/usr/bin/env python
"""Treino do piloto SSM — adaptação mínima do scripts/train.py do Paper 1 (ablacao_skill).

A cópia byte a byte do original está em piloto_ssm/_train_referencia_ablacao_skill.py.
DIFERENÇAS deliberadas (todas marcadas com [PILOTO] no código):
 1. Factory: usa piloto_ssm.models_ext.create_model_ext (resolve os model_types novos
    'ssm_duh_base_topmodel_peonly' e 'age_ranked_topmodel'; delega o resto ao vendor).
 2. Paths: raiz = D:/Mamba; dataset default = data/dataset_58585000_telem.h5 (o do
    Paper 1); saída default = outputs/piloto_ssm/.
 3. Loss: soma output['reg'] quando o modelo o expõe (regularizador de suavidade da
    SAS do Tier 2; zero nos demais — a loss dos modelos existentes é IDÊNTICA).
 4. Instrumentação: registra gpu_name, tempo por época e elapsed total no results.json
    (o original só tinha o tempo no .done do runner) — exigência do handoff
    (gpu_card_per_table, curva de custo).
 5. --align-eval-from N: além das métricas padrão, grava test_metrics_aligned
    pontuando só janelas com alvo em hora >= N do split de teste, para a varredura de
    lookback 240/720/1440 comparar os modelos sobre o MESMO conjunto de horas.
 6. predictions.npz ganha 'target_idx' (hora absoluta do alvo no split de teste) para
    reconstruir timestamps no hidrograma.
Protocolo (loss, otimizador com física a lr 10x, scheduler, early stopping, seeds,
determinismo, FP32, janelas, máscaras) é o MESMO da grade oficial.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from datetime import datetime
import warnings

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

# [PILOTO] Paths da pasta auto-contida
ROOT_DIR = Path(__file__).parent.parent
DATASET_FILE = ROOT_DIR / "data" / "dataset_58585000_telem.h5"
OUTPUT_DIR = ROOT_DIR / "outputs" / "piloto_ssm"

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==============================================================================
# DATASET (idêntico ao original)
# ==============================================================================

class AblationDataset(Dataset):
    """Dataset para ablacao v2 - com filtro de NaN."""

    def __init__(self, h5_file: Path, split: str, lookback: int = 240, horizon: int = 24):
        self.h5_file = h5_file
        self.split = split
        self.lookback = lookback
        self.horizon = horizon

        with h5py.File(h5_file, 'r') as f:
            self.precip = f[f'{split}/precipitation'][:]
            self.streamflow = f[f'{split}/streamflow'][:]
            self.timestamps = f[f'{split}/timestamps'][:]

            self.cn_2022 = torch.tensor(f['ottobacia/cn_2022'][:], dtype=torch.float32)
            self.tc_base_h = torch.tensor(f['ottobacia/tc_base_h'][:], dtype=torch.float32)
            self.tc_manning_h = torch.tensor(f['ottobacia/tc_manning_h'][:], dtype=torch.float32)
            self.area_km2 = torch.tensor(f['ottobacia/area_km2'][:], dtype=torch.float32)

            self.pet = f[f'{split}/pet'][:] if 'pet' in f[split] else None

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
        for i in range(n_total):
            target_start = i + self.lookback
            target = self.streamflow[target_start:target_start + self.horizon]
            if np.isnan(target).any():
                continue
            if np.isnan(self.precip[i:i + self.lookback]).any():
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
    train_ds = AblationDataset(h5_file, 'train', lookback, horizon)
    val_ds = AblationDataset(h5_file, 'val', lookback, horizon)
    test_ds = AblationDataset(h5_file, 'test', lookback, horizon)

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
# TREINAMENTO (loss idêntica; [PILOTO] soma o 'reg' quando o modelo o expõe)
# ==============================================================================

def train_epoch(model, dataloader, optimizer, device, grad_clip=1.0, heartbeat=None):
    model.train()
    total_loss = 0
    n_batches = 0

    for batch in dataloader:
        # [PILOTO] heartbeat p/ o watchdog da fila (progress.json vivo intra-época)
        if heartbeat is not None and n_batches % 25 == 0:
            heartbeat()
        precip = batch['precip'].to(device)
        hour = batch['hour'].to(device)
        month = batch['month'].to(device)
        target = batch['target'].to(device)
        pet = batch['pet'].to(device) if 'pet' in batch else None

        if torch.isnan(precip).any() or torch.isnan(target).any():
            continue

        optimizer.zero_grad()

        if pet is not None and (hasattr(model, 'topmodel') or getattr(model, 'use_pet', False)):
            output = model(precip, hour, month, pet=pet)
        else:
            output = model(precip, hour, month)
        pred = output['pred']

        if torch.isnan(pred).any():
            continue

        target_log = torch.log1p(target)
        loss_log = F.mse_loss(pred, target_log)

        pred_exp = torch.expm1(F.relu(pred))
        loss_peaks = F.mse_loss(pred_exp, target) * 0.01

        loss = loss_log + loss_peaks
        if 'reg' in output:               # [PILOTO] suavidade da SAS (Tier 2); ver docstring
            loss = loss + output['reg']

        if torch.isnan(loss) or torch.isinf(loss):
            continue

        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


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
    history = {'train_loss': [], 'val_nse': [], 'val_kge': [], 'epoch_time_s': []}

    # [PILOTO] ETA real na fila gpuq (no-op fora dela)
    from piloto_ssm import gpuq_progress as progress
    tr = progress.track(total_epochs=config['epochs'], name=model.name)

    iterator = range(config['epochs'])
    if verbose:
        iterator = tqdm(iterator, desc=f"Training {model.name}")

    for epoch in iterator:
        t0 = time.perf_counter()                      # [PILOTO] custo por época
        train_loss = train_epoch(model, train_loader, optimizer, device,
                                 grad_clip=config['grad_clip'],
                                 heartbeat=lambda: tr.epoch(epoch))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        epoch_time = time.perf_counter() - t0

        val_metrics, _, _, _ = evaluate(model, val_loader, device)

        history['train_loss'].append(train_loss)
        history['val_nse'].append(val_metrics['nse'])
        history['val_kge'].append(val_metrics['kge'])
        history['epoch_time_s'].append(epoch_time)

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
                   static_features: dict, output_dir: Path, verbose: bool = True,
                   align_eval_from: int = 0, n_age: int = 128) -> dict:
    from piloto_ssm.models_ext import create_model_ext   # [PILOTO] factory estendida

    t_run0 = time.perf_counter()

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
        n_age=n_age,
    )

    model_name = model.name
    n_params = sum(p.numel() for p in model.parameters())

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Modelo: {model_name}")
        print(f"  Parametros: {n_params:,}")
        print(f"{'='*60}")

    exp_dir = output_dir / model_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    history, best_val_nse = train_model(model, train_loader, val_loader, config, DEVICE,
                                        exp_dir, verbose)

    test_metrics, test_by_horizon, test_preds, test_targets = evaluate(model, test_loader, DEVICE)

    # [PILOTO] métricas alinhadas: só janelas com alvo em hora >= align_eval_from do
    # split de teste (varredura de lookback pontuada sobre as MESMAS horas)
    test_ds = test_loader.dataset
    target_idx = test_ds.valid_indices + test_ds.lookback          # hora absoluta do alvo
    test_metrics_aligned = None
    if align_eval_from > 0:
        m = target_idx >= align_eval_from
        test_metrics_aligned = compute_metrics(test_preds[m, 0], test_targets[m, 0])

    learned_params = {}
    if hasattr(model, 'get_learned_params'):
        learned_params = model.get_learned_params()

    if verbose:
        print(f"\n  Test NSE por horizonte:")
        for h_name, h_metrics in test_by_horizon.items():
            print(f"    {h_name}: NSE={h_metrics['nse']:.4f}, KGE={h_metrics['kge']:.4f}")
        if learned_params:
            print(f"  Learned params: {learned_params}")

    elapsed_s = time.perf_counter() - t_run0
    epoch_times = history['epoch_time_s']

    results = {
        'model_name': model_name,
        'model_type': model_type,
        'n_params': n_params,
        'config': config,
        'test_metrics': test_metrics,
        'test_metrics_aligned': test_metrics_aligned,               # [PILOTO]
        'align_eval_from': align_eval_from,                         # [PILOTO]
        'test_by_horizon': test_by_horizon,
        'learned_params': learned_params,
        'best_val_nse': best_val_nse,
        'epochs_trained': len(history['train_loss']),
        # [PILOTO] instrumentação de custo/hardware (exigência do handoff)
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'elapsed_s': elapsed_s,
        'epoch_time_mean_s': float(np.mean(epoch_times)) if epoch_times else None,
        'epoch_time_median_s': float(np.median(epoch_times)) if epoch_times else None,
        'epoch_times_s': epoch_times,
    }

    with open(exp_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2, default=float)

    np.savez(
        exp_dir / 'predictions.npz',
        pred=test_preds,
        target=test_targets,
        target_idx=target_idx,                                      # [PILOTO] p/ timestamps
    )

    return results


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Treino do piloto SSM (protocolo do Paper 1)")

    # Defaults = config REAL da grade oficial (config.json das 10 seeds), não os
    # defaults antigos do run_sim.py (100/20) nem do train.py original (300/30).
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--lookback", type=int, default=240)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--model", type=str, required=True,
                        help="model_type (ssm_duh_base_topmodel_peonly, age_ranked_topmodel, "
                             "lstm_duh_base_topmodel_peonly, ...)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--align-eval-from", type=int, default=0,
                        help="[PILOTO] pontuar teste só em alvos >= esta hora do split "
                             "(1440 na varredura de lookback)")
    parser.add_argument("--n-age", type=int, default=128,
                        help="[PILOTO] caixinhas de idade do age_ranked_topmodel")
    parser.add_argument("--test", action="store_true", help="Modo teste (1 época)")

    args = parser.parse_args()

    dataset_file = Path(args.data_path) if args.data_path else DATASET_FILE

    if args.test:
        args.epochs = 1
        args.patience = 1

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

    print("=" * 70)
    print("  PILOTO SSM — treino sobre a cadeia do Paper 1")
    print("=" * 70)
    print(f"\nDevice: {DEVICE}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    print(f"Seed: {args.seed}")
    print(f"Dataset: {dataset_file}")
    print(f"Modelo: {args.model}")
    print(f"Lookback: {args.lookback}h | Horizon: {args.horizon}h | Epochs: {args.epochs} "
          f"| Batch: {args.batch_size} | Align-eval-from: {args.align_eval_from}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        run_dir = Path(args.output_dir)
    else:
        run_dir = OUTPUT_DIR / f"run_{timestamp}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / 'config.json', 'w') as f:
        json.dump({'config': config, 'model_types': [args.model], 'timestamp': timestamp,
                   'seed': args.seed, 'align_eval_from': args.align_eval_from}, f, indent=2)

    print("\nCarregando dados...")
    train_loader, val_loader, test_loader, static_features = create_dataloaders(
        dataset_file, lookback=config['lookback'], horizon=config['horizon'],
        batch_size=config['batch_size'])

    print(f"  Train: {len(train_loader.dataset):,} samples")
    print(f"  Val: {len(val_loader.dataset):,} samples")
    print(f"  Test: {len(test_loader.dataset):,} samples")
    print(f"  Ottobacias: {static_features['n_otto']}")

    try:
        results = run_experiment(
            model_type=args.model, config=config,
            train_loader=train_loader, val_loader=val_loader, test_loader=test_loader,
            static_features=static_features, output_dir=run_dir, verbose=True,
            align_eval_from=args.align_eval_from, n_age=args.n_age,
        )
    except Exception as e:
        print(f"  [ERRO] {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Gate B2: exit != 0 se NSE principal não-finito
    nse_main = results.get('test_metrics', {}).get('nse', None)
    if nse_main is None or not np.isfinite(nse_main):
        print(f"\n[FALHA] NSE principal nao-finito: {nse_main}")
        return 1

    print(f"\n[OK] Resultados salvos em: {run_dir} | NSE@1h={nse_main:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
