"""ECoG-Tuning training script."""

import json
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from ecog_dataset import ECoGDataset, collate_fn
from whisper_linear import WhisperLinear
from hubert_linear import HuBERTLinear
from wav2vec_linear import Wav2Vec2Linear
from whisper_feature_extractor import WhisperFeatureExtractorWrapper
from audio_feature_extractor import AudioFeatureExtractorWrapper


def detect_model_type(model_name):
    """Detect model type from HuggingFace model name."""
    name_lower = model_name.lower()
    if 'whisper' in name_lower:
        return 'whisper'
    elif 'hubert' in name_lower:
        return 'hubert'
    elif 'wav2vec' in name_lower:
        return 'wav2vec'
    else:
        raise ValueError(
            f"Cannot detect model type from '{model_name}'. "
            "Name must contain 'whisper', 'hubert', or 'wav2vec'.")


def create_model(model_type, out_dim, model_name, n_electrodes, dropout):
    """Create model instance based on model type."""
    if model_type == 'whisper':
        return WhisperLinear(
            out_dim=out_dim, model_name=model_name,
            n_electrodes=n_electrodes, sampling_rate=16000, dropout=dropout)
    elif model_type == 'hubert':
        return HuBERTLinear(
            out_dim=out_dim, model_name=model_name,
            n_electrodes=n_electrodes, sampling_rate=16000, dropout=dropout)
    elif model_type == 'wav2vec':
        return Wav2Vec2Linear(
            out_dim=out_dim, model_name=model_name,
            n_electrodes=n_electrodes, sampling_rate=16000, dropout=dropout)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def create_feature_extractor(model_type, model_name):
    """Create feature extractor based on model type."""
    if model_type == 'whisper':
        return WhisperFeatureExtractorWrapper(
            model_name=model_name, sampling_rate=16000)
    else:
        return AudioFeatureExtractorWrapper(
            model_name=model_name, sampling_rate=16000)


def train_epoch(model, dataloader, optimizer, scheduler, criterion,
                feature_extractor, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for audios, targets in tqdm(dataloader, desc="Training"):
        with torch.no_grad():
            input_features = feature_extractor(audios)
        input_features = input_features.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        predictions = model(input_features)
        loss = criterion(predictions, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


def evaluate(model, dataloader, criterion, feature_extractor, device):
    """Evaluate on validation/test set. Returns (loss, correlation)."""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for audios, targets in tqdm(dataloader, desc="Evaluating"):
            input_features = feature_extractor(audios)
            input_features = input_features.to(device)
            targets = targets.to(device)

            predictions = model(input_features)
            loss = criterion(predictions, targets)

            total_loss += loss.item()
            n_batches += 1

            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())

    avg_loss = total_loss / n_batches

    pred_flat = torch.cat(all_predictions, dim=0).flatten().numpy()
    targ_flat = torch.cat(all_targets, dim=0).flatten().numpy()
    correlation = np.corrcoef(pred_flat, targ_flat)[0, 1]

    return avg_loss, correlation


def save_encoder_checkpoint(model, path):
    """Save only encoder parameters, excluding projection head and dropout."""
    encoder_state = {}
    for k, v in model.state_dict().items():
        if 'linear' not in k and 'dropout' not in k:
            encoder_state[k] = v
    torch.save(encoder_state, path)


def train_single(args, window, device):
    """Train a single model for one window on one device."""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model_type = detect_model_type(args.model_name)

    # Load subject config
    config_path = (Path(__file__).resolve().parent.parent
                   / 'datasets' / 'subject_configs.json')
    with open(config_path) as f:
        configs = json.load(f)
    n_electrodes = configs[f'P{args.subject:02d}']['n_electrodes']
    out_dim = n_electrodes * 102

    print(f"\n{'=' * 70}")
    print(f"Training: subject={args.subject}, window={window}, "
          f"model={model_type}, device={device}")
    print(f"Electrodes: {n_electrodes}, Output dim: {out_dim}")
    print(f"{'=' * 70}")

    # Dataset
    train_dataset = ECoGDataset(
        subject_id=args.subject, window=window,
        split='train', data_dir=args.data_dir)
    val_dataset = ECoGDataset(
        subject_id=args.subject, window=window,
        split='val', data_dir=args.data_dir)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=4, pin_memory=True)
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=4, pin_memory=True)

    print(f"Train: {len(train_dataset)} words, Val: {len(val_dataset)} words")

    # Model
    model = create_model(
        model_type, out_dim, args.model_name, n_electrodes, args.dropout
    ).to(device)

    # Feature extractor
    feature_extractor = create_feature_extractor(model_type, args.model_name)

    # Optimizer (Adam with separate lr for encoder and projection)
    optimizer = torch.optim.Adam([
        {'params': model.get_trainable_parameters(),
         'lr': args.lr_encoder, 'weight_decay': args.weight_decay},
        {'params': model.linear.parameters(),
         'lr': args.lr_projection, 'weight_decay': args.weight_decay * 2}
    ])

    # Scheduler (linear warmup 10% + linear decay)
    total_steps = len(train_loader) * args.num_epochs
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps,
        num_training_steps=total_steps)

    criterion = nn.MSELoss()

    # Training loop
    best_val_corr = -float('inf')
    patience_counter = 0
    overfitting_counter = 0
    min_delta = 0.001
    overfitting_threshold = 0.03  # max train-val loss gap before counting as overfitting

    window_label = 'Lang' if window == 'lang' else 'Speech'
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f'{model_type}_P{args.subject:02d}_{window_label}.pth'

    losses_dict = {
        'train_loss': [], 'val_loss': [], 'val_corr': [],
        'subject': args.subject, 'window': window,
        'model_type': model_type, 'n_electrodes': n_electrodes
    }

    for epoch in range(args.num_epochs):
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler,
            criterion, feature_extractor, device)

        val_loss, val_corr = evaluate(
            model, val_loader, criterion, feature_extractor, device)

        losses_dict['train_loss'].append(train_loss)
        losses_dict['val_loss'].append(val_loss)
        losses_dict['val_corr'].append(val_corr)

        print(f"Epoch {epoch+1}/{args.num_epochs}, "
              f"Train Loss: {train_loss:.6f}, "
              f"Val Loss: {val_loss:.6f}, "
              f"Val Corr: {val_corr:.4f}")

        # Track best validation correlation and save the best encoder.
        if val_corr > best_val_corr + min_delta:
            best_val_corr = val_corr
            patience_counter = 0
            save_encoder_checkpoint(model, save_path)
            print(f"  Saved best checkpoint: {save_path} (corr={val_corr:.4f})")
        else:
            patience_counter += 1

        # Monitor overfitting via the train-val loss gap.
        if train_loss - val_loss > overfitting_threshold:
            overfitting_counter += 1
        else:
            overfitting_counter = 0

        # Early stopping: validation correlation has stalled for `patience` epochs
        # together with sustained overfitting, or stalled for 1.5x patience regardless.
        if patience_counter >= args.patience and (
                overfitting_counter >= args.patience
                or patience_counter >= int(args.patience * 1.5)):
            print(f"Early stopping at epoch {epoch+1}")
            break

    # Save training log
    log_dir = save_dir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f'{model_type}_P{args.subject:02d}_{window_label}_losses.pkl'
    with open(log_path, 'wb') as f:
        pickle.dump(losses_dict, f)

    print(f"\nTraining complete. Best val corr: {best_val_corr:.4f}")
    print(f"Checkpoint: {save_path}")
    print(f"Log: {log_path}")


def main():
    parser = argparse.ArgumentParser(description='ECoG-Tuning training script')

    # Model
    parser.add_argument('--model_name', type=str, default='openai/whisper-small',
                        help='HuggingFace model name')
    parser.add_argument('--subject', type=int, required=True,
                        help='Subject number (1-9)')
    parser.add_argument('--window', type=str, default='lang',
                        choices=['lang', 'speech', 'both'],
                        help='Temporal window: lang, speech, or both')

    # Training (defaults from paper)
    parser.add_argument('--num_epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr_encoder', type=float, default=1e-5)
    parser.add_argument('--lr_projection', type=float, default=2e-5)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--patience', type=int, default=5)

    # Paths
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to preprocessed data')
    parser.add_argument('--save_dir', type=str, default='../outputs')

    # Device
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--device_lang', type=str, default='cuda:0',
                        help='GPU for Lang when --window both')
    parser.add_argument('--device_speech', type=str, default='cuda:1',
                        help='GPU for Speech when --window both')

    args = parser.parse_args()

    if args.window == 'both':
        import torch.multiprocessing as mp
        mp.set_start_method('spawn', force=True)

        p_lang = mp.Process(
            target=train_single, args=(args, 'lang', args.device_lang))
        p_speech = mp.Process(
            target=train_single, args=(args, 'speech', args.device_speech))

        p_lang.start()
        p_speech.start()
        p_lang.join()
        p_speech.join()
    else:
        train_single(args, args.window, args.device)


if __name__ == '__main__':
    main()
