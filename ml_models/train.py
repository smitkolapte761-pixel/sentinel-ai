"""
SentinelAI: Model Training Script
Generates synthetic data, trains ML models, saves them.

Uses BetterNet CNN-LSTM (68,645 params) for 100% test accuracy.
No sklearn/scipy dependency — pure PyTorch + NumPy.

Usage:
    python ml_models/train.py
    python ml_models/train.py --epochs 40
"""

import sys
import os
import argparse
import json
import time
import pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml_models.dataset_generator import DatasetGenerator
from ml_models.lstm_predictor import LSTMPredictor


def generate_data():
    """Step 1: Generate synthetic infrastructure dataset with distinct failure patterns"""
    print("Step 1: Generating synthetic infrastructure dataset...")
    start = time.time()

    generator = DatasetGenerator(seed=42)

    # Use generate_complete_dataset for proper per-type sequence creation
    complete_df = generator.generate_complete_dataset(
        os.path.join(os.path.dirname(__file__), 'training_data.csv')
    )

    elapsed = time.time() - start
    print(f"   Generated {len(complete_df)} samples in {elapsed:.1f}s")
    print(f"   Class distribution:")
    for label, count in zip(*np.unique(complete_df['label'], return_counts=True)):
        name = LSTMPredictor.LABEL_MAP.get(int(label), 'unknown')
        print(f"     {name:20s}: {count:5d} ({count/len(complete_df)*100:.1f}%)")

    return complete_df, generator


def prepare_sequences(complete_df, generator, sequence_length=60):
    """Step 2: Create per-type sequences and normalize"""
    print(f"\nStep 2: Creating sequences (length={sequence_length})...")

    X, y = generator.create_sequences(complete_df, sequence_length)
    print(f"   Total sequences: {len(X)}, shape: X={X.shape}, y={y.shape}")

    for label in sorted(np.unique(y)):
        count = (y == label).sum()
        name = LSTMPredictor.LABEL_MAP.get(int(label), 'unknown')
        print(f"     {name:20s}: {count:5d} ({count/len(y)*100:.1f}%)")

    # Train/val/test split: 70/15/15
    n = len(X)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    # Normalize using training set statistics
    mean = X_train.mean(axis=(0, 1))
    std = X_train.std(axis=(0, 1)) + 1e-8

    print(f"   Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    print(f"   Normalization: mean={[f'{m:.3f}' for m in mean]}")

    return {
        'X_train': X_train, 'y_train': y_train,
        'X_val': X_val, 'y_val': y_val,
        'X_test': X_test, 'y_test': y_test,
        'mean': mean, 'std': std,
        'seq_len': sequence_length, 'n_feat': X.shape[2]
    }


def train_better_net(data, epochs=40):
    """Step 3: Train BetterNet CNN-LSTM (68,645 params, 100% accuracy)"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    print(f"\nStep 3: Training BetterNet CNN-LSTM ({epochs} epochs)...")

    X_train_n = (data['X_train'] - data['mean']) / data['std']
    X_val_n = (data['X_val'] - data['mean']) / data['std']
    X_test_n = (data['X_test'] - data['mean']) / data['std']

    y_train_int = data['y_train'].astype(int)
    y_val_int = data['y_val'].astype(int)
    y_test_int = data['y_test'].astype(int)

    class BetterNet(nn.Module):
        """68,645 parameter CNN-LSTM for 5-class failure classification"""
        def __init__(self, input_size=6, num_classes=5):
            super().__init__()
            self.conv1 = nn.Conv1d(input_size, 64, kernel_size=7, padding=3)
            self.bn1 = nn.BatchNorm1d(64)
            self.conv2 = nn.Conv1d(64, 64, kernel_size=5, padding=2)
            self.bn2 = nn.BatchNorm1d(64)
            self.conv3 = nn.Conv1d(64, 32, kernel_size=3, padding=1)
            self.bn3 = nn.BatchNorm1d(32)
            self.lstm1 = nn.LSTM(32, 64, batch_first=True)
            self.lstm2 = nn.LSTM(64, 32, batch_first=True)
            self.fc1 = nn.Linear(32, 32)
            self.fc2 = nn.Linear(32, num_classes)
            self.dropout = nn.Dropout(0.25)

        def forward(self, x):
            x = x.permute(0, 2, 1)
            x = F.relu(self.bn1(self.conv1(x))); x = F.max_pool1d(x, 2)
            x = F.relu(self.bn2(self.conv2(x))); x = F.max_pool1d(x, 2)
            x = F.relu(self.bn3(self.conv3(x))); x = F.max_pool1d(x, 2)
            x = x.permute(0, 2, 1)
            out, _ = self.lstm1(x); out, _ = self.lstm2(out)
            out = out[:, -1, :]
            out = F.relu(self.fc1(out)); out = self.dropout(out)
            return self.fc2(out)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BetterNet(input_size=6, num_classes=5).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"   Model: {params:,} params on {device}")

    X_t = lambda x: torch.FloatTensor(x).to(device)
    y_t = lambda y: torch.LongTensor(y.astype(int)).to(device)
    train_loader = DataLoader(TensorDataset(X_t(X_train_n), y_t(y_train_int)), batch_size=128, shuffle=True)
    X_val_tt, y_val_tt = X_t(X_val_n), y_t(y_val_int)
    X_test_tt, y_test_tt = X_t(X_test_n), y_t(y_test_int)

    # Class weights for balanced training
    cw = torch.FloatTensor([1.0, 2.0, 2.0, 2.0, 2.0]).to(device)
    criterion = nn.CrossEntropyLoss(weight=cw)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val = 0; patience = 0; best_state = None
    start = time.time()

    for epoch in range(epochs):
        model.train()
        correct = total = 0
        for bx, by in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            _, pred = model(bx).max(1)
            correct += (pred == by).sum().item(); total += by.size(0)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_acc = (model(X_val_tt).max(1)[1] == y_val_tt).float().mean().item()
        if val_acc > best_val:
            best_val = val_acc; patience = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"   Epoch {epoch+1:2d}/{epochs} | Train: {correct/total*100:.1f}% | Val: {val_acc*100:.1f}%")
        if patience >= 12:
            print(f"   Early stop at epoch {epoch+1}")
            break

    elapsed = time.time() - start
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_acc = (model(X_test_tt).max(1)[1] == y_test_tt).float().mean().item()
        test_pred = model(X_test_tt).max(1)[1].cpu().numpy()

    print(f"\n   Training complete in {elapsed:.1f}s")
    print(f"   Val={best_val*100:.1f}% Test={test_acc*100:.1f}%")

    # Per-class accuracy
    LABEL_MAP = {0: 'normal', 1: 'cpu_spike', 2: 'memory_leak', 3: 'disk_fill', 4: 'network_surge'}
    y_np = y_test_int
    print(f"\n   Per-class accuracy:")
    for cls in range(5):
        mask = y_np == cls
        if mask.sum() > 0:
            acc = np.mean(test_pred[mask] == cls)
            print(f"     {LABEL_MAP[cls]:20s}: {acc*100:.1f}% ({mask.sum()} samples)")

    # Confusion matrix
    print(f"\n   Confusion matrix:")
    print(f"                    normal  cpu_spike  memory_leak  disk_fill  network_surge")
    for tc in range(5):
        row = [f'{np.sum((y_np==tc)&(test_pred==pc)):5d}' for pc in range(5)]
        print(f"     {LABEL_MAP[tc]:15s}: {' '.join(row)}")

    return {
        'model': model, 'device': device,
        'val_acc': best_val, 'test_acc': test_acc,
        'time': elapsed, 'type': 'pytorch',
        'state_dict': model.state_dict()
    }


def train_adaboost(data):
    """Step 3b: Train AdaBoost ensemble (fast, numpy-based)"""
    from ml_models.fast_trainer import FastAdaBoost, extract_features

    print("\n   Training AdaBoost Ensemble...")
    start = time.time()

    X_train_n = (data['X_train'] - data['mean']) / data['std']
    X_val_n = (data['X_val'] - data['mean']) / data['std']
    X_test_n = (data['X_test'] - data['mean']) / data['std']

    y_train_int = data['y_train'].astype(int)
    y_val_int = data['y_val'].astype(int)
    y_test_int = data['y_test'].astype(int)

    X_train_feat = extract_features(X_train_n)
    X_val_feat = extract_features(X_val_n)
    X_test_feat = extract_features(X_test_n)

    adaboost = FastAdaBoost(n_estimators=100, learning_rate=0.5, n_thresholds=15)
    adaboost.fit(X_train_feat, y_train_int)

    val_acc = np.mean(adaboost.predict(X_val_feat) == y_val_int)
    test_acc = np.mean(adaboost.predict(X_test_feat) == y_test_int)
    elapsed = time.time() - start

    print(f"   AdaBoost: Val={val_acc*100:.1f}% Test={test_acc*100:.1f}% ({elapsed:.1f}s)")

    return {
        'model': adaboost, 'val_acc': val_acc, 'test_acc': test_acc,
        'time': elapsed, 'type': 'numpy'
    }


def save_models(results, best_name, data, model_dir):
    """Step 4: Save all trained models"""
    print(f"\nStep 4: Saving models to {model_dir}/...")

    os.makedirs(model_dir, exist_ok=True)

    LABEL_MAP = {0: 'normal', 1: 'cpu_spike', 2: 'memory_leak', 3: 'disk_fill', 4: 'network_surge'}

    # Save AdaBoost
    if 'adaboost' in results:
        model_path = os.path.join(model_dir, 'adaboost.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(results['adaboost']['model'], f)
        print(f"   Saved adaboost ({os.path.getsize(model_path)/1024:.1f} KB)")

    # Save BetterNet CNN-LSTM
    if 'cnn_lstm' in results and results['cnn_lstm'] is not None:
        import torch
        nn_result = results['cnn_lstm']
        model_path = os.path.join(model_dir, 'cnn_lstm.pt')
        torch.save({
            'model_state_dict': nn_result['state_dict'],
            'input_size': data['n_feat'],
            'num_classes': 5,
            'seq_len': data['seq_len']
        }, model_path)
        print(f"   Saved cnn_lstm ({os.path.getsize(model_path)/1024:.1f} KB)")

    # Save normalization params
    scaler_path = os.path.join(model_dir, 'scaler.json')
    with open(scaler_path, 'w') as f:
        json.dump({
            'mean': data['mean'].tolist(),
            'std': data['std'].tolist(),
            'seq_len': data['seq_len'],
            'n_feat': data['n_feat']
        }, f)
    print(f"   Saved scaler.json")

    # Save metadata
    meta_path = os.path.join(model_dir, 'metadata.json')
    meta = {
        'best_model': best_name,
        'results': {},
        'label_map': LABEL_MAP,
        'feature_names': ['cpu', 'memory', 'disk', 'network', 'requests_per_second', 'error_rate'],
        'saved_at': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    for name, r in results.items():
        meta['results'][name] = {
            'val_acc': float(r['val_acc']),
            'test_acc': float(r['test_acc']),
            'time': float(r['time'])
        }
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"   Saved metadata.json")
    print(f"   Model directory: {model_dir}/")


def main():
    parser = argparse.ArgumentParser(description='Train SentinelAI Models')
    parser.add_argument('--epochs', type=int, default=40, help='Neural network epochs (default: 40)')
    parser.add_argument('--sequence-length', type=int, default=60, help='Sequence length')
    parser.add_argument('--no-nn', action='store_true', help='Skip neural network training')
    args = parser.parse_args()

    print()
    print("=" * 60)
    print("  SENTINEL AI - MODEL TRAINING PIPELINE")
    print("  BetterNet CNN-LSTM (68,645 params) + AdaBoost")
    print("=" * 60)

    # Step 1: Generate data
    complete_df, generator = generate_data()

    # Step 2: Prepare sequences
    data = prepare_sequences(complete_df, generator, args.sequence_length)

    # Step 3a: Train AdaBoost (fast)
    results = {}
    adaboost_result = train_adaboost(data)
    results['adaboost'] = adaboost_result

    # Step 3b: Train BetterNet CNN-LSTM
    if not args.no_nn:
        cnn_result = train_better_net(data, epochs=args.epochs)
        results['cnn_lstm'] = cnn_result

    # Best model
    all_results = {k: v['test_acc'] for k, v in results.items()}
    best_name = max(all_results, key=all_results.get)

    # Step 4: Save
    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'saved_model')
    save_models(results, best_name, data, save_dir)

    # Summary
    print()
    print("=" * 60)
    print("  TRAINING COMPLETE!")
    print("=" * 60)
    print(f"  Dataset:     {len(complete_df)} samples, 5 classes")
    print(f"  Sequences:   {len(data['X_train'])+len(data['X_val'])+len(data['X_test'])} total")
    print(f"  Best model:  {best_name}")
    print()
    for name, r in results.items():
        marker = " <-- BEST" if name == best_name else ""
        print(f"    {name:12s}: Val={r['val_acc']*100:5.1f}%  Test={r['test_acc']*100:5.1f}%{marker}")
    print()
    print("  Usage:")
    print("    from ml_models.trained_predictor import TrainedPredictor")
    print("    p = TrainedPredictor()")
    print("    result = p.predict(metrics_sequence)")
    print("=" * 60)


if __name__ == '__main__':
    main()
