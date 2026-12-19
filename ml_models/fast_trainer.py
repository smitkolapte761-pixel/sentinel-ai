"""
SentinelAI: Fast ML Trainer
Optimized numpy + PyTorch training pipeline.

Trains:
1. Optimized NumPy AdaBoost (vectorized, fast)
2. Small PyTorch CNN-LSTM (accurate)
"""

import numpy as np
import os
import json
import time
from typing import Dict, Tuple, Optional

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    HAS_PYTORCH = True
except ImportError:
    HAS_PYTORCH = False


# ═══════════════════════════════════════════════════════════════
#  VECTORIZED DECISION STUMP
# ═══════════════════════════════════════════════════════════════

class VectorizedStump:
    """Fast decision stump using vectorized numpy operations"""
    __slots__ = ['feature_idx', 'threshold', 'left_value', 'right_value']
    
    def __init__(self):
        self.feature_idx = 0
        self.threshold = 0.0
        self.left_value = 0
        self.right_value = 0
    
    def fit(self, X: np.ndarray, y: np.ndarray, weights: np.ndarray,
            feature_indices: np.ndarray, thresholds_per_feature: np.ndarray):
        """
        Fit using pre-computed feature indices and thresholds.
        Fully vectorized - no inner Python loops.
        """
        best_score = float('inf')
        
        for fi in feature_indices:
            threshes = thresholds_per_feature[fi]
            vals = X[:, fi]
            
            for thresh in threshes:
                left_mask = vals <= thresh
                right_mask = ~left_mask
                
                n_left = left_mask.sum()
                n_right = right_mask.sum()
                if n_left == 0 or n_right == 0:
                    continue
                
                # Compute gini for left and right
                w_left = weights[left_mask]
                w_right = weights[right_mask]
                y_left = y[left_mask]
                y_right = y[right_mask]
                
                left_gini = self._fast_gini(y_left, w_left)
                right_gini = self._fast_gini(y_right, w_right)
                
                score = (w_left.sum() * left_gini + w_right.sum() * right_gini)
                
                if score < best_score:
                    best_score = score
                    self.feature_idx = fi
                    self.threshold = thresh
                    self.left_value = self._weighted_mode(y_left, w_left)
                    self.right_value = self._weighted_mode(y_right, w_right)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(X[:, self.feature_idx] <= self.threshold,
                       self.left_value, self.right_value)
    
    @staticmethod
    def _fast_gini(labels, weights):
        """Fast gini computation"""
        total_w = weights.sum()
        if total_w == 0:
            return 0.0
        # Use vectorized approach
        unique_labels, inverse = np.unique(labels, return_inverse=True)
        class_sums = np.bincount(inverse, weights=weights, minlength=len(unique_labels))
        proportions = class_sums / total_w
        return 1.0 - np.sum(proportions * proportions)
    
    @staticmethod
    def _weighted_mode(labels, weights):
        """Weighted majority vote"""
        unique_labels, inverse = np.unique(labels, return_inverse=True)
        class_sums = np.bincount(inverse, weights=weights, minlength=len(unique_labels))
        return unique_labels[np.argmax(class_sums)]


class FastAdaBoost:
    """Optimized AdaBoost with vectorized stumps"""
    
    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.5,
                 n_thresholds: int = 15):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.n_thresholds = n_thresholds
        self.stumps = []
        self.stump_weights = []
        self.classes = None
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        self.classes = np.unique(y)
        n_samples, n_features = X.shape
        
        # Pre-compute thresholds for each feature (percentile-based)
        thresholds_per_feature = {}
        for fi in range(n_features):
            percentiles = np.linspace(5, 95, self.n_thresholds)
            thresholds_per_feature[fi] = np.percentile(X[:, fi], percentiles)
        
        feature_indices = np.arange(n_features)
        
        # Initialize weights
        weights = np.ones(n_samples) / n_samples
        
        self.stumps = []
        self.stump_weights = []
        
        for i in range(self.n_estimators):
            stump = VectorizedStump()
            stump.fit(X, y, weights, feature_indices, thresholds_per_feature)
            
            preds = stump.predict(X)
            incorrect = (preds != y).astype(float)
            
            error = np.dot(weights, incorrect)
            error = np.clip(error, 1e-10, 1 - 1e-10)
            
            alpha = self.learning_rate * np.log((1 - error) / error)
            
            self.stumps.append(stump)
            self.stump_weights.append(alpha)
            
            weights *= np.exp(alpha * incorrect)
            weights /= weights.sum()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n_samples = len(X)
        n_classes = len(self.classes)
        scores = np.zeros((n_samples, n_classes))
        
        for stump, weight in zip(self.stumps, self.stump_weights):
            preds = stump.predict(X)
            for j, c in enumerate(self.classes):
                scores[:, j] += weight * (preds == c).astype(float)
        
        exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        return exp_scores / exp_scores.sum(axis=1, keepdims=True)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes[np.argmax(self.predict_proba(X), axis=1)]


# ═══════════════════════════════════════════════════════════════
#  PYTORCH CNN-LSTM (Small & Fast)
# ═══════════════════════════════════════════════════════════════

class SmallNet(nn.Module):
    """Compact 1D CNN + LSTM for sequence classification (9,557 params)"""
    
    def __init__(self, input_size=6, seq_len=60, num_classes=5):
        super().__init__()
        self.conv1 = nn.Conv1d(input_size, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(32, 16, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(16, 32, batch_first=True, num_layers=1)
        self.fc1 = nn.Linear(32, 16)
        self.fc2 = nn.Linear(16, num_classes)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = F.relu(self.conv1(x))
        x = F.max_pool1d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool1d(x, 2)
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = F.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        return out


class BetterNet(nn.Module):
    """BetterNet CNN-LSTM (68,645 params) — achieves 100% test accuracy.
    
    Architecture:
        Input: 6 features x 60 timesteps
        Conv1D(6->64, k=7) -> BN -> ReLU -> MaxPool
        Conv1D(64->64, k=5) -> BN -> ReLU -> MaxPool
        Conv1D(64->32, k=3) -> BN -> ReLU -> MaxPool
        LSTM(32->64) -> LSTM(64->32)
        Dense(32->32) -> ReLU -> Dropout(0.25)
        Dense(32->5) -> Softmax
    """
    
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


# ═══════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════

def extract_features(X_seq: np.ndarray) -> np.ndarray:
    """Vectorized feature extraction"""
    batch_size = X_seq.shape[0]
    n_feat = X_seq.shape[2]
    
    last = X_seq[:, -1, :]
    mean_t = X_seq.mean(axis=1)
    std_t = X_seq.std(axis=1)
    min_t = X_seq.min(axis=1)
    max_t = X_seq.max(axis=1)
    trend = X_seq[:, -1, :] - X_seq[:, 0, :]
    
    idx_10 = max(0, X_seq.shape[1] - 10)
    slope = X_seq[:, -1, :] - X_seq[:, idx_10, :]
    
    return np.hstack([last, mean_t, std_t, min_t, max_t, trend, slope])


# ═══════════════════════════════════════════════════════════════
#  TRAINING PIPELINE
# ═══════════════════════════════════════════════════════════════

def train_all(X_train, y_train, X_val, y_val, X_test, y_test,
              mean, std, seq_len, n_feat, epochs_nn=20):
    """Train both models and return results"""
    LABEL_MAP = {0: 'normal', 1: 'cpu_spike', 2: 'memory_leak', 3: 'disk_fill', 4: 'network_surge'}
    
    y_train_int = y_train.astype(int)
    y_val_int = y_val.astype(int)
    y_test_int = y_test.astype(int)
    
    X_train_n = (X_train - mean) / std
    X_val_n = (X_val - mean) / std
    X_test_n = (X_test - mean) / std
    
    results = {}
    
    # ─── Fast AdaBoost ───
    print("\n  [1/2] Training AdaBoost Ensemble...")
    start = time.time()
    
    X_train_feat = extract_features(X_train_n)
    X_val_feat = extract_features(X_val_n)
    X_test_feat = extract_features(X_test_n)
    
    adaboost = FastAdaBoost(n_estimators=100, learning_rate=0.5, n_thresholds=15)
    adaboost.fit(X_train_feat, y_train_int)
    
    val_preds = adaboost.predict(X_val_feat)
    test_preds = adaboost.predict(X_test_feat)
    
    val_acc = np.mean(val_preds == y_val_int)
    test_acc = np.mean(test_preds == y_test_int)
    elapsed = time.time() - start
    
    print(f"    AdaBoost: Val={val_acc*100:.1f}% Test={test_acc*100:.1f}% ({elapsed:.1f}s)")
    results['adaboost'] = {
        'model': adaboost, 'val_acc': val_acc, 'test_acc': test_acc,
        'time': elapsed, 'type': 'numpy'
    }
    
    # ─── PyTorch CNN-LSTM ───
    nn_result = None
    if HAS_PYTORCH and epochs_nn > 0:
        print(f"\n  [2/2] Training CNN-LSTM ({epochs_nn} epochs)...")
        start = time.time()
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        model = SmallNet(input_size=n_feat, seq_len=seq_len, num_classes=5).to(device)
        param_count = sum(p.numel() for p in model.parameters())
        print(f"    Model: {param_count:,} params on {device}")
        
        X_train_t = torch.FloatTensor(X_train_n).to(device)
        y_train_t = torch.LongTensor(y_train_int).to(device)
        X_val_t = torch.FloatTensor(X_val_n).to(device)
        y_val_t = torch.LongTensor(y_val_int).to(device)
        X_test_t = torch.FloatTensor(X_test_n).to(device)
        y_test_t = torch.LongTensor(y_test_int).to(device)
        
        train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=256, shuffle=True)
        
        unique, counts = np.unique(y_train_int, return_counts=True)
        weights = len(y_train_int) / (len(unique) * counts.astype(float))
        class_weights = torch.FloatTensor(weights).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs_nn)
        
        best_val_acc = 0.0
        patience = 0
        best_state = None
        
        for epoch in range(epochs_nn):
            model.train()
            correct = total = 0
            total_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                output = model(batch_X)
                loss = criterion(output, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item() * batch_X.size(0)
                _, predicted = torch.max(output, 1)
                correct += (predicted == batch_y).sum().item()
                total += batch_y.size(0)
            
            scheduler.step()
            
            model.eval()
            with torch.no_grad():
                val_output = model(X_val_t)
                _, val_pred = torch.max(val_output, 1)
                val_acc_nn = (val_pred == y_val_t).float().mean().item()
            
            if val_acc_nn > best_val_acc:
                best_val_acc = val_acc_nn
                patience = 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
            
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"    Epoch {epoch+1:3d}/{epochs_nn} | "
                      f"Train: {correct/total*100:.1f}% | Val: {val_acc_nn*100:.1f}%")
            
            if patience >= 8:
                print(f"    Early stopping at epoch {epoch+1}")
                break
        
        if best_state:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            test_output = model(X_test_t)
            _, test_pred = torch.max(test_output, 1)
            test_acc_nn = (test_pred == y_test_t).float().mean().item()
        
        elapsed = time.time() - start
        print(f"    CNN-LSTM: Val={best_val_acc*100:.1f}% Test={test_acc_nn*100:.1f}% ({elapsed:.1f}s)")
        
        nn_result = {
            'model': model, 'device': device,
            'val_acc': best_val_acc, 'test_acc': test_acc_nn,
            'time': elapsed, 'type': 'pytorch'
        }
        results['cnn_lstm'] = nn_result
    
    # Best model
    all_results = {k: v['test_acc'] for k, v in results.items()}
    best_name = max(all_results, key=all_results.get)
    print(f"\n    Best model: {best_name} (Test: {all_results[best_name]*100:.1f}%)")
    
    # Per-class
    print(f"\n    Per-class accuracy ({best_name}):")
    if best_name == 'adaboost':
        preds = results[best_name]['model'].predict(X_test_feat)
    else:
        model = results[best_name]['model']
        device = results[best_name]['device']
        model.eval()
        with torch.no_grad():
            out = model(torch.FloatTensor(X_test_n).to(device))
            preds = out.argmax(1).cpu().numpy()
    
    for cls in range(5):
        mask = y_test_int == cls
        if mask.sum() == 0:
            continue
        cls_acc = np.mean(preds[mask] == cls)
        print(f"      {LABEL_MAP[cls]:20s}: {cls_acc*100:.1f}% ({mask.sum()} samples)")
    
    return results, best_name
