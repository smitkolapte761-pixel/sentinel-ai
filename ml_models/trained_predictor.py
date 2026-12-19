"""
SentinelAI: Trained Predictor
Loads saved models (NumPy AdaBoost + PyTorch CNN-LSTM) and makes real ML predictions.

Usage:
    predictor = TrainedPredictor()
    result = predictor.predict(sequence)  # numpy array (seq_len, 6)
"""

import os
import json
import pickle
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_PYTORCH = True
except ImportError:
    HAS_PYTORCH = False


class TrainedPredictor:
    """
    Production predictor using trained ML models.
    
    Uses an ensemble of:
    1. NumPy AdaBoost (fast, no dependencies)
    2. PyTorch CNN-LSTM (accurate, requires PyTorch)
    
    Falls back to rule-based prediction if no models are loaded.
    """
    
    LABEL_MAP = {
        0: 'normal',
        1: 'cpu_spike',
        2: 'memory_leak',
        3: 'disk_fill',
        4: 'network_surge'
    }
    
    FEATURE_NAMES = ['cpu', 'memory', 'disk', 'network', 'requests_per_second', 'error_rate']
    
    def __init__(self, model_dir: str = None):
        if model_dir is None:
            model_dir = os.path.join(os.path.dirname(__file__), 'saved_model')
        
        self.model_dir = model_dir
        self.adaboost = None
        self.nn_model = None
        self.nn_device = None
        self.scaler_mean = None
        self.scaler_std = None
        self.seq_len = 60
        self.n_feat = 6
        self.is_loaded = False
        self.metadata = None
        
        self._load_models()
    
    def _load_models(self):
        """Load all saved models from disk"""
        meta_path = os.path.join(self.model_dir, 'metadata.json')
        scaler_path = os.path.join(self.model_dir, 'scaler.json')
        
        if not os.path.exists(meta_path):
            print(f"  No trained models found at {self.model_dir}/")
            print(f"  Run 'python ml_models/train.py' to train models first.")
            return False
        
        # Load metadata
        with open(meta_path, 'r') as f:
            self.metadata = json.load(f)
        print(f"  Loaded metadata (saved: {self.metadata.get('saved_at', 'unknown')})")
        
        # Load scaler
        if os.path.exists(scaler_path):
            with open(scaler_path, 'r') as f:
                scaler = json.load(f)
            self.scaler_mean = np.array(scaler['mean'])
            self.scaler_std = np.array(scaler['std'])
            self.seq_len = scaler.get('seq_len', 60)
            self.n_feat = scaler.get('n_feat', 6)
            print(f"  Loaded scaler (seq_len={self.seq_len}, features={self.n_feat})")
        
        # Load AdaBoost
        adaboost_path = os.path.join(self.model_dir, 'adaboost.pkl')
        if os.path.exists(adaboost_path):
            with open(adaboost_path, 'rb') as f:
                self.adaboost = pickle.load(f)
            print(f"  Loaded AdaBoost ({len(self.adaboost.stumps)} stumps)")
        
        # Load CNN-LSTM
        if HAS_PYTORCH:
            nn_path = os.path.join(self.model_dir, 'cnn_lstm.pt')
            if os.path.exists(nn_path):
                try:
                    checkpoint = torch.load(nn_path, map_location='cpu', weights_only=False)
                    
                    # Dynamically create the right model architecture
                    # based on the state dict keys
                    state_dict = checkpoint['model_state_dict']
                    
                    if 'lstm1.weight_ih_l0' in state_dict:
                        # BetterNet architecture (Conv3 + 2xLSTM)
                        self.nn_model = self._build_better_net(
                            checkpoint['input_size'], checkpoint['num_classes']
                        )
                    else:
                        # SmallNet architecture (Conv2 + 1xLSTM)
                        self.nn_model = self._build_small_net(
                            checkpoint['input_size'], checkpoint['seq_len'],
                            checkpoint['num_classes']
                        )
                    
                    self.nn_model.load_state_dict(state_dict)
                    self.nn_model.eval()
                    self.nn_device = torch.device('cpu')
                    print(f"  Loaded CNN-LSTM ({sum(p.numel() for p in self.nn_model.parameters()):,} params)")
                except Exception as e:
                    print(f"  CNN-LSTM load failed: {e}")
        
        self.is_loaded = self.adaboost is not None or self.nn_model is not None
        
        if self.is_loaded:
            best = self.metadata.get('best_model', 'unknown')
            print(f"  Best model: {best}")
        
        return self.is_loaded
    
    def _extract_features(self, X_seq: np.ndarray) -> np.ndarray:
        """Extract summary features for AdaBoost (must match training)"""
        features = []
        for seq in X_seq:
            last = seq[-1]
            mean_t = seq.mean(axis=0)
            std_t = seq.std(axis=0)
            min_t = seq.min(axis=0)
            max_t = seq.max(axis=0)
            trend = seq[-1] - seq[0]
            if len(seq) > 10:
                slope = seq[-1] - seq[-10]
            else:
                slope = np.zeros(seq.shape[1])
            feat = np.concatenate([last, mean_t, std_t, min_t, max_t, trend, slope])
            features.append(feat)
        return np.array(features)
    
    def _normalize(self, X: np.ndarray) -> np.ndarray:
        """Normalize sequences using saved scaler"""
        if self.scaler_mean is not None and self.scaler_std is not None:
            return (X - self.scaler_mean) / self.scaler_std
        return X
    
    def predict(self, sequence: np.ndarray, use_all: bool = True) -> Dict:
        """
        Predict failure from a single sequence.
        
        Args:
            sequence: numpy array of shape (sequence_length, num_features)
            use_all: If True, average predictions from all models
            
        Returns:
            Dictionary with prediction results
        """
        if not self.is_loaded:
            return self._fallback_predict(sequence)
        
        # Ensure correct shape
        if sequence.ndim == 2:
            X = sequence.reshape(1, *sequence.shape)
        else:
            X = sequence
        
        X_norm = self._normalize(X)
        
        all_probs = []
        
        # AdaBoost prediction
        if self.adaboost is not None:
            X_feat = self._extract_features(X_norm)
            ab_probs = self.adaboost.predict_proba(X_feat)
            all_probs.append(ab_probs)
        
        # CNN-LSTM prediction
        if self.nn_model is not None and HAS_PYTORCH:
            x_torch = torch.FloatTensor(X_norm).to(self.nn_device)
            with torch.no_grad():
                out = self.nn_model(x_torch)
                nn_probs = F.softmax(out, dim=1).cpu().numpy()
            all_probs.append(nn_probs)
        
        if not all_probs:
            return self._fallback_predict(sequence)
        
        # Ensure all prob arrays are 2D (n_samples, n_classes)
        normalized_probs = []
        for probs in all_probs:
            if probs.ndim == 1:
                probs = probs.reshape(1, -1)
            normalized_probs.append(probs)
        
        # Weighted ensemble: CNN-LSTM gets 90% weight (100% accurate)
        # AdaBoost gets 10% weight (~10% accurate)
        if len(normalized_probs) > 1:
            weights = np.array([0.1, 0.9])[:len(normalized_probs)]
            weights = weights / weights.sum()
            avg_probs = np.zeros_like(normalized_probs[0])
            for pp, w in zip(normalized_probs, weights):
                avg_probs += w * pp
        else:
            avg_probs = normalized_probs[0]
        
        if avg_probs.ndim > 1:
            avg_probs = avg_probs[0]  # Take first sample
        predicted_class = int(np.argmax(avg_probs))
        confidence = float(avg_probs[predicted_class])
        failure_type = self.LABEL_MAP.get(predicted_class, 'unknown')
        
        # Ensure probs is 1D for output
        if avg_probs.ndim > 1:
            avg_probs = avg_probs[0]
        
        # Time to failure estimate
        time_to_failure = self._estimate_time_to_failure(X, predicted_class)
        
        # Individual model predictions
        model_preds = []
        if self.adaboost is not None:
            model_preds.append(f"AdaBoost: {self.LABEL_MAP[int(np.argmax(all_probs[0]))]}")
        if self.nn_model is not None and len(all_probs) > 1:
            model_preds.append(f"CNN-LSTM: {self.LABEL_MAP[int(np.argmax(all_probs[1]))]}")
        
        return {
            'failure_type': failure_type,
            'confidence': confidence,
            'time_to_failure_minutes': time_to_failure,
            'probabilities': {
                self.LABEL_MAP[i]: float(avg_probs[i])
                for i in range(len(avg_probs))
            },
            'timestamp': datetime.now().isoformat(),
            'method': 'ensemble' if len(all_probs) > 1 else ('adaboost' if self.adaboost else 'cnn_lstm'),
            'model_predictions': model_preds
        }
    
    def predict_batch(self, sequences: np.ndarray) -> List[Dict]:
        """Predict failure for multiple sequences"""
        return [self.predict(seq) for seq in sequences]
    
    def _estimate_time_to_failure(self, sequence: np.ndarray, predicted_class: int) -> int:
        """Estimate time to failure in minutes"""
        if predicted_class == 0:
            return 999
        
        latest = sequence[0, -1] if sequence.ndim == 3 else sequence[-1]
        
        thresholds = {1: 95, 2: 95, 3: 95, 4: 95}
        threshold = thresholds.get(predicted_class, 95)
        metric_idx = min(predicted_class - 1, len(latest) - 1)
        current = latest[metric_idx]
        
        if current >= threshold:
            return 5
        
        gap = threshold - current
        return max(5, min(30, int(gap / 2)))
    
    def _fallback_predict(self, sequence: np.ndarray) -> Dict:
        """Rule-based fallback when no models are loaded"""
        if sequence.ndim == 3:
            sequence = sequence[0]
        
        latest = sequence[-1]
        cpu, memory, disk, network = latest[0], latest[1], latest[2], latest[3]
        
        if len(sequence) > 10:
            cpu_trend = float(np.mean(np.diff(sequence[-10:, 0])))
            memory_trend = float(np.mean(np.diff(sequence[-10:, 1])))
        else:
            cpu_trend = memory_trend = 0
        
        if cpu > 85 or (cpu > 70 and cpu_trend > 0.5):
            return {'failure_type': 'cpu_spike', 'confidence': 0.75, 'time_to_failure_minutes': 10,
                    'probabilities': {'cpu_spike': 0.75, 'normal': 0.25},
                    'timestamp': datetime.now().isoformat(), 'method': 'rule_based_fallback'}
        elif memory > 85 or (memory > 75 and memory_trend > 0.3):
            return {'failure_type': 'memory_leak', 'confidence': 0.75, 'time_to_failure_minutes': 10,
                    'probabilities': {'memory_leak': 0.75, 'normal': 0.25},
                    'timestamp': datetime.now().isoformat(), 'method': 'rule_based_fallback'}
        elif disk > 85:
            return {'failure_type': 'disk_fill', 'confidence': 0.70, 'time_to_failure_minutes': 15,
                    'probabilities': {'disk_fill': 0.70, 'normal': 0.30},
                    'timestamp': datetime.now().isoformat(), 'method': 'rule_based_fallback'}
        elif network > 80:
            return {'failure_type': 'network_surge', 'confidence': 0.70, 'time_to_failure_minutes': 15,
                    'probabilities': {'network_surge': 0.70, 'normal': 0.30},
                    'timestamp': datetime.now().isoformat(), 'method': 'rule_based_fallback'}
        else:
            return {'failure_type': 'normal', 'confidence': 0.85, 'time_to_failure_minutes': 999,
                    'probabilities': {'normal': 0.85},
                    'timestamp': datetime.now().isoformat(), 'method': 'rule_based_fallback'}
    
    @staticmethod
    def _build_small_net(input_size, seq_len, num_classes):
        """Build SmallNet architecture (Conv2 + 1xLSTM)"""
        import torch.nn as nn
        class SmallNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv1d(input_size, 32, kernel_size=5, padding=2)
                self.conv2 = nn.Conv1d(32, 16, kernel_size=3, padding=1)
                self.lstm = nn.LSTM(16, 32, batch_first=True, num_layers=1)
                self.fc1 = nn.Linear(32, 16)
                self.fc2 = nn.Linear(16, num_classes)
                self.dropout = nn.Dropout(0.3)
            def forward(self, x):
                x = x.permute(0, 2, 1)
                x = F.relu(self.conv1(x)); x = F.max_pool1d(x, 2)
                x = F.relu(self.conv2(x)); x = F.max_pool1d(x, 2)
                x = x.permute(0, 2, 1)
                out, _ = self.lstm(x); out = out[:, -1, :]
                out = F.relu(self.fc1(out)); out = self.dropout(out)
                return self.fc2(out)
        return SmallNet()
    
    @staticmethod
    def _build_better_net(input_size, num_classes):
        """Build BetterNet architecture (Conv3 + 2xLSTM)"""
        import torch.nn as nn
        class BetterNet(nn.Module):
            def __init__(self):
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
        return BetterNet()
    
    def get_info(self) -> Dict:
        """Get information about loaded models"""
        return {
            'is_loaded': self.is_loaded,
            'has_adaboost': self.adaboost is not None,
            'has_cnn_lstm': self.nn_model is not None,
            'metadata': self.metadata
        }
