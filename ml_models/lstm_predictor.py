"""
SentinelAI: LSTM Predictor (PyTorch)
Deep Learning model for infrastructure failure prediction.
Uses a real LSTM neural network trained on synthetic infrastructure data.
"""

import numpy as np
import os
import json
from typing import Dict, List, Tuple, Optional
from datetime import datetime

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    HAS_PYTORCH = True
except ImportError:
    HAS_PYTORCH = False


class LSTMNetwork(nn.Module):
    """
    LSTM neural network for failure classification.
    
    Architecture:
        Input (6 features x 60 timesteps)
        → LSTM(128, hidden) → BatchNorm → Dropout
        → LSTM(64, hidden)  → BatchNorm → Dropout  
        → LSTM(32, hidden)  → BatchNorm → Dropout
        → Dense(32) → Dropout
        → Dense(5) softmax output
    """
    
    def __init__(self, input_size: int = 6, hidden_sizes: List[int] = None,
                 num_classes: int = 5, dropout: float = 0.3):
        super(LSTMNetwork, self).__init__()
        
        if hidden_sizes is None:
            hidden_sizes = [128, 64, 32]
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.num_classes = num_classes
        
        # LSTM layers
        self.lstm1 = nn.LSTM(input_size, hidden_sizes[0], batch_first=True)
        self.bn1 = nn.BatchNorm1d(hidden_sizes[0])
        self.dropout1 = nn.Dropout(dropout)
        
        self.lstm2 = nn.LSTM(hidden_sizes[0], hidden_sizes[1], batch_first=True)
        self.bn2 = nn.BatchNorm1d(hidden_sizes[1])
        self.dropout2 = nn.Dropout(dropout)
        
        self.lstm3 = nn.LSTM(hidden_sizes[1], hidden_sizes[2], batch_first=True)
        self.bn3 = nn.BatchNorm1d(hidden_sizes[2])
        self.dropout3 = nn.Dropout(dropout * 0.7)
        
        # Dense layers
        self.fc1 = nn.Linear(hidden_sizes[2], 32)
        self.fc2 = nn.Linear(32, num_classes)
    
    def forward(self, x):
        # x shape: (batch, seq_len, features)
        
        # LSTM block 1
        out, _ = self.lstm1(x)
        out = self.bn1(out[:, -1, :])  # Take last timestep
        out = self.dropout1(out)
        
        # LSTM block 2
        out = out.unsqueeze(1)  # Add seq dim back for next LSTM
        out, _ = self.lstm2(out)
        out = self.bn2(out[:, -1, :])
        out = self.dropout2(out)
        
        # LSTM block 3
        out = out.unsqueeze(1)
        out, _ = self.lstm3(out)
        out = self.bn3(out[:, -1, :])
        out = self.dropout3(out)
        
        # Dense layers
        out = F.relu(self.fc1(out))
        out = self.dropout2(out)
        out = self.fc2(out)
        
        return out


class LSTMPredictor:
    """
    LSTM-based failure prediction model.
    
    Uses a real PyTorch LSTM neural network trained on synthetic
    infrastructure metrics data. Falls back to rule-based prediction
    only if PyTorch is unavailable.
    
    Classes:
        0: normal
        1: cpu_spike
        2: memory_leak
        3: disk_fill
        4: network_surge
    """
    
    LABEL_MAP = {
        0: 'normal',
        1: 'cpu_spike',
        2: 'memory_leak',
        3: 'disk_fill',
        4: 'network_surge'
    }
    
    FEATURE_NAMES = ['cpu', 'memory', 'disk', 'network', 'requests_per_second', 'error_rate']
    
    def __init__(self, sequence_length: int = 60, num_features: int = 6):
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.model = None
        self.scaler_mean = None
        self.scaler_std = None
        self.is_trained = False
        self.device = torch.device('cuda' if HAS_PYTORCH and torch.cuda.is_available() else 'cpu')
        
        # Training metadata
        self.training_history = []
        self.best_accuracy = 0.0
    
    def build_model(self) -> Optional[nn.Module]:
        """Build the LSTM model architecture"""
        if not HAS_PYTORCH:
            print("⚠️  PyTorch not installed. Using rule-based fallback.")
            return None
        
        model = LSTMNetwork(
            input_size=self.num_features,
            num_classes=5,
            dropout=0.3
        )
        model = model.to(self.device)
        
        param_count = sum(p.numel() for p in model.parameters())
        print(f"🧠 LSTM model built: {param_count:,} parameters")
        print(f"   Device: {self.device}")
        
        self.model = model
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              epochs: int = 50, batch_size: int = 32,
              learning_rate: float = 0.001) -> Dict:
        """
        Train the LSTM model on real data.
        
        Args:
            X_train: Training sequences (samples, timesteps, features)
            y_train: Training labels (samples,)
            X_val: Validation sequences
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Adam optimizer learning rate
            
        Returns:
            Training history dict with loss and accuracy per epoch
        """
        if not HAS_PYTORCH:
            print("⚠️  PyTorch not available. Using rule-based fallback.")
            self.is_trained = True
            return {'method': 'rule_based'}
        
        if self.model is None:
            self.build_model()
        
        print(f"\n{'='*60}")
        print(f"  TRAINING LSTM MODEL")
        print(f"{'='*60}")
        print(f"  Training samples:   {len(X_train)}")
        print(f"  Validation samples: {len(X_val) if X_val is not None else 'N/A'}")
        print(f"  Sequence length:    {self.sequence_length}")
        print(f"  Features:           {self.num_features}")
        print(f"  Epochs:             {epochs}")
        print(f"  Batch size:         {batch_size}")
        print(f"  Learning rate:      {learning_rate}")
        print(f"{'='*60}\n")
        
        # Convert to PyTorch tensors
        X_train_t = torch.FloatTensor(X_train).to(self.device)
        y_train_t = torch.LongTensor(y_train.astype(int)).to(self.device)
        
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # Validation data
        val_loader = None
        if X_val is not None and y_val is not None:
            X_val_t = torch.FloatTensor(X_val).to(self.device)
            y_val_t = torch.LongTensor(y_val.astype(int)).to(self.device)
            val_dataset = TensorDataset(X_val_t, y_val_t)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Class weights for imbalanced data
        unique, counts = np.unique(y_train, return_counts=True)
        weights = len(y_train) / (len(unique) * counts.astype(float))
        class_weights = torch.FloatTensor(weights).to(self.device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
        
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        best_val_acc = 0.0
        patience_counter = 0
        max_patience = 15
        
        for epoch in range(epochs):
            # --- Training ---
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item() * batch_X.size(0)
                _, predicted = torch.max(outputs, 1)
                train_correct += (predicted == batch_y).sum().item()
                train_total += batch_y.size(0)
            
            train_loss /= train_total
            train_acc = train_correct / train_total
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            
            # --- Validation ---
            val_loss = 0.0
            val_acc = 0.0
            if val_loader is not None:
                self.model.eval()
                val_correct = 0
                val_total = 0
                
                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        outputs = self.model(batch_X)
                        loss = criterion(outputs, batch_y)
                        val_loss += loss.item() * batch_X.size(0)
                        _, predicted = torch.max(outputs, 1)
                        val_correct += (predicted == batch_y).sum().item()
                        val_total += batch_y.size(0)
                
                val_loss /= val_total
                val_acc = val_correct / val_total
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)
            
            scheduler.step(val_loss if val_loader else train_loss)
            
            # Early stopping check
            current_acc = val_acc if val_loader else train_acc
            if current_acc > best_val_acc:
                best_val_acc = current_acc
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Print progress
            if (epoch + 1) % 5 == 0 or epoch == 0 or (epoch + 1) == epochs:
                val_str = f" | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.1f}%" if val_loader else ""
                print(f"  Epoch {epoch+1:3d}/{epochs} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.1f}%{val_str}")
            
            if patience_counter >= max_patience:
                print(f"\n  ⏹  Early stopping at epoch {epoch+1} (no improvement for {max_patience} epochs)")
                break
        
        self.is_trained = True
        self.best_accuracy = best_val_acc
        self.training_history = history
        
        print(f"\n{'='*60}")
        print(f"  TRAINING COMPLETE")
        print(f"  Best accuracy: {best_val_acc*100:.1f}%")
        print(f"{'='*60}")
        
        return history
    
    def predict(self, sequence: np.ndarray) -> Dict:
        """
        Predict failure from a sequence of metrics.
        
        Args:
            sequence: Array of shape (sequence_length, num_features) or (1, seq, features)
            
        Returns:
            Dictionary with prediction results
        """
        # If not trained or no model, use rule-based fallback
        if not self.is_trained or self.model is None:
            return self._fallback_predict(sequence)
        
        # Ensure correct shape
        if sequence.ndim == 2:
            sequence = sequence.reshape(1, self.sequence_length, self.num_features)
        
        # Normalize
        if self.scaler_mean is not None and self.scaler_std is not None:
            sequence = (sequence - self.scaler_mean) / self.scaler_std
        
        # Predict with PyTorch
        self.model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(sequence).to(self.device)
            outputs = self.model(x)
            probs = F.softmax(outputs, dim=1).cpu().numpy()[0]
        
        predicted_class = int(np.argmax(probs))
        confidence = float(probs[predicted_class])
        failure_type = self.LABEL_MAP.get(predicted_class, 'unknown')
        
        time_to_failure = self._estimate_time_to_failure(sequence, predicted_class)
        
        return {
            'failure_type': failure_type,
            'confidence': confidence,
            'time_to_failure_minutes': time_to_failure,
            'probabilities': {
                self.LABEL_MAP[i]: float(probs[i])
                for i in range(len(probs))
            },
            'timestamp': datetime.now().isoformat(),
            'method': 'lstm_pytorch'
        }
    
    def predict_batch(self, sequences: np.ndarray) -> List[Dict]:
        """Predict failure for multiple sequences at once"""
        return [self.predict(seq) for seq in sequences]
    
    def _estimate_time_to_failure(self, sequence: np.ndarray, predicted_class: int) -> int:
        """Estimate time to failure in minutes based on how far metrics are from critical thresholds"""
        if predicted_class == 0:  # Normal
            return 999
        
        latest = sequence[0, -1] if sequence.ndim == 3 else sequence[-1]
        
        thresholds = {1: 95, 2: 95, 3: 95, 4: 95}
        threshold = thresholds.get(predicted_class, 95)
        
        # Map class to the relevant metric index
        metric_idx = predicted_class - 1 if predicted_class <= 4 else 0
        current = latest[metric_idx]
        
        if current >= threshold:
            return 5  # Imminent
        
        gap = threshold - current
        return max(5, min(30, int(gap / 2)))
    
    def _fallback_predict(self, sequence: np.ndarray) -> Dict:
        """
        Rule-based fallback prediction when ML model is not available.
        Uses statistical trend analysis.
        """
        if sequence.ndim == 3:
            sequence = sequence[0]
        
        latest = sequence[-1]
        cpu, memory, disk, network, rps, error_rate = latest
        
        # Calculate trends
        if len(sequence) > 10:
            recent = sequence[-10:]
            cpu_trend = float(np.mean(np.diff(recent[:, 0])))
            memory_trend = float(np.mean(np.diff(recent[:, 1])))
            disk_trend = float(np.mean(np.diff(recent[:, 2])))
            network_trend = float(np.mean(np.diff(recent[:, 3])))
        else:
            cpu_trend = memory_trend = disk_trend = network_trend = 0.0
        
        if cpu > 85 or (cpu > 70 and cpu_trend > 0.5):
            return {
                'failure_type': 'cpu_spike',
                'confidence': min(0.95, 0.7 + abs(cpu_trend) * 0.2),
                'time_to_failure_minutes': max(1, int((100 - cpu) / max(cpu_trend, 0.1))),
                'probabilities': {'cpu_spike': 0.85, 'normal': 0.15},
                'timestamp': datetime.now().isoformat(),
                'method': 'rule_based_fallback'
            }
        elif memory > 85 or (memory > 75 and memory_trend > 0.3):
            return {
                'failure_type': 'memory_leak',
                'confidence': min(0.95, 0.7 + abs(memory_trend) * 0.2),
                'time_to_failure_minutes': max(1, int((100 - memory) / max(memory_trend, 0.1))),
                'probabilities': {'memory_leak': 0.85, 'normal': 0.15},
                'timestamp': datetime.now().isoformat(),
                'method': 'rule_based_fallback'
            }
        elif disk > 85 or (disk > 75 and disk_trend > 0.2):
            return {
                'failure_type': 'disk_fill',
                'confidence': min(0.90, 0.65 + abs(disk_trend) * 0.25),
                'time_to_failure_minutes': max(1, int((100 - disk) / max(disk_trend, 0.05))),
                'probabilities': {'disk_fill': 0.80, 'normal': 0.20},
                'timestamp': datetime.now().isoformat(),
                'method': 'rule_based_fallback'
            }
        elif network > 80 or (network > 65 and network_trend > 0.4):
            return {
                'failure_type': 'network_surge',
                'confidence': min(0.90, 0.65 + abs(network_trend) * 0.2),
                'time_to_failure_minutes': max(1, int((100 - network) / max(network_trend, 0.1))),
                'probabilities': {'network_surge': 0.80, 'normal': 0.20},
                'timestamp': datetime.now().isoformat(),
                'method': 'rule_based_fallback'
            }
        else:
            return {
                'failure_type': 'normal',
                'confidence': 0.85,
                'time_to_failure_minutes': 999,
                'probabilities': {'normal': 0.85},
                'timestamp': datetime.now().isoformat(),
                'method': 'rule_based_fallback'
            }
    
    def save_model(self, path: str):
        """Save trained model + scaler params to disk"""
        if self.model is None:
            print("No model to save")
            return
        
        os.makedirs(path, exist_ok=True)
        
        # Save PyTorch model
        model_path = os.path.join(path, 'lstm_model.pt')
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'input_size': self.num_features,
            'hidden_sizes': self.model.hidden_sizes,
            'num_classes': self.model.num_classes,
        }, model_path)
        
        # Save scaler params
        scaler_path = os.path.join(path, 'scaler_params.json')
        scaler_data = {}
        if self.scaler_mean is not None:
            scaler_data['mean'] = self.scaler_mean.tolist()
        if self.scaler_std is not None:
            scaler_data['std'] = self.scaler_std.tolist()
        with open(scaler_path, 'w') as f:
            json.dump(scaler_data, f)
        
        # Save training metadata
        meta_path = os.path.join(path, 'model_metadata.json')
        meta = {
            'sequence_length': self.sequence_length,
            'num_features': self.num_features,
            'best_accuracy': self.best_accuracy,
            'is_trained': self.is_trained,
            'feature_names': self.FEATURE_NAMES,
            'label_map': {str(k): v for k, v in self.LABEL_MAP.items()},
            'saved_at': datetime.now().isoformat(),
            'training_history': {
                k: [float(v) for v in vals]
                for k, vals in self.training_history.items()
            } if self.training_history else {}
        }
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        
        print(f"💾 Model saved to: {path}/")
        print(f"   - lstm_model.pt ({os.path.getsize(model_path) / 1024:.1f} KB)")
        print(f"   - scaler_params.json")
        print(f"   - model_metadata.json")
    
    def load_model(self, path: str) -> bool:
        """Load a trained model from disk"""
        if not HAS_PYTORCH:
            print("⚠️  PyTorch not available. Cannot load model.")
            return False
        
        model_path = os.path.join(path, 'lstm_model.pt')
        scaler_path = os.path.join(path, 'scaler_params.json')
        meta_path = os.path.join(path, 'model_metadata.json')
        
        if not os.path.exists(model_path):
            print(f"❌ No trained model found at {model_path}")
            return False
        
        # Load metadata
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            self.sequence_length = meta.get('sequence_length', self.sequence_length)
            self.num_features = meta.get('num_features', self.num_features)
            self.best_accuracy = meta.get('best_accuracy', 0)
        
        # Load model
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        
        self.model = LSTMNetwork(
            input_size=checkpoint['input_size'],
            hidden_sizes=checkpoint['hidden_sizes'],
            num_classes=checkpoint['num_classes']
        ).to(self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Load scaler
        if os.path.exists(scaler_path):
            with open(scaler_path, 'r') as f:
                scaler_data = json.load(f)
            if 'mean' in scaler_data:
                self.scaler_mean = np.array(scaler_data['mean'])
            if 'std' in scaler_data:
                self.scaler_std = np.array(scaler_data['std'])
        
        self.is_trained = True
        print(f"✅ Model loaded from: {path}/")
        print(f"   Best accuracy: {self.best_accuracy*100:.1f}%")
        return True
    
    def set_scaler(self, mean: np.ndarray, std: np.ndarray):
        """Set normalization parameters"""
        self.scaler_mean = mean
        self.scaler_std = std
    
    def get_model_summary(self) -> str:
        """Get model architecture summary"""
        if self.model is None:
            return "No model loaded. Using rule-based predictor."
        
        lines = []
        lines.append(f"LSTM Network ({sum(p.numel() for p in self.model.parameters()):,} parameters)")
        lines.append(f"  Input: {self.num_features} features x {self.sequence_length} timesteps")
        for i, hs in enumerate(self.model.hidden_sizes):
            lines.append(f"  LSTM {i+1}: {hs} hidden units")
        lines.append(f"  Output: {self.model.num_classes} classes")
        lines.append(f"  Device: {self.device}")
        lines.append(f"  Trained: {self.is_trained} | Best accuracy: {self.best_accuracy*100:.1f}%")
        return '\n'.join(lines)
