"""
SentinelAI: Anomaly Detection Module
Detects unusual patterns in metrics using statistical analysis
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Optional
from datetime import datetime


@dataclass
class Anomaly:
    """Represents a detected anomaly"""
    metric_name: str
    current_value: float
    expected_value: float
    deviation: float
    severity: str
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
    
    def __str__(self):
        return (f"🔴 ANOMALY: {self.metric_name}\n"
                f"   Current: {self.current_value:.2f}%\n"
                f"   Expected: {self.expected_value:.2f}%\n"
                f"   Deviation: {self.deviation:.2f}%\n"
                f"   Severity: {self.severity}")


class AnomalyDetector:
    """
    Detects anomalies in metrics using Z-score and IQR methods
    """
    
    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        self.metrics_history = {
            'cpu': [],
            'memory': [],
            'disk': [],
            'network': []
        }
        self.baseline = {}
    
    def update_metrics(self, metrics: Dict):
        """Update metrics history"""
        for key in ['cpu', 'memory', 'disk', 'network']:
            if key in metrics:
                self.metrics_history[key].append(metrics[key])
                # Keep only window size
                if len(self.metrics_history[key]) > self.window_size:
                    self.metrics_history[key] = self.metrics_history[key][-self.window_size:]
    
    def detect_anomalies(self, metrics: Dict) -> List[Anomaly]:
        """
        Detect anomalies in current metrics
        
        Args:
            metrics: Current metric values
            
        Returns:
            List of detected anomalies
        """
        self.update_metrics(metrics)
        anomalies = []
        
        for metric_name, value in metrics.items():
            if metric_name == 'service':
                continue
                
            if len(self.metrics_history.get(metric_name, [])) < 5:
                continue
            
            anomaly = self._check_zscore_anomaly(metric_name, value)
            if anomaly:
                anomalies.append(anomaly)
        
        return anomalies
    
    def _check_zscore_anomaly(self, metric_name: str, current_value: float) -> Optional[Anomaly]:
        """Check if value is anomalous using Z-score method"""
        history = self.metrics_history.get(metric_name, [])
        
        if len(history) < 5:
            return None
        
        mean = np.mean(history[:-1])  # Exclude current value
        std = np.std(history[:-1])
        
        if std == 0:
            return None
        
        z_score = (current_value - mean) / std
        
        # Z-score > 2 is considered anomalous
        if abs(z_score) > 2:
            deviation = abs(current_value - mean)
            severity = self._calculate_severity(deviation, std)
            
            return Anomaly(
                metric_name=metric_name,
                current_value=current_value,
                expected_value=mean,
                deviation=deviation,
                severity=severity
            )
        
        return None
    
    def _calculate_severity(self, deviation: float, std: float) -> str:
        """Calculate anomaly severity based on deviation"""
        ratio = deviation / std if std > 0 else 0
        
        if ratio > 4:
            return "CRITICAL"
        elif ratio > 3:
            return "HIGH"
        elif ratio > 2.5:
            return "MEDIUM"
        else:
            return "LOW"
    
    def update_baseline(self, metrics: Dict):
        """Update baseline with current metrics (for training)"""
        for key, value in metrics.items():
            if key in self.baseline:
                # Exponential moving average
                self.baseline[key] = 0.9 * self.baseline[key] + 0.1 * value
            else:
                self.baseline[key] = value
    
    def get_statistics(self) -> Dict:
        """Get statistics for each metric"""
        stats = {}
        
        for metric_name, history in self.metrics_history.items():
            if len(history) > 0:
                stats[metric_name] = {
                    'mean': np.mean(history),
                    'std': np.std(history),
                    'min': np.min(history),
                    'max': np.max(history),
                    'current': history[-1] if history else 0
                }
        
        return stats
