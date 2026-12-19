"""
SentinelAI: Failure Prediction Engine
Uses statistical analysis and pattern matching to predict infrastructure failures
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Optional
from enum import Enum
from datetime import datetime, timedelta
import json


class FailureType(Enum):
    """Types of failures SentinelAI can predict"""
    CPU_OVERLOAD = "cpu_overload"
    MEMORY_EXHAUSTION = "memory_exhaustion"
    DISK_FULL = "disk_full"
    NETWORK_DEGRADATION = "network_degradation"
    SERVICE_DOWN = "service_down"
    CONTAINER_CRASH = "container_crash"


class Severity(Enum):
    """Severity levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Prediction:
    """Represents a failure prediction"""
    failure_type: FailureType
    confidence: float
    time_to_failure_minutes: int
    severity: Severity
    affected_service: str
    recommended_action: str
    metrics_snapshot: Dict
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
    
    def to_dict(self) -> Dict:
        return {
            'failure_type': self.failure_type.value,
            'confidence': round(self.confidence * 100, 1),
            'time_to_failure_minutes': self.time_to_failure_minutes,
            'severity': self.severity.value,
            'affected_service': self.affected_service,
            'recommended_action': self.recommended_action,
            'timestamp': self.timestamp.isoformat()
        }
    
    def __str__(self):
        return (f"⚠️  PREDICTION: {self.failure_type.value.upper()}\n"
                f"   Confidence: {self.confidence*100:.1f}%\n"
                f"   Time to failure: {self.time_to_failure_minutes} minutes\n"
                f"   Severity: {self.severity.value.upper()}\n"
                f"   Service: {self.affected_service}\n"
                f"   Action: {self.recommended_action}")


class FailurePredictor:
    """
    AI-powered failure prediction engine
    Uses trained ML models (CNN-LSTM) when available,
    falls back to statistical trend analysis.
    """
    
    # Map ML model failure types to our FailureType enum
    _ML_TO_FAILURE_TYPE = {
        'cpu_spike': FailureType.CPU_OVERLOAD,
        'memory_leak': FailureType.MEMORY_EXHAUSTION,
        'disk_fill': FailureType.DISK_FULL,
        'network_surge': FailureType.NETWORK_DEGRADATION,
    }
    
    _ML_TO_RECOMMENDATION = {
        'cpu_spike': 'Scale up CPU resources or distribute load',
        'memory_leak': 'Clear memory cache and restart service',
        'disk_fill': 'Clear logs and temporary files',
        'network_surge': 'Check network configuration and bandwidth',
    }
    
    def __init__(self):
        self.history = []
        self.learned_thresholds = {
            'cpu_warning': 55.0,
            'cpu_critical': 70.0,
            'memory_warning': 65.0,
            'memory_critical': 80.0,
            'disk_warning': 65.0,
            'disk_critical': 80.0,
            'network_warning': 60.0,
            'network_critical': 75.0
        }
        self.prediction_accuracy = []
        self.healing_history = []
        self.ml_predictor = None
        self._ml_available = False
        
        # Try to load trained ML model
        try:
            import sys
            import os
            sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            from ml_models.trained_predictor import TrainedPredictor
            self.ml_predictor = TrainedPredictor()
            if self.ml_predictor.is_loaded:
                self._ml_available = True
                print("  [ML] Trained CNN-LSTM model loaded successfully!")
            else:
                print("  [ML] No trained model found, using statistical analysis")
        except Exception as e:
            print(f"  [ML] Could not load ML model: {e}")
            print("  [ML] Falling back to statistical analysis")
    
    def analyze_metrics(self, metrics: Dict) -> List[Prediction]:
        """
        Analyze current metrics and predict potential failures.
        
        If trained ML model is available, uses it for predictions.
        Otherwise falls back to statistical threshold analysis.
        
        Args:
            metrics: Dictionary with cpu, memory, disk, network values
            
        Returns:
            List of Prediction objects
        """
        predictions = []
        
        # Store metrics in history
        self.history.append({
            'timestamp': datetime.now(),
            'metrics': metrics.copy()
        })
        
        # Keep only last 100 data points
        if len(self.history) > 100:
            self.history = self.history[-100:]
        
        # Use ML model if available
        if self._ml_available and self.ml_predictor is not None:
            ml_predictions = self._ml_analyze(metrics)
            predictions.extend(ml_predictions)
        
        # Always run statistical analysis as supplement/fallback
        cpu_pred = self._analyze_cpu(metrics)
        memory_pred = self._analyze_memory(metrics)
        disk_pred = self._analyze_disk(metrics)
        network_pred = self._analyze_network(metrics)
        
        for pred in [cpu_pred, memory_pred, disk_pred, network_pred]:
            if pred is not None:
                # Avoid duplicates: only add if ML didn't already predict this type
                ml_types = {p.failure_type for p in predictions}
                if pred.failure_type not in ml_types:
                    predictions.append(pred)
        
        return predictions
    
    def _ml_analyze(self, metrics: Dict) -> List[Prediction]:
        """
        Use the trained ML model to predict failures.
        Builds a sequence from history and feeds it to the CNN-LSTM.
        Only fires when we have enough history for meaningful predictions.
        """
        predictions = []
        
        try:
            import numpy as np
            
            # Need at least 10 data points for a meaningful sequence
            # (a flat padded sequence from 1 data point is meaningless)
            if len(self.history) < 10:
                return predictions
            
            # Build sequence from history
            seq_len = self.ml_predictor.seq_len
            n_feat = self.ml_predictor.n_feat
            
            # We need seq_len data points. Use history + current.
            # Pad with current metrics if we don't have enough history.
            feature_keys = ['cpu', 'memory', 'disk', 'network', 'requests_per_second', 'error_rate']
            
            recent = [h['metrics'] for h in self.history[-(seq_len-1):]]
            recent.append(metrics)
            
            # Pad if needed
            while len(recent) < seq_len:
                recent.insert(0, recent[0])
            
            # Convert to numpy array
            sequence = np.array([[m.get(k, 0) for k in feature_keys] for m in recent[-seq_len:]])
            
            # Get ML prediction
            result = self.ml_predictor.predict(sequence)
            
            failure_type_str = result['failure_type']
            confidence = result['confidence']
            method = result.get('method', 'unknown')
            
            # Convert to our Prediction format
            if failure_type_str != 'normal' and confidence > 0.5:
                failure_type = self._ML_TO_FAILURE_TYPE.get(failure_type_str)
                if failure_type is None:
                    return predictions
                
                # Map severity based on confidence
                if confidence > 0.85:
                    severity = Severity.CRITICAL
                elif confidence > 0.7:
                    severity = Severity.HIGH
                elif confidence > 0.55:
                    severity = Severity.MEDIUM
                else:
                    severity = Severity.LOW
                
                recommended = self._ML_TO_RECOMMENDATION.get(
                    failure_type_str, 'Investigate and remediate'
                )
                
                time_to_fail = result.get('time_to_failure_minutes', 15)
                
                pred = Prediction(
                    failure_type=failure_type,
                    confidence=confidence,
                    time_to_failure_minutes=time_to_fail,
                    severity=severity,
                    affected_service=metrics.get('service', 'web-application'),
                    recommended_action=recommended,
                    metrics_snapshot=metrics
                )
                predictions.append(pred)
                
                print(f"   [ML] CNN-LSTM prediction: {failure_type_str} "
                      f"({confidence*100:.1f}%) via {method}")
                
        except Exception as e:
            print(f"   [ML] Prediction error: {e}")
        
        return predictions
    
    def _analyze_cpu(self, metrics: Dict) -> Optional[Prediction]:
        """Analyze CPU metrics for potential overload"""
        cpu_usage = metrics.get('cpu', 0)
        cpu_trend = self._calculate_trend('cpu')
        
        # Check current level
        if cpu_usage >= self.learned_thresholds['cpu_critical']:
            return Prediction(
                failure_type=FailureType.CPU_OVERLOAD,
                confidence=0.95,
                time_to_failure_minutes=5,
                severity=Severity.CRITICAL,
                affected_service=metrics.get('service', 'unknown'),
                recommended_action="Scale up CPU resources immediately",
                metrics_snapshot=metrics
            )
        
        # Check trend - predicting future failure
        if cpu_trend > 0.5 and cpu_usage >= self.learned_thresholds['cpu_warning']:
            predicted_time = self._estimate_time_to_threshold(
                cpu_usage, 
                self.learned_thresholds['cpu_critical'],
                cpu_trend
            )
            
            if predicted_time <= 30:  # Within 30 minutes
                confidence = min(0.9, 0.6 + (cpu_trend * 0.3))
                return Prediction(
                    failure_type=FailureType.CPU_OVERLOAD,
                    confidence=confidence,
                    time_to_failure_minutes=predicted_time,
                    severity=Severity.HIGH,
                    affected_service=metrics.get('service', 'unknown'),
                    recommended_action=f"Scale up before CPU reaches critical in {predicted_time} min",
                    metrics_snapshot=metrics
                )
        
        return None
    
    def _analyze_memory(self, metrics: Dict) -> Optional[Prediction]:
        """Analyze memory metrics for potential exhaustion"""
        memory_usage = metrics.get('memory', 0)
        memory_trend = self._calculate_trend('memory')
        
        if memory_usage >= self.learned_thresholds['memory_critical']:
            return Prediction(
                failure_type=FailureType.MEMORY_EXHAUSTION,
                confidence=0.95,
                time_to_failure_minutes=5,
                severity=Severity.CRITICAL,
                affected_service=metrics.get('service', 'unknown'),
                recommended_action="Clear memory cache and restart service",
                metrics_snapshot=metrics
            )
        
        if memory_trend > 0.3 and memory_usage >= self.learned_thresholds['memory_warning']:
            predicted_time = self._estimate_time_to_threshold(
                memory_usage,
                self.learned_thresholds['memory_critical'],
                memory_trend
            )
            
            if predicted_time <= 30:
                confidence = min(0.9, 0.6 + (memory_trend * 0.3))
                return Prediction(
                    failure_type=FailureType.MEMORY_EXHAUSTION,
                    confidence=confidence,
                    time_to_failure_minutes=predicted_time,
                    severity=Severity.HIGH if predicted_time > 10 else Severity.CRITICAL,
                    affected_service=metrics.get('service', 'unknown'),
                    recommended_action=f"Clear memory cache - exhaustion in {predicted_time} min",
                    metrics_snapshot=metrics
                )
        
        return None
    
    def _analyze_disk(self, metrics: Dict) -> Optional[Prediction]:
        """Analyze disk metrics for potential full disk"""
        disk_usage = metrics.get('disk', 0)
        disk_trend = self._calculate_trend('disk')
        
        if disk_usage >= self.learned_thresholds['disk_critical']:
            return Prediction(
                failure_type=FailureType.DISK_FULL,
                confidence=0.95,
                time_to_failure_minutes=10,
                severity=Severity.CRITICAL,
                affected_service=metrics.get('service', 'unknown'),
                recommended_action="Clear logs and temporary files immediately",
                metrics_snapshot=metrics
            )
        
        if disk_trend > 0.2 and disk_usage >= self.learned_thresholds['disk_warning']:
            predicted_time = self._estimate_time_to_threshold(
                disk_usage,
                self.learned_thresholds['disk_critical'],
                disk_trend
            )
            
            if predicted_time <= 60:
                confidence = min(0.85, 0.5 + (disk_trend * 0.35))
                return Prediction(
                    failure_type=FailureType.DISK_FULL,
                    confidence=confidence,
                    time_to_failure_minutes=predicted_time,
                    severity=Severity.MEDIUM if predicted_time > 20 else Severity.HIGH,
                    affected_service=metrics.get('service', 'unknown'),
                    recommended_action=f"Schedule disk cleanup - full in {predicted_time} min",
                    metrics_snapshot=metrics
                )
        
        return None
    
    def _analyze_network(self, metrics: Dict) -> Optional[Prediction]:
        """Analyze network metrics for degradation"""
        network_usage = metrics.get('network', 0)
        network_trend = self._calculate_trend('network')
        
        if network_usage >= self.learned_thresholds['network_critical']:
            return Prediction(
                failure_type=FailureType.NETWORK_DEGRADATION,
                confidence=0.90,
                time_to_failure_minutes=10,
                severity=Severity.HIGH,
                affected_service=metrics.get('service', 'unknown'),
                recommended_action="Check network configuration and bandwidth",
                metrics_snapshot=metrics
            )
        
        if network_trend > 0.4 and network_usage >= self.learned_thresholds['network_warning']:
            predicted_time = self._estimate_time_to_threshold(
                network_usage,
                self.learned_thresholds['network_critical'],
                network_trend
            )
            
            if predicted_time <= 30:
                confidence = min(0.85, 0.55 + (network_trend * 0.3))
                return Prediction(
                    failure_type=FailureType.NETWORK_DEGRADATION,
                    confidence=confidence,
                    time_to_failure_minutes=predicted_time,
                    severity=Severity.MEDIUM,
                    affected_service=metrics.get('service', 'unknown'),
                    recommended_action=f"Monitor network - potential issue in {predicted_time} min",
                    metrics_snapshot=metrics
                )
        
        return None
    
    def _calculate_trend(self, metric_name: str) -> float:
        """
        Calculate the trend of a metric over time
        Returns positive value for increasing trend, negative for decreasing
        """
        if len(self.history) < 3:
            return 0.0
        
        recent_values = [
            h['metrics'].get(metric_name, 0) 
            for h in self.history[-10:]
        ]
        
        if len(recent_values) < 2:
            return 0.0
        
        # Calculate simple moving average trend
        first_half = np.mean(recent_values[:len(recent_values)//2])
        second_half = np.mean(recent_values[len(recent_values)//2:])
        
        # Normalize to 0-1 range (per minute)
        trend = (second_half - first_half) / max(first_half, 1)
        
        return trend
    
    def _estimate_time_to_threshold(self, current: float, threshold: float, trend: float) -> int:
        """Estimate minutes until metric reaches threshold"""
        if trend <= 0:
            return 999  # No increase detected
        
        gap = threshold - current
        if gap <= 0:
            return 0
        
        # Estimate based on trend rate
        # trend is percentage change per analysis cycle (15 seconds)
        rate_per_minute = trend * 4  # 4 cycles per minute
        
        if rate_per_minute <= 0:
            return 999
        
        minutes_to_threshold = gap / (current * rate_per_minute / 100)
        
        return max(1, min(999, int(minutes_to_threshold)))
    
    def record_healing_outcome(self, prediction: Prediction, success: bool):
        """Record the outcome of a healing action for learning"""
        self.healing_history.append({
            'prediction': prediction.to_dict(),
            'success': success,
            'timestamp': datetime.now().isoformat()
        })
        
        # Adjust thresholds based on outcomes
        self._learn_from_outcome(prediction, success)
    
    def _learn_from_outcome(self, prediction: Prediction, success: bool):
        """Learn from healing outcomes to improve future predictions"""
        if not success:
            # If healing failed, lower the threshold to trigger earlier
            metric_key = self._get_metric_key(prediction.failure_type)
            if metric_key:
                self.learned_thresholds[metric_key] *= 0.95  # Lower by 5%
    
    def _get_metric_key(self, failure_type: FailureType) -> Optional[str]:
        """Map failure type to metric threshold key"""
        mapping = {
            FailureType.CPU_OVERLOAD: 'cpu_warning',
            FailureType.MEMORY_EXHAUSTION: 'memory_warning',
            FailureType.DISK_FULL: 'disk_warning',
            FailureType.NETWORK_DEGRADATION: 'network_warning'
        }
        return mapping.get(failure_type)
    
    def get_accuracy_stats(self) -> Dict:
        """Get prediction accuracy statistics"""
        if not self.healing_history:
            base = {'total': 0, 'successful': 0, 'accuracy': 0}
        else:
            total = len(self.healing_history)
            successful = sum(1 for h in self.healing_history if h['success'])
            base = {
                'total_predictions': total,
                'successful_healings': successful,
                'accuracy': (successful / total * 100) if total > 0 else 0
            }
        
        base['ml_model_loaded'] = self._ml_available
        if self._ml_available and self.ml_predictor:
            info = self.ml_predictor.get_info()
            base['ml_model_info'] = {
                'best_model': info.get('metadata', {}).get('best_model', 'unknown'),
                'has_cnn_lstm': info.get('has_cnn_lstm', False),
                'has_adaboost': info.get('has_adaboost', False)
            }
        
        return base
