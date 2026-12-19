"""
SentinelAI: Metrics Collector
Simulates and collects infrastructure metrics for monitoring
"""

import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional
from datetime import datetime


@dataclass
class MetricPoint:
    """Single metric data point"""
    name: str
    value: float
    unit: str
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()


class MetricsCollector:
    """
    Collects and manages infrastructure metrics
    In production, this would connect to Prometheus/Node Exporter
    """
    
    def __init__(self):
        self.metrics_history = []
        self.simulated_state = {
            'cpu': 45.0,
            'memory': 62.0,
            'disk': 58.0,
            'network': 35.0,
            'containers_healthy': 5,
            'containers_total': 5,
            'requests_per_second': 150
        }
    
    def collect_metrics(self) -> Dict:
        """
        Collect current metrics
        Simulates realistic metric fluctuations
        """
        # Simulate metric changes
        self._simulate_metric_changes()
        
        metrics = {
            'cpu': self.simulated_state['cpu'],
            'memory': self.simulated_state['memory'],
            'disk': self.simulated_state['disk'],
            'network': self.simulated_state['network'],
            'containers_healthy': self.simulated_state['containers_healthy'],
            'containers_total': self.simulated_state['containers_total'],
            'requests_per_second': self.simulated_state['requests_per_second'],
            'timestamp': datetime.now().isoformat(),
            'service': 'web-application'
        }
        
        # Store in history
        self.metrics_history.append(metrics)
        if len(self.metrics_history) > 1000:
            self.metrics_history = self.metrics_history[-1000:]
        
        return metrics
    
    def _simulate_metric_changes(self):
        """Simulate realistic metric fluctuations"""
        # CPU: fluctuates around 45%, can spike
        cpu_change = random.gauss(0, 3)
        self.simulated_state['cpu'] = max(5, min(99, 
            self.simulated_state['cpu'] + cpu_change
        ))
        
        # Memory: gradual increase (simulating memory leak)
        memory_change = random.gauss(0.1, 2)  # Slight upward trend
        self.simulated_state['memory'] = max(20, min(99,
            self.simulated_state['memory'] + memory_change
        ))
        
        # Disk: slow increase
        disk_change = random.gauss(0.05, 0.5)
        self.simulated_state['disk'] = max(30, min(99,
            self.simulated_state['disk'] + disk_change
        ))
        
        # Network: fluctuates based on traffic
        network_change = random.gauss(0, 5)
        self.simulated_state['network'] = max(5, min(95,
            self.simulated_state['network'] + network_change
        ))
    
    def simulate_failure_scenario(self, failure_type: str):
        """
        Simulate a failure scenario for testing
        """
        if failure_type == 'memory_leak':
            # Rapidly increase memory
            for _ in range(20):
                self.simulated_state['memory'] += random.uniform(1, 3)
                self.simulated_state['memory'] = min(99, self.simulated_state['memory'])
        
        elif failure_type == 'cpu_spike':
            # Spike CPU aggressively
            for _ in range(15):
                self.simulated_state['cpu'] += random.uniform(3, 6)
                self.simulated_state['cpu'] = min(99, self.simulated_state['cpu'])
        
        elif failure_type == 'disk_fill':
            # Fill disk aggressively
            for _ in range(20):
                self.simulated_state['disk'] += random.uniform(2, 3)
                self.simulated_state['disk'] = min(99, self.simulated_state['disk'])
        
        elif failure_type == 'network_surge':
            # Network spike aggressively
            for _ in range(15):
                self.simulated_state['network'] += random.uniform(4, 7)
                self.simulated_state['network'] = min(95, self.simulated_state['network'])
    
    def reset_metrics(self):
        """Reset metrics to normal levels"""
        self.simulated_state = {
            'cpu': 45.0,
            'memory': 62.0,
            'disk': 55.0,
            'network': 35.0,
            'containers_healthy': 5,
            'containers_total': 5,
            'requests_per_second': 150
        }
    
    def get_current_status(self) -> Dict:
        """Get current system status"""
        metrics = self.simulated_state
        
        # Determine overall health
        if metrics['cpu'] > 90 or metrics['memory'] > 90:
            status = 'CRITICAL'
        elif metrics['cpu'] > 75 or metrics['memory'] > 80:
            status = 'WARNING'
        else:
            status = 'HEALTHY'
        
        return {
            'status': status,
            'cpu': metrics['cpu'],
            'memory': metrics['memory'],
            'disk': metrics['disk'],
            'network': metrics['network'],
            'containers': f"{metrics['containers_healthy']}/{metrics['containers_total']}"
        }
    
    def get_metrics_summary(self) -> Dict:
        """Get summary of collected metrics"""
        if not self.metrics_history:
            return {}
        
        recent = self.metrics_history[-100:]
        
        return {
            'cpu': {
                'current': recent[-1]['cpu'],
                'avg': sum(m['cpu'] for m in recent) / len(recent),
                'max': max(m['cpu'] for m in recent),
                'min': min(m['cpu'] for m in recent)
            },
            'memory': {
                'current': recent[-1]['memory'],
                'avg': sum(m['memory'] for m in recent) / len(recent),
                'max': max(m['memory'] for m in recent),
                'min': min(m['memory'] for m in recent)
            },
            'disk': {
                'current': recent[-1]['disk'],
                'avg': sum(m['disk'] for m in recent) / len(recent),
                'max': max(m['disk'] for m in recent),
                'min': min(m['disk'] for m in recent)
            },
            'network': {
                'current': recent[-1]['network'],
                'avg': sum(m['network'] for m in recent) / len(recent),
                'max': max(m['network'] for m in recent),
                'min': min(m['network'] for m in recent)
            },
            'data_points': len(self.metrics_history)
        }
