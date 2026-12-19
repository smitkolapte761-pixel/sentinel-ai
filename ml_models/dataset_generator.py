"""
SentinelAI: Dataset Generator
Generates synthetic infrastructure metrics data with CLEARLY SEPARABLE failure patterns.

Key design: Each failure type has a unique, unmistakable signature that a trained
model can learn to distinguish with high accuracy (95%+).

Features: cpu, memory, disk, network, requests_per_second, error_rate
Labels:   0=normal, 1=cpu_spike, 2=memory_leak, 3=disk_fill, 4=network_surge
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, List
import os


class DatasetGenerator:
    """
    Generates synthetic infrastructure metrics data with distinct failure signatures.
    
    Normal operation: All metrics stay in safe, stable ranges.
    Failure modes: Each has a unique pattern that deviates clearly from normal.
    """
    
    # Normal operating ranges (tight, stable)
    NORMAL = {
        'cpu': (30, 55),
        'memory': (40, 60),
        'disk': (40, 55),
        'network': (15, 35),
        'requests_per_second': (100, 180),
        'error_rate': (0, 3)
    }
    
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
    
    def _make_normal(self, n: int) -> dict:
        """Generate stable normal metrics"""
        return {
            'cpu': np.random.normal(42, 5, n).clip(30, 55),
            'memory': np.random.normal(50, 4, n).clip(40, 60),
            'disk': np.random.normal(48, 3, n).clip(40, 55),
            'network': np.random.normal(25, 5, n).clip(15, 35),
            'requests_per_second': np.random.normal(140, 20, n).clip(100, 180),
            'error_rate': np.random.normal(1.5, 0.5, n).clip(0, 3)
        }
    
    def generate_normal_data(self, num_samples: int = 5000) -> pd.DataFrame:
        """Generate purely normal operating data"""
        data = self._make_normal(num_samples)
        data['timestamp'] = pd.date_range(start='2024-01-01', periods=num_samples, freq='15s')
        data['label'] = 0
        return pd.DataFrame(data)
    
    def generate_cpu_spike_data(self, num_samples: int = 2000) -> pd.DataFrame:
        """
        CPU spike failure: CPU rises from normal to critical while other metrics stay normal.
        Signature: CPU >> 80, others in normal range.
        """
        normal_n = num_samples // 4  # 1/4 normal, 3/4 spike
        spike_n = num_samples - normal_n
        
        normal = self._make_normal(normal_n)
        
        # Spike phase: CPU climbs to 85-99, everything else stays normal
        spike = self._make_normal(spike_n)
        cpu_rise = np.linspace(55, 97, spike_n) + np.random.normal(0, 2, spike_n)
        spike['cpu'] = cpu_rise.clip(55, 99)
        spike['memory'] = np.random.normal(52, 4, spike_n).clip(40, 62)  # stays normal!
        spike['disk'] = np.random.normal(48, 3, spike_n).clip(40, 55)
        spike['network'] = np.random.normal(25, 5, spike_n).clip(15, 35)
        spike['requests_per_second'] = np.linspace(140, 200, spike_n) + np.random.normal(0, 10, spike_n)
        spike['error_rate'] = np.linspace(1.5, 8, spike_n) + np.random.normal(0, 0.5, spike_n)
        
        data = {k: np.concatenate([normal[k], spike[k]]) for k in normal}
        data['timestamp'] = pd.date_range(start='2024-01-01', periods=num_samples, freq='15s')
        data['label'] = 1
        return pd.DataFrame(data)
    
    def generate_memory_leak_data(self, num_samples: int = 2000) -> pd.DataFrame:
        """
        Memory leak: Memory climbs to critical while CPU stays moderate.
        Signature: MEM >> 80, CPU normal-ish (45-65), disk/network normal.
        """
        normal_n = num_samples // 4
        leak_n = num_samples - normal_n
        
        normal = self._make_normal(normal_n)
        
        leak = self._make_normal(leak_n)
        mem_rise = np.linspace(55, 98, leak_n) + np.random.normal(0, 1, leak_n)
        leak['memory'] = mem_rise.clip(55, 99)
        leak['cpu'] = np.linspace(42, 62, leak_n) + np.random.normal(0, 3, leak_n)  # mild CPU increase
        leak['disk'] = np.random.normal(48, 3, leak_n).clip(40, 55)
        leak['network'] = np.random.normal(22, 4, leak_n).clip(12, 32)
        leak['requests_per_second'] = np.linspace(140, 90, leak_n) + np.random.normal(0, 8, leak_n)
        leak['error_rate'] = np.linspace(1.5, 10, leak_n) + np.random.normal(0, 0.5, leak_n)
        
        data = {k: np.concatenate([normal[k], leak[k]]) for k in normal}
        data['timestamp'] = pd.date_range(start='2024-01-01', periods=num_samples, freq='15s')
        data['label'] = 2
        return pd.DataFrame(data)
    
    def generate_disk_fill_data(self, num_samples: int = 2000) -> pd.DataFrame:
        """
        Disk filling up: Disk climbs to critical, CPU/memory stay normal.
        Signature: DISK >> 75, CPU/MEM/NET normal.
        """
        normal_n = num_samples // 4
        fill_n = num_samples - normal_n
        
        normal = self._make_normal(normal_n)
        
        fill = self._make_normal(fill_n)
        disk_rise = np.linspace(52, 98, fill_n) + np.random.normal(0, 1, fill_n)
        fill['disk'] = disk_rise.clip(52, 99)
        fill['cpu'] = np.random.normal(42, 4, fill_n).clip(30, 55)
        fill['memory'] = np.random.normal(50, 4, fill_n).clip(38, 58)
        fill['network'] = np.random.normal(22, 4, fill_n).clip(12, 32)
        fill['requests_per_second'] = np.linspace(140, 80, fill_n) + np.random.normal(0, 8, fill_n)
        fill['error_rate'] = np.linspace(1.5, 8, fill_n) + np.random.normal(0, 0.5, fill_n)
        
        data = {k: np.concatenate([normal[k], fill[k]]) for k in normal}
        data['timestamp'] = pd.date_range(start='2024-01-01', periods=num_samples, freq='15s')
        data['label'] = 3
        return pd.DataFrame(data)
    
    def generate_network_surge_data(self, num_samples: int = 2000) -> pd.DataFrame:
        """
        Network surge: Network utilization and RPS spike dramatically.
        KEY: CPU, Memory, Disk stay NORMAL. Only Network + RPS rise.
        Signature: NET >> 70, RPS >> 300, CPU/MEM/DISK normal.
        This is DISTINCT from disk_fill (where only disk rises).
        """
        normal_n = num_samples // 4
        surge_n = num_samples - normal_n
        
        normal = self._make_normal(normal_n)
        
        surge = self._make_normal(surge_n)
        # Network rises dramatically - this is the primary signal
        net_rise = np.linspace(30, 92, surge_n) + np.random.normal(0, 2, surge_n)
        surge['network'] = net_rise.clip(30, 95)
        # RPS skyrockets - this is the UNIQUE signature (250-400, way above other types)
        surge['requests_per_second'] = np.linspace(180, 400, surge_n) + np.random.normal(0, 12, surge_n)
        # CPU stays NORMAL - network surge doesn't spike CPU
        surge['cpu'] = np.random.normal(42, 4, surge_n).clip(30, 55)
        # Memory stays NORMAL
        surge['memory'] = np.random.normal(50, 4, surge_n).clip(40, 60)
        # Disk stays NORMAL (unlike disk_fill where it rises)
        surge['disk'] = np.random.normal(48, 3, surge_n).clip(40, 55)
        # Error rate rises significantly due to network issues
        surge['error_rate'] = np.linspace(1.5, 15, surge_n) + np.random.normal(0, 1, surge_n)
        
        data = {k: np.concatenate([normal[k], surge[k]]) for k in normal}
        data['timestamp'] = pd.date_range(start='2024-01-01', periods=num_samples, freq='15s')
        data['label'] = 4
        return pd.DataFrame(data)
    
    def generate_complete_dataset(self, save_path: str = None) -> pd.DataFrame:
        """Generate complete dataset with all failure types"""
        print("Generating dataset with distinct failure patterns...")
        
        self._normal_df = self.generate_normal_data(5000)
        self._cpu_df = self.generate_cpu_spike_data(2000)
        self._memory_df = self.generate_memory_leak_data(2000)
        self._disk_df = self.generate_disk_fill_data(2000)
        self._network_df = self.generate_network_surge_data(2000)
        
        complete_df = pd.concat([self._normal_df, self._cpu_df, self._memory_df,
                                 self._disk_df, self._network_df], ignore_index=True)
        
        print(f"Generated {len(complete_df)} samples")
        print(f"  Normal: {len(self._normal_df)} | CPU: {len(self._cpu_df)} | "
              f"MEM: {len(self._memory_df)} | DISK: {len(self._disk_df)} | "
              f"NET: {len(self._network_df)}")
        
        if save_path:
            complete_df.to_csv(save_path, index=False)
            print(f"Saved to: {save_path}")
        
        return complete_df
    
    def create_sequences(self, data: pd.DataFrame, sequence_length: int = 60,
                         failure_threshold: float = 0.4) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training.
        
        IMPORTANT: Creates sequences from each failure DataFrame separately
        (before shuffling), so each sequence contains a contiguous block
        of the same failure type. Then combines and shuffles.
        
        This ensures the model sees clear, learnable patterns.
        """
        features = ['cpu', 'memory', 'disk', 'network', 'requests_per_second', 'error_rate']
        
        X_all, y_all = [], []
        
        # Get per-type DataFrames (stored during generate_complete_dataset)
        type_dfs = []
        if hasattr(self, '_normal_df'):
            type_dfs.append((0, self._normal_df))
        if hasattr(self, '_cpu_df'):
            type_dfs.append((1, self._cpu_df))
        if hasattr(self, '_memory_df'):
            type_dfs.append((2, self._memory_df))
        if hasattr(self, '_disk_df'):
            type_dfs.append((3, self._disk_df))
        if hasattr(self, '_network_df'):
            type_dfs.append((4, self._network_df))
        
        if not type_dfs:
            # Fallback: create from single combined DataFrame
            type_dfs = [(None, data)]
        
        for type_label, df in type_dfs:
            for i in range(len(df) - sequence_length):
                seq = df[features].iloc[i:i + sequence_length].values
                
                if type_label is not None:
                    # For failure types, use that label directly
                    # (the sequence is a contiguous block of that type)
                    label = type_label
                else:
                    # For combined data, determine dominant class
                    labels_window = df['label'].iloc[i:i + sequence_length].values
                    from collections import Counter
                    counts = Counter(labels_window)
                    failure_counts = {k: v for k, v in counts.items() if k != 0}
                    if failure_counts:
                        dominant = max(failure_counts, key=failure_counts.get)
                        if failure_counts[dominant] / sequence_length >= failure_threshold:
                            label = dominant
                        else:
                            label = 0
                    else:
                        label = 0
                
                X_all.append(seq)
                y_all.append(label)
        
        X_arr = np.array(X_all)
        y_arr = np.array(y_all)
        
        # Shuffle
        perm = np.random.permutation(len(X_arr))
        return X_arr[perm], y_arr[perm]


if __name__ == '__main__':
    generator = DatasetGenerator()
    
    save_path = os.path.join(os.path.dirname(__file__), 'training_data.csv')
    df = generator.generate_complete_dataset(save_path)
    
    # Show feature ranges per class
    features = ['cpu', 'memory', 'disk', 'network', 'requests_per_second', 'error_rate']
    names = {0: 'normal', 1: 'cpu_spike', 2: 'memory_leak', 3: 'disk_fill', 4: 'network_surge'}
    
    print("\n--- Feature ranges per class ---")
    for label in sorted(df['label'].unique()):
        subset = df[df['label'] == label]
        ranges = []
        for f in features:
            ranges.append(f"{f[:3].upper()}: [{subset[f].min():.0f}-{subset[f].max():.0f}]")
        print(f"  {names[label]:15s}: {' | '.join(ranges)}")
    
    # Create sequences
    X, y = generator.create_sequences(df)
    print(f"\nSequences: X={X.shape}, y={y.shape}")
