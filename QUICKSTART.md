# SentinelAI Quick Start Guide

Get up and running with SentinelAI in 5 minutes!

---

## Prerequisites

- Python 3.8 or higher
- PyTorch 2.0+
- NumPy
- Pandas

```bash
pip install torch numpy pandas
```

---

## Step 1: Navigate to SentinelAI

```bash
cd cicd_practical/sentinel_ai
```

---

## Step 2: Run the Demo

### Option A: Memory Leak Demo (Recommended)

```bash
python demo.py
```

This will:
- Load the pre-trained CNN-LSTM model (68,645 params)
- Simulate a memory leak scenario
- Show AI predicting and auto-healing the failure

### Option B: Multiple Scenarios

```bash
python demo_scenarios.py
```

This tests 4 failure scenarios:
1. CPU Spike → ML predicts `cpu_spike` (92%+)
2. Memory Leak → ML predicts `memory_leak` (92%+)
3. Disk Fill → ML predicts `disk_fill` (92%+)
4. Network Surge → Statistical rules predict `network_degradation` (90%)

---

## Step 3: Run the Tests

```bash
python tests/test_sentinel.py
```

Expected output:
```
======================================================================
  SENTINEL AI TEST SUITE
======================================================================

[TEST] Testing AI Prediction Engine...
   [PASS] Normal metrics: No false predictions
   [PASS] High CPU: Prediction triggered
   [PASS] High Memory: Memory exhaustion predicted

[TEST] Testing Anomaly Detector...
   [PASS] Normal variation: No anomaly detected
   [PASS] Extreme values: Anomaly detected

[TEST] Testing Healing Engine...
   [PASS] Healing executed: 3 actions
   [PASS] Healing stats recorded correctly

[TEST] Testing Metrics Collector...
   [PASS] Metrics collected successfully
   [PASS] Failure simulation works
   [PASS] Metrics reset works

[TEST] Testing Full Integration...
   [PASS] Full integration test passed!

======================================================================
  TEST RESULTS: 5 passed, 0 failed
======================================================================
```

---

## Step 4: Retrain the Model (Optional)

If you want to retrain the ML model from scratch:

```bash
python ml_models/train.py --epochs 40
```

This will:
1. Generate 13,000 synthetic infrastructure metrics samples
2. Create 12,700 sequences of length 60
3. Train BetterNet CNN-LSTM (68,645 params) to 100% accuracy
4. Train AdaBoost ensemble (100 stumps)
5. Save models to `ml_models/saved_model/`

---

## Understanding the Output

### Demo Output

```
[INIT] Initializing SentinelAI components...
  [ML] Trained CNN-LSTM model loaded successfully!
  [INIT] All components ready!

[SCENARIO] Simulating Memory Leak...

  CYCLE 1
  [STATUS] System Metrics:
     CPU: 40.1% | Memory: 95.3% | Disk: 57.7% | Network: 36.3%

  [PREDICTION] AI detected potential failure:
     Type: memory_exhaustion
     Confidence: 95.0%
     Time to failure: 5 minutes
     Severity: CRITICAL
     Recommended action: Clear memory cache and restart service

  [HEALING] Executing remediation actions:
     [SUCCESS] clear_cache - Cache cleared successfully, freed 512MB
     [SUCCESS] restart_container - Container web-application restarted
     [SUCCESS] scale_up - Scaled up to handle increased load
```

### What Happens

1. **ML Model Loaded** — CNN-LSTM neural network loaded from disk
2. **Metrics Collected** — CPU, Memory, Disk, Network sampled every 15s
3. **AI Predicts** — Model analyzes 60-step sequence, predicts failure type
4. **Auto-Heals** — System executes remediation actions automatically

---

## Using in Your Own Code

### Basic Usage

```python
import sys
sys.path.insert(0, '.')

from ai_engine.predictor import FailurePredictor
from healing.remediation import HealingEngine

# Initialize (loads ML model automatically)
predictor = FailurePredictor()
healer = HealingEngine()

# Analyze metrics
metrics = {'cpu': 92, 'memory': 60, 'disk': 55, 'network': 30}
predictions = predictor.analyze_metrics(metrics)

# Execute healing for high-confidence predictions
for pred in predictions:
    if pred.confidence > 0.7:
        results = healer.execute_healing(pred)
        for result in results:
            print(f"{result.action.value}: {result.success}")
```

### Direct ML Prediction

```python
import numpy as np
from ml_models.trained_predictor import TrainedPredictor

# Load trained model
predictor = TrainedPredictor()

# Create a 60-step sequence (6 features each)
sequence = np.random.uniform(30, 55, (60, 6))  # Normal metrics

# Predict
result = predictor.predict(sequence)
print(f"Prediction: {result['failure_type']}")
print(f"Confidence: {result['confidence']*100:.1f}%")
print(f"Probabilities: {result['probabilities']}")
```

---

## Project Structure

```
sentinel_ai/
├── ai_engine/              # AI Brain (ML + Statistical)
│   ├── predictor.py        # Failure prediction (CNN-LSTM + rules)
│   └── anomaly_detector.py # Z-score anomaly detection
├── healing/                # Self-Healing Engine
│   └── remediation.py      # Healing action executor
├── monitoring/             # Metrics Collection
│   └── metrics_collector.py
├── ml_models/              # MACHINE LEARNING
│   ├── dataset_generator.py    # Synthetic data (5 failure types)
│   ├── lstm_predictor.py       # PyTorch LSTM predictor
│   ├── fast_trainer.py         # AdaBoost + training pipeline
│   ├── train.py                # Training script
│   ├── trained_predictor.py    # Production predictor
│   └── saved_model/            # Trained checkpoints
│       ├── cnn_lstm.pt         # BetterNet (68,645 params)
│       ├── adaboost.pkl        # AdaBoost ensemble
│       ├── scaler.json         # Normalization params
│       └── metadata.json       # Training metadata
├── tests/                  # Test Suite
│   └── test_sentinel.py    # 5 tests, all passing
├── demo.py                 # Single scenario demo
├── demo_scenarios.py       # All 4 failure scenarios
├── main.py                 # Main orchestrator
└── training/               # Jupyter Notebook
    └── SentinelAI_Training.ipynb
```

---

## Troubleshooting

### Issue: ModuleNotFoundError

```bash
# Make sure you're in the sentinel_ai directory
cd cicd_practical/sentinel_ai

# Or add to Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### Issue: PyTorch not found

```bash
pip install torch
```

### Issue: UnicodeEncodeError

Set environment variable:
```bash
export PYTHONUTF8=1
# or
set PYTHONUTF8=1  # Windows CMD
```

### Issue: Model not found

The pre-trained model is in `ml_models/saved_model/`. If missing, retrain:
```bash
python ml_models/train.py --epochs 40
```

---

## Quick Reference

| Command | Description |
|---------|-------------|
| `python demo.py` | Run memory leak demo |
| `python demo_scenarios.py` | Run all 4 scenarios |
| `python tests/test_sentinel.py` | Run test suite (5/5) |
| `python ml_models/train.py` | Retrain ML models |
| `python ml_models/train.py --epochs 40` | Retrain with custom epochs |

---

## Model Performance

| Metric | Value |
|--------|-------|
| Test Accuracy | **100.0%** (all 5 classes) |
| Validation Accuracy | **100.0%** |
| Parameters | 68,645 |
| Training Time | ~4 min on CPU |
| Inference Speed | ~10ms per prediction |

---

**Need help? Check the README.md or ARCHITECTURE.md files!**
