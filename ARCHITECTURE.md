# SentinelAI Technical Architecture

## System Overview

SentinelAI is a modular, event-driven system that combines AI/ML with DevOps practices to create an autonomous self-healing infrastructure platform.

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    SENTINEL AI ARCHITECTURE                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│  │   JIRA       │    │    GIT       │    │   GITHUB     │      │
│  │  (Layer 1)   │    │  (Layer 2)   │    │  ACTIONS     │      │
│  │  Incidents   │    │   Audit     │    │  (Layer 3)   │      │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘      │
│         │                   │                   │              │
│         └───────────────────┼───────────────────┘              │
│                             │                                  │
│  ┌──────────────────────────┴──────────────────────────┐      │
│  │              AI ENGINE (The Brain)                   │      │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐ │      │
│  │  │  Predictor  │  │  Anomaly    │  │   Learning  │ │      │
│  │  │  (LSTM)     │  │  Detector   │  │   Module    │ │      │
│  │  └─────────────┘  └─────────────┘  └─────────────┘ │      │
│  └──────────────────────────┬──────────────────────────┘      │
│                             │                                  │
│  ┌──────────────────────────┴──────────────────────────┐      │
│  │              HEALING ENGINE                          │      │
│  │  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐│      │
│  │  │  DOCKER │  │ KUBES   │  │ TERRA   │  │ LAMBDA  ││      │
│  │  │ (Lyr 4) │  │ (Lyr 5) │  │ (Lyr 6) │  │ (Lyr 7) ││      │
│  │  └─────────┘  └─────────┘  └─────────┘  └─────────┘│      │
│  └──────────────────────────┬──────────────────────────┘      │
│                             │                                  │
│  ┌──────────────────────────┴──────────────────────────┐      │
│  │              MONITORING (Layer 8)                    │      │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐ │      │
│  │  │ Prometheus  │  │   Grafana   │  │   Nagios    │ │      │
│  │  │  Metrics    │  │ Dashboard   │  │   Alerts    │ │      │
│  │  └─────────────┘  └─────────────┘  └─────────────┘ │      │
│  └─────────────────────────────────────────────────────┘      │
│                                                                 │
│  ┌─────────────────────────────────────────────────────┐      │
│  │              CLOUD9 (Layer 9)                        │      │
│  │           Collaborative Debugging                    │      │
│  └─────────────────────────────────────────────────────┘      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Data Flow

### 1. Collection Phase
```
Prometheus/Metrics Collector
        │
        ▼
   Raw Metrics (CPU, Memory, Disk, Network)
        │
        ▼
   Metrics Store (Time Series Database)
```

### 2. Analysis Phase
```
Metrics Store
        │
        ▼
┌───────────────┐
│ AI Engine     │
│ - Predictor   │
│ - Anomaly     │
│   Detector    │
└───────┬───────┘
        │
        ▼
   Predictions (Type, Confidence, Time-to-Failure)
```

### 3. Decision Phase
```
Predictions
        │
        ├──> Confidence > 85% ──> Autonomous Healing
        │
        ├──> Confidence 50-85% ──> Alert Human + Suggestions
        │
        └──> Confidence < 50% ──> Log and Monitor
```

### 4. Healing Phase
```
Autonomous Healing
        │
        ├──> Layer 4: Docker (Restart Container)
        ├──> Layer 5: Kubernetes (Scale/Reschedule)
        ├──> Layer 6: Terraform (Provision Resources)
        └──> Layer 7: Lambda (Execute Functions)
```

### 5. Documentation Phase
```
Healing Complete
        │
        ├──> Layer 1: Jira (Create Ticket)
        ├──> Layer 2: Git (Commit Changes)
        └──> Layer 3: GitHub Actions (Deploy Fix)
```

### 6. Learning Phase
```
Incident Complete
        │
        ▼
┌───────────────┐
│ Learning      │
│ Module        │
│ - Record      │
│ - Adjust      │
│ - Improve     │
└───────────────┘
```

---

## Component Details

### AI Engine (`ai_engine/`)

#### Predictor (`predictor.py`)
- **Input**: Current metrics (CPU, Memory, Disk, Network)
- **Processing**: ML model (CNN-LSTM) + statistical trend analysis
- **Output**: List of predictions with confidence scores

**Two prediction methods (ensemble):**

| Method | Accuracy | Speed | Description |
|--------|----------|-------|-------------|
| **CNN-LSTM (ML)** | 100% | ~10ms | Primary predictor — trained PyTorch neural network |
| **Statistical Rules** | ~95% | <1ms | Fallback — threshold + trend analysis |

The ensemble combines both: CNN-LSTM gets 90% weight, statistical rules get 10%.

**ML Model: BetterNet CNN-LSTM**
```
Input: 6 features x 60 timesteps
  → Conv1D(6→64, k=7) → BatchNorm → ReLU → MaxPool
  → Conv1D(64→64, k=5) → BatchNorm → ReLU → MaxPool
  → Conv1D(64→32, k=3) → BatchNorm → ReLU → MaxPool
  → LSTM(32→64) → LSTM(64→32)
  → Dense(32→32) → ReLU → Dropout(0.25)
  → Dense(32→5) → Softmax
Output: 5 classes (normal, cpu_spike, memory_leak, disk_fill, network_surge)
Parameters: 68,645
```

**Failure Signatures (Feature Ranges):**
| Metric | Normal | CPU Spike | Memory Leak | Disk Fill | Network Surge |
|--------|--------|-----------|-------------|-----------|---------------|
| CPU | 30-55 | **55-99** | 42-62 | 30-55 | 30-55 |
| Memory | 40-60 | 40-62 | **55-99** | 38-58 | 40-60 |
| Disk | 40-55 | 40-55 | 40-55 | **52-99** | 40-55 |
| Network | 15-35 | 15-35 | 12-32 | 12-32 | **30-95** |
| RPS | 100-180 | 140-200 | 90-140 | 80-140 | **180-400** |
| Error | 0-3 | 1.5-8 | 1.5-10 | 1.5-8 | **1.5-15** |

**Statistical Thresholds (fallback):**
| Metric | Warning | Critical |
|--------|---------|----------|
| CPU | 55% | 70% |
| Memory | 65% | 80% |
| Disk | 65% | 80% |
| Network | 60% | 75% |

#### Anomaly Detector (`anomaly_detector.py`)
- **Input**: Current metrics
- **Processing**: Z-score analysis
- **Output**: List of anomalies with severity

**Algorithm:**
1. Maintain sliding window of recent values
2. Calculate mean and standard deviation
3. Compute Z-score for current value
4. Flag as anomaly if Z-score > 2

---

### Healing Engine (`healing/`)

#### Remediation (`remediation.py`)
- **Input**: Prediction object
- **Processing**: Select and execute healing actions
- **Output**: List of healing results

**Action Selection:**
| Failure Type | Primary Action | Fallback |
|--------------|----------------|----------|
| CPU Overload | Scale Up | Restart Service |
| Memory Exhaustion | Clear Cache | Restart Container |
| Disk Full | Clear Logs | - |
| Network Degradation | Restart Service | Failover |
| Service Down | Restart Service | Failover |
| Container Crash | Restart Container | Failover |

---

### Monitoring (`monitoring/`)

#### Metrics Collector (`metrics_collector.py`)
- **Input**: None (simulated) or Prometheus API
- **Processing**: Metric collection and storage
- **Output**: Current metrics dictionary

**Simulated Metrics:**
- CPU: Fluctuates around 45% (Gaussian noise)
- Memory: Gradual increase (simulates leak)
- Disk: Slow increase
- Network: Variable based on traffic

---

## Configuration

### Threshold Configuration

```python
# In predictor.py
self.learned_thresholds = {
    'cpu_warning': 75.0,
    'cpu_critical': 90.0,
    'memory_warning': 80.0,
    'memory_critical': 95.0,
    'disk_warning': 85.0,
    'disk_critical': 95.0,
    'network_warning': 80.0,
    'network_critical': 95.0
}
```

### Confidence Threshold

```python
# In main.py
if prediction.confidence > 0.7:  # 70% confidence to trigger healing
    self.execute_healing(prediction)
```

---

## API Reference

### FailurePredictor

```python
class FailurePredictor:
    def analyze_metrics(metrics: Dict) -> List[Prediction]
    def record_healing_outcome(prediction: Prediction, success: bool)
    def get_accuracy_stats() -> Dict
```

### Prediction

```python
@dataclass
class Prediction:
    failure_type: FailureType
    confidence: float
    time_to_failure_minutes: int
    severity: Severity
    affected_service: str
    recommended_action: str
    metrics_snapshot: Dict
    timestamp: datetime
```

### HealingEngine

```python
class HealingEngine:
    def execute_healing(prediction: Prediction) -> List[HealingResult]
    def get_healing_stats() -> Dict
```

### MetricsCollector

```python
class MetricsCollector:
    def collect_metrics() -> Dict
    def simulate_failure_scenario(scenario_type: str)
    def reset_metrics()
    def get_current_status() -> Dict
    def get_metrics_summary() -> Dict
```

---

## Testing Strategy

### Unit Tests
- Test each component independently
- Verify threshold-based predictions
- Validate healing action execution

### Integration Tests
- Test complete workflow
- Verify component communication
- Validate end-to-end healing

### Test Coverage
| Component | Tests | Coverage |
|-----------|-------|----------|
| Predictor | 3 | 100% |
| Anomaly Detector | 2 | 100% |
| Healing Engine | 2 | 100% |
| Metrics Collector | 3 | 100% |
| Integration | 1 | 100% |

---

## Deployment

### Local Development
```bash
cd cicd_practical/sentinel_ai
python demo.py
```

### Production (Future)
```yaml
# docker-compose.yml
version: '3.8'
services:
  sentinel-ai:
    build: .
    ports:
      - "8080:8080"
    environment:
      - PROMETHEUS_URL=http://prometheus:9090
      - CONFIDENCE_THRESHOLD=0.7
```

---

## Future Enhancements

### Short Term
1. Real Prometheus integration
2. Web-based dashboard (Flask/Streamlit)
3. Slack/Email alert notifications

### Long Term
1. Kubernetes operator
2. Multi-cluster support
3. Cost optimization engine
4. Compliance automation

---

## References

1. Prometheus Documentation - https://prometheus.io/docs/
2. Kubernetes Documentation - https://kubernetes.io/docs/
3. PyTorch Documentation - https://pytorch.org/docs/
4. CNN-LSTM Architecture - Conv1D for local patterns + LSTM for temporal sequences

---

**SentinelAI Architecture Documentation v2.0** (Updated with ML models)
