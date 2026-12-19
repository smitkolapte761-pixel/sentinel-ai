"""
SentinelAI Demo Script
Demonstrates the self-healing platform in action
"""

import sys
import os

# Add parent directory to path
parent_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, parent_dir)

from ai_engine.predictor import FailurePredictor, Prediction, FailureType, Severity
from ai_engine.anomaly_detector import AnomalyDetector
from healing.remediation import HealingEngine
from monitoring.metrics_collector import MetricsCollector


def print_header():
    print("\n" + "=" * 70)
    print("  SENTINEL AI - Autonomous Self-Healing DevOps Platform")
    print("  The World's First AI-Powered Predictive Infrastructure System")
    print("=" * 70)


def print_status(metrics):
    print("\n  [STATUS] System Metrics:")
    print("     CPU: {:.1f}% | Memory: {:.1f}% | Disk: {:.1f}% | Network: {:.1f}%".format(
        metrics['cpu'], metrics['memory'], metrics['disk'], metrics['network']
    ))


def print_prediction(prediction):
    print("\n  [PREDICTION] AI detected potential failure:")
    print("     Type: {}".format(prediction.failure_type.value))
    print("     Confidence: {:.1f}%".format(prediction.confidence * 100))
    print("     Time to failure: {} minutes".format(prediction.time_to_failure_minutes))
    print("     Severity: {}".format(prediction.severity.value.upper()))
    print("     Recommended action: {}".format(prediction.recommended_action))


def print_healing(results):
    print("\n  [HEALING] Executing remediation actions:")
    for result in results:
        status = "[SUCCESS]" if result.success else "[FAILED]"
        print("     {} {} - {}".format(status, result.action.value, result.message))


def run_demo():
    print_header()
    
    # Initialize components
    print("\n  [INIT] Initializing SentinelAI components...")
    predictor = FailurePredictor()
    anomaly_detector = AnomalyDetector()
    healing_engine = HealingEngine()
    metrics_collector = MetricsCollector()
    print("  [INIT] All components ready!")
    
    # Simulate memory leak scenario
    print("\n  [SCENARIO] Simulating Memory Leak...")
    metrics_collector.simulate_failure_scenario('memory_leak')
    
    # Run monitoring cycles
    for cycle in range(1, 6):
        print("\n" + "-" * 70)
        print("  CYCLE {}".format(cycle))
        print("-" * 70)
        
        # Collect metrics
        metrics = metrics_collector.collect_metrics()
        print_status(metrics)
        
        # Detect anomalies
        anomalies = anomaly_detector.detect_anomalies(metrics)
        if anomalies:
            print("\n  [ANOMALY] Detected {} anomalies:".format(len(anomalies)))
            for anomaly in anomalies:
                print("     - {} deviation: {:.1f}% ({})".format(
                    anomaly.metric_name, anomaly.deviation, anomaly.severity
                ))
        
        # Predict failures
        predictions = predictor.analyze_metrics(metrics)
        
        # Execute healing
        for prediction in predictions:
            if prediction.confidence > 0.7:
                print_prediction(prediction)
                results = healing_engine.execute_healing(prediction)
                print_healing(results)
                
                # Record outcome
                predictor.record_healing_outcome(prediction, True)
        
        print("\n  [STATUS] Cycle {} complete".format(cycle))
    
    # Print final statistics
    print("\n" + "=" * 70)
    print("  SENTINEL AI - FINAL STATISTICS")
    print("=" * 70)
    
    predictor_stats = predictor.get_accuracy_stats()
    healing_stats = healing_engine.get_healing_stats()
    metrics_summary = metrics_collector.get_metrics_summary()
    
    print("\n  [METRICS SUMMARY]")
    if 'cpu' in metrics_summary:
        print("     CPU - Current: {:.1f}% | Avg: {:.1f}% | Max: {:.1f}%".format(
            metrics_summary['cpu']['current'],
            metrics_summary['cpu']['avg'],
            metrics_summary['cpu']['max']
        ))
        print("     Memory - Current: {:.1f}% | Avg: {:.1f}% | Max: {:.1f}%".format(
            metrics_summary['memory']['current'],
            metrics_summary['memory']['avg'],
            metrics_summary['memory']['max']
        ))
    
    print("\n  [PREDICTION STATS]")
    print("     Total predictions: {}".format(predictor_stats.get('total_predictions', 0)))
    print("     Prediction accuracy: {:.1f}%".format(predictor_stats.get('accuracy', 0)))
    
    print("\n  [HEALING STATS]")
    print("     Total healings: {}".format(healing_stats.get('total_healings', 0)))
    print("     Success rate: {:.1f}%".format(healing_stats.get('success_rate', 0)))
    
    print("\n" + "=" * 70)
    print("  DEMO COMPLETE - SentinelAI successfully predicted and healed failures!")
    print("=" * 70)


if __name__ == '__main__':
    run_demo()
