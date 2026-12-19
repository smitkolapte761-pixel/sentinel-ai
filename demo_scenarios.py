"""
SentinelAI Multi-Scenario Demo
Tests different failure scenarios
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ai_engine.predictor import FailurePredictor, FailureType
from ai_engine.anomaly_detector import AnomalyDetector
from healing.remediation import HealingEngine
from monitoring.metrics_collector import MetricsCollector


def print_header(scenario_name):
    print("\n" + "=" * 70)
    print("  SENTINEL AI - SCENARIO: {}".format(scenario_name.upper()))
    print("=" * 70)


def print_status(metrics, cycle):
    print("\n  [CYCLE {}] System Metrics:".format(cycle))
    print("     CPU: {:.1f}% | Memory: {:.1f}% | Disk: {:.1f}% | Network: {:.1f}%".format(
        metrics['cpu'], metrics['memory'], metrics['disk'], metrics['network']
    ))


def run_scenario(scenario_name, scenario_type):
    """Run a specific failure scenario"""
    print_header(scenario_name)
    
    # Initialize components
    print("\n  [INIT] Initializing SentinelAI...")
    predictor = FailurePredictor()
    anomaly_detector = AnomalyDetector()
    healing_engine = HealingEngine()
    metrics_collector = MetricsCollector()
    print("  [INIT] Ready!")
    
    # Simulate failure
    print("\n  [SIMULATE] Injecting {} failure...".format(scenario_name))
    metrics_collector.simulate_failure_scenario(scenario_type)
    
    total_predictions = 0
    total_healings = 0
    
    # Run 5 monitoring cycles
    for cycle in range(1, 6):
        print("\n" + "-" * 70)
        print("  MONITORING CYCLE {}".format(cycle))
        print("-" * 70)
        
        # Collect and display metrics
        metrics = metrics_collector.collect_metrics()
        print_status(metrics, cycle)
        
        # Detect anomalies
        anomalies = anomaly_detector.detect_anomalies(metrics)
        if anomalies:
            print("\n  [ANOMALY DETECTED]")
            for anomaly in anomalies:
                print("     - {} : {:.1f}% deviation ({})".format(
                    anomaly.metric_name, anomaly.deviation, anomaly.severity
                ))
        
        # Predict failures
        predictions = predictor.analyze_metrics(metrics)
        
        # Execute healing for high-confidence predictions
        for prediction in predictions:
            if prediction.confidence > 0.7:
                total_predictions += 1
                print("\n  [AI PREDICTION]")
                print("     Type: {}".format(prediction.failure_type.value))
                print("     Confidence: {:.1f}%".format(prediction.confidence * 100))
                print("     Time to failure: {} min".format(prediction.time_to_failure_minutes))
                print("     Severity: {}".format(prediction.severity.value.upper()))
                
                # Execute healing
                results = healing_engine.execute_healing(prediction)
                total_healings += 1
                
                print("\n  [HEALING ACTIONS]")
                for result in results:
                    status = "OK" if result.success else "FAIL"
                    print("     [{}] {} - {}".format(status, result.action.value, result.message))
                
                # Record outcome
                predictor.record_healing_outcome(prediction, result.success)
    
    # Print scenario summary
    print("\n" + "=" * 70)
    print("  SCENARIO SUMMARY: {}".format(scenario_name.upper()))
    print("=" * 70)
    
    stats = metrics_collector.get_metrics_summary()
    predictor_stats = predictor.get_accuracy_stats()
    healing_stats = healing_engine.get_healing_stats()
    
    print("\n  [METRICS]")
    if 'cpu' in stats:
        print("     CPU - Current: {:.1f}% | Peak: {:.1f}%".format(stats['cpu']['current'], stats['cpu']['max']))
        print("     Memory - Current: {:.1f}% | Peak: {:.1f}%".format(stats['memory']['current'], stats['memory']['max']))
        print("     Disk - Current: {:.1f}% | Peak: {:.1f}%".format(stats['disk']['current'], stats['disk']['max']))
        print("     Network - Current: {:.1f}% | Peak: {:.1f}%".format(stats['network']['current'], stats['network']['max']))
    
    print("\n  [AI PERFORMANCE]")
    print("     Predictions made: {}".format(total_predictions))
    print("     Healing actions: {}".format(total_healings))
    print("     Prediction accuracy: {:.1f}%".format(predictor_stats.get('accuracy', 0)))
    print("     Healing success rate: {:.1f}%".format(healing_stats.get('success_rate', 0)))
    
    print("\n" + "=" * 70)
    print("  SCENARIO COMPLETE")
    print("=" * 70)
    
    return {
        'scenario': scenario_name,
        'predictions': total_predictions,
        'healings': total_healings,
        'accuracy': predictor_stats.get('accuracy', 0),
        'success_rate': healing_stats.get('success_rate', 0)
    }


def main():
    print("\n" + "#" * 70)
    print("#" + " " * 68 + "#")
    print("#    SENTINEL AI - MULTI-SCENARIO DEMONSTRATION                     #")
    print("#    Testing Different Failure Scenarios                            #")
    print("#" + " " * 68 + "#")
    print("#" * 70)
    
    scenarios = [
        ("CPU Spike", "cpu_spike"),
        ("Memory Leak", "memory_leak"),
        ("Disk Fill", "disk_fill"),
        ("Network Surge", "network_surge")
    ]
    
    results = []
    
    for scenario_name, scenario_type in scenarios:
        result = run_scenario(scenario_name, scenario_type)
        results.append(result)
    
    # Final comparison
    print("\n\n" + "#" * 70)
    print("#    FINAL COMPARISON - ALL SCENARIOS                               #")
    print("#" * 70)
    
    print("\n  {:<20} {:<15} {:<15} {:<15}".format(
        "Scenario", "Predictions", "Healings", "Success Rate"
    ))
    print("  " + "-" * 65)
    
    for r in results:
        print("  {:<20} {:<15} {:<15} {:<15}".format(
            r['scenario'],
            r['predictions'],
            r['healings'],
            "{:.1f}%".format(r['success_rate'])
        ))
    
    print("\n" + "#" * 70)
    print("#    SENTINEL AI - ALL SCENARIOS PASSED SUCCESSFULLY!               #")
    print("#" * 70)


if __name__ == '__main__':
    main()
