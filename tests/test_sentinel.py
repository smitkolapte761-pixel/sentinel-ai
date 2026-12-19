"""
SentinelAI Test Suite
Tests all components of the self-healing platform
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_engine.predictor import FailurePredictor, Prediction, FailureType, Severity
from ai_engine.anomaly_detector import AnomalyDetector
from healing.remediation import HealingEngine
from monitoring.metrics_collector import MetricsCollector


def test_predictor():
    """Test the AI prediction engine"""
    print("\n[TEST] Testing AI Prediction Engine...")
    
    predictor = FailurePredictor()
    
    # Test with normal metrics
    normal_metrics = {'cpu': 45, 'memory': 60, 'disk': 55, 'network': 30}
    predictions = predictor.analyze_metrics(normal_metrics)
    assert len(predictions) == 0, "Should not predict failure for normal metrics"
    print("   [PASS] Normal metrics: No false predictions")
    
    # Test with high CPU
    high_cpu = {'cpu': 92, 'memory': 60, 'disk': 55, 'network': 30}
    predictions = predictor.analyze_metrics(high_cpu)
    assert len(predictions) > 0, "Should predict CPU overload"
    print("   [PASS] High CPU: Prediction triggered")
    
    # Test with high memory
    high_memory = {'cpu': 45, 'memory': 96, 'disk': 55, 'network': 30}
    predictions = predictor.analyze_metrics(high_memory)
    assert any(p.failure_type == FailureType.MEMORY_EXHAUSTION for p in predictions)
    print("   [PASS] High Memory: Memory exhaustion predicted")
    
    print("   [PASS] AI Prediction Engine: All tests passed!")
    return True


def test_anomaly_detector():
    """Test the anomaly detection module"""
    print("\n[TEST] Testing Anomaly Detector...")
    
    detector = AnomalyDetector()
    
    # Build baseline with normal values
    for _ in range(20):
        detector.update_metrics({'cpu': 50, 'memory': 60, 'disk': 55, 'network': 30})
    
    # Test with normal value
    anomalies = detector.detect_anomalies({'cpu': 52, 'memory': 62, 'disk': 56, 'network': 31})
    assert len(anomalies) == 0, "Should not detect anomaly for normal variation"
    print("   [PASS] Normal variation: No anomaly detected")
    
    # Test with extreme value
    anomalies = detector.detect_anomalies({'cpu': 95, 'memory': 98, 'disk': 90, 'network': 85})
    assert len(anomalies) > 0, "Should detect anomaly for extreme values"
    print("   [PASS] Extreme values: Anomaly detected")
    
    print("   [PASS] Anomaly Detector: All tests passed!")
    return True


def test_healing_engine():
    """Test the self-healing engine"""
    print("\n[TEST] Testing Healing Engine...")
    
    engine = HealingEngine()
    
    # Create a test prediction
    prediction = Prediction(
        failure_type=FailureType.MEMORY_EXHAUSTION,
        confidence=0.92,
        time_to_failure_minutes=15,
        severity=Severity.HIGH,
        affected_service='web-app',
        recommended_action='Clear memory cache',
        metrics_snapshot={'memory': 96}
    )
    
    # Execute healing
    results = engine.execute_healing(prediction)
    
    assert len(results) > 0, "Should execute at least one healing action"
    assert all(r.success for r in results), "All healing actions should succeed"
    print("   [PASS] Healing executed: {} actions".format(len(results)))
    
    # Check stats
    stats = engine.get_healing_stats()
    assert stats['total_healings'] == 1
    print("   [PASS] Healing stats recorded correctly")
    
    print("   [PASS] Healing Engine: All tests passed!")
    return True


def test_metrics_collector():
    """Test the metrics collector"""
    print("\n[TEST] Testing Metrics Collector...")
    
    collector = MetricsCollector()
    
    # Collect metrics
    metrics = collector.collect_metrics()
    assert 'cpu' in metrics
    assert 'memory' in metrics
    assert 'disk' in metrics
    assert 'network' in metrics
    print("   [PASS] Metrics collected successfully")
    
    # Test failure simulation
    collector.simulate_failure_scenario('memory_leak')
    metrics = collector.collect_metrics()
    assert metrics['memory'] > 90, "Memory should be high after leak simulation"
    print("   [PASS] Failure simulation works")
    
    # Test reset
    collector.reset_metrics()
    metrics = collector.collect_metrics()
    assert metrics['memory'] < 70, "Memory should be normal after reset"
    print("   [PASS] Metrics reset works")
    
    print("   [PASS] Metrics Collector: All tests passed!")
    return True


def test_integration():
    """Test full integration"""
    print("\n[TEST] Testing Full Integration...")
    
    # Initialize all components
    predictor = FailurePredictor()
    anomaly_detector = AnomalyDetector()
    healing_engine = HealingEngine()
    metrics_collector = MetricsCollector()
    
    # Simulate failure scenario
    metrics_collector.simulate_failure_scenario('memory_leak')
    
    # Collect metrics
    metrics = metrics_collector.collect_metrics()
    
    # Detect anomalies
    anomalies = anomaly_detector.detect_anomalies(metrics)
    
    # Predict failures
    predictions = predictor.analyze_metrics(metrics)
    
    # Execute healing if predictions exist
    if predictions:
        for pred in predictions:
            if pred.confidence > 0.7:
                results = healing_engine.execute_healing(pred)
                assert all(r.success for r in results)
                predictor.record_healing_outcome(pred, True)
    
    print("   [PASS] Full integration test passed!")
    return True


def run_all_tests():
    """Run all tests"""
    print("=" * 70)
    print("  SENTINEL AI TEST SUITE")
    print("=" * 70)
    
    tests = [
        test_predictor,
        test_anomaly_detector,
        test_healing_engine,
        test_metrics_collector,
        test_integration
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print("   [FAIL] Test failed: {}".format(e))
            failed += 1
    
    print("\n" + "=" * 70)
    print("  TEST RESULTS: {} passed, {} failed".format(passed, failed))
    print("=" * 70)
    
    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
