"""
SentinelAI: Main Orchestrator
The World's First AI-Powered Self-Healing DevOps Platform
Combines all 9 experiments into one intelligent system
"""

import time
import sys
import os
from datetime import datetime
from typing import Dict, List

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentinel_ai.ai_engine.predictor import FailurePredictor, Prediction, FailureType
from sentinel_ai.ai_engine.anomaly_detector import AnomalyDetector
from sentinel_ai.healing.remediation import HealingEngine, HealingResult
from sentinel_ai.monitoring.metrics_collector import MetricsCollector


class SentinelAI:
    """
    The World's First AI-Powered Self-Healing DevOps Platform
    
    Combines:
    1. Jira - Incident Management
    2. Git - Version Control
    3. GitHub Actions - CI/CD
    4. Docker - Containerization
    5. Kubernetes - Orchestration
    6. Terraform - Infrastructure as Code
    7. AWS Lambda - Serverless Functions
    8. Prometheus/Grafana - Monitoring
    9. Cloud9 - Collaborative Development
    """
    
    def __init__(self):
        print("=" * 70)
        print("  SENTINEL AI - Autonomous Self-Healing DevOps Platform")
        print("  The World's First AI-Powered Predictive Infrastructure System")
        print("=" * 70)
        print()
        
        # Initialize all components
        print("🔧 Initializing SentinelAI components...")
        
        self.predictor = FailurePredictor()
        self.anomaly_detector = AnomalyDetector()
        self.healing_engine = HealingEngine()
        self.metrics_collector = MetricsCollector()
        
        # Statistics
        self.cycle_count = 0
        self.predictions_made = 0
        self.healings_executed = 0
        self.failures_prevented = 0
        
        print("✅ All components initialized successfully!")
        print()
    
    def run_monitoring_cycle(self) -> Dict:
        """
        Run one monitoring cycle
        Collect metrics -> Analyze -> Predict -> Heal if needed
        """
        self.cycle_count += 1
        
        # Step 1: Collect metrics (Layer 8 - Prometheus)
        metrics = self.metrics_collector.collect_metrics()
        
        # Step 2: Detect anomalies (AI Engine)
        anomalies = self.anomaly_detector.detect_anomalies(metrics)
        
        # Step 3: Predict failures (AI Engine - The Brain)
        predictions = self.predictor.analyze_metrics(metrics)
        
        # Step 4: Execute healing if needed
        healing_results = []
        for prediction in predictions:
            if prediction.confidence > 0.7:  # 70% confidence threshold
                self.predictions_made += 1
                
                # Layer 1: Create Jira ticket (simulated)
                self._create_incident_ticket(prediction)
                
                # Layer 2: Git audit trail (simulated)
                self._git_audit(prediction)
                
                # Layer 3: Trigger GitHub Actions (simulated)
                self._trigger_pipeline(prediction)
                
                # Execute healing (Layers 4-7)
                results = self.healing_engine.execute_healing(prediction)
                healing_results.extend(results)
                
                self.healings_executed += 1
                
                # Check if healing was successful
                if all(r.success for r in results):
                    self.failures_prevented += 1
                    self.predictor.record_healing_outcome(prediction, True)
                else:
                    self.predictor.record_healing_outcome(prediction, False)
                    
                    # Layer 9: Open Cloud9 for collaborative debugging (simulated)
                    self._open_debug_session(prediction)
        
        # Return cycle results
        return {
            'cycle': self.cycle_count,
            'metrics': metrics,
            'anomalies': anomalies,
            'predictions': predictions,
            'healing_results': healing_results,
            'status': self.metrics_collector.get_current_status()
        }
    
    def _create_incident_ticket(self, prediction: Prediction):
        """Layer 1: Simulate Jira ticket creation"""
        ticket_id = f"SENT-{self.cycle_count:04d}"
        print(f"   📋 Jira Ticket Created: {ticket_id}")
        print(f"      Type: {prediction.failure_type.value}")
        print(f"      Severity: {prediction.severity.value}")
    
    def _git_audit(self, prediction: Prediction):
        """Layer 2: Simulate Git audit trail"""
        commit_hash = f"a{self.cycle_count:03d}b{hash(prediction.failure_type.value) % 100:02d}"
        print(f"   🔀 Git Commit: {commit_hash[:7]}")
        print(f"      Message: AI-initiated healing for {prediction.failure_type.value}")
    
    def _trigger_pipeline(self, prediction: Prediction):
        """Layer 3: Simulate GitHub Actions trigger"""
        print(f"   🚀 GitHub Actions Pipeline Triggered")
        print(f"      Workflow: self-healing-{prediction.failure_type.value}.yml")
    
    def _open_debug_session(self, prediction: Prediction):
        """Layer 9: Simulate Cloud9 debug session"""
        print(f"   ☁️  Cloud9 Debug Session Opened")
        print(f"      Environment: sentinel-debug-{self.cycle_count}")
        print(f"      Collaborators: on-call-team@example.com")
    
    def run_demo(self, scenario: str = None):
        """
        Run a demonstration of SentinelAI
        """
        print("\n" + "=" * 70)
        print("  SENTINEL AI DEMONSTRATION")
        print("=" * 70)
        
        if scenario:
            print(f"\n📊 Running scenario: {scenario}")
            self.metrics_collector.simulate_failure_scenario(scenario)
        
        print("\n🔄 Starting monitoring cycle...\n")
        
        # Run several cycles to show the system working
        for i in range(5):
            print(f"\n--- Cycle {i+1} ---")
            result = self.run_monitoring_cycle()
            
            # Print status
            status = result['status']
            print(f"\n   📈 System Status: {status['status']}")
            print(f"      CPU: {status['cpu']:.1f}% | Memory: {status['memory']:.1f}%")
            print(f"      Disk: {status['disk']:.1f}% | Network: {status['network']:.1f}%")
            print(f"      Containers: {status['containers']}")
            
            # Print predictions
            if result['predictions']:
                print(f"\n   ⚠️  Predictions: {len(result['predictions'])}")
                for pred in result['predictions']:
                    print(f"      - {pred.failure_type.value}: {pred.confidence*100:.1f}% confidence")
            
            # Print healing results
            if result['healing_results']:
                print(f"\n   🩹 Healing Actions: {len(result['healing_results'])}")
                for healing in result['healing_results']:
                    status_icon = "✅" if healing.success else "❌"
                    print(f"      {status_icon} {healing.action.value}: {healing.message}")
            
            time.sleep(0.5)  # Small delay between cycles
        
        # Print final statistics
        self._print_statistics()
    
    def _print_statistics(self):
        """Print final statistics"""
        print("\n" + "=" * 70)
        print("  SENTINEL AI STATISTICS")
        print("=" * 70)
        
        predictor_stats = self.predictor.get_accuracy_stats()
        healing_stats = self.healing_engine.get_healing_stats()
        
        print(f"\n  📊 Monitoring Cycles: {self.cycle_count}")
        print(f"  ⚠️  Predictions Made: {self.predictions_made}")
        print(f"  🩹 Healings Executed: {self.healings_executed}")
        print(f"  ✅ Failures Prevented: {self.failures_prevented}")
        
        if self.healings_executed > 0:
            success_rate = (self.failures_prevented / self.healings_executed) * 100
            print(f"  🎯 Success Rate: {success_rate:.1f}%")
        
        print(f"\n  📈 Prediction Accuracy: {predictor_stats.get('accuracy', 0):.1f}%")
        print(f"  🔄 Healing Success Rate: {healing_stats.get('success_rate', 0):.1f}%")
        
        print("\n" + "=" * 70)
        print("  SENTINEL AI - Protecting Your Infrastructure 24/7")
        print("=" * 70)


def main():
    """Main entry point"""
    sentinel = SentinelAI()
    
    # Run different demo scenarios
    print("\n" + "=" * 70)
    print("  AVAILABLE DEMO SCENARIOS")
    print("=" * 70)
    print("1. Normal Operation (no failures)")
    print("2. Memory Leak Detection")
    print("3. CPU Spike Detection")
    print("4. Disk Fill Detection")
    print("5. Network Surge Detection")
    print("=" * 70)
    
    # Run memory leak scenario (most impressive demo)
    print("\n🚀 Running Memory Leak Detection Demo...")
    sentinel.run_demo('memory_leak')


if __name__ == '__main__':
    main()
