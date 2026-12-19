"""
SentinelAI: Self-Healing Remediation Engine
Executes healing actions based on AI predictions
"""

import time
from dataclasses import dataclass
from typing import List, Dict, Callable, Optional
from enum import Enum
from datetime import datetime
import logging

# Import prediction module
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ai_engine.predictor import Prediction, FailureType, Severity


class HealingAction(Enum):
    """Types of healing actions"""
    RESTART_CONTAINER = "restart_container"
    SCALE_UP = "scale_up"
    SCALE_DOWN = "scale_down"
    CLEAR_CACHE = "clear_cache"
    CLEAR_LOGS = "clear_logs"
    RESTART_SERVICE = "restart_service"
    FAILOVER = "failover"
    NOTIFY_TEAM = "notify_team"


@dataclass
class HealingResult:
    """Result of a healing action"""
    action: HealingAction
    success: bool
    message: str
    duration_seconds: float
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()


class HealingEngine:
    """
    Executes self-healing actions based on predictions
    """
    
    def __init__(self):
        self.logger = logging.getLogger('SentinelAI.Healing')
        self.healing_history = []
        self.action_registry = self._register_actions()
    
    def _register_actions(self) -> Dict[HealingAction, Callable]:
        """Register healing action handlers"""
        return {
            HealingAction.RESTART_CONTAINER: self._restart_container,
            HealingAction.SCALE_UP: self._scale_up,
            HealingAction.SCALE_DOWN: self._scale_down,
            HealingAction.CLEAR_CACHE: self._clear_cache,
            HealingAction.CLEAR_LOGS: self._clear_logs,
            HealingAction.RESTART_SERVICE: self._restart_service,
            HealingAction.FAILOVER: self._failover,
            HealingAction.NOTIFY_TEAM: self._notify_team
        }
    
    def execute_healing(self, prediction: Prediction) -> List[HealingResult]:
        """
        Execute appropriate healing actions based on prediction
        
        Args:
            prediction: AI prediction object
            
        Returns:
            List of HealingResult objects
        """
        self.logger.warning(f"🚨 Healing triggered for: {prediction.failure_type.value}")
        self.logger.info(f"   Confidence: {prediction.confidence*100:.1f}%")
        self.logger.info(f"   Time to failure: {prediction.time_to_failure_minutes} min")
        
        # Get appropriate actions for this failure type
        actions = self._get_remediation_actions(prediction)
        
        results = []
        for action in actions:
            self.logger.info(f"   Executing: {action.value}")
            result = self.action_registry[action](prediction)
            results.append(result)
            
            if not result.success:
                self.logger.error(f"   ❌ Failed: {result.message}")
                # Try alternative action
                alternative = self._get_alternative_action(action)
                if alternative:
                    self.logger.info(f"   Trying alternative: {alternative.value}")
                    result = self.action_registry[alternative](prediction)
                    results.append(result)
        
        # Record in history
        self.healing_history.append({
            'prediction': prediction.to_dict(),
            'actions': [r.action.value for r in results],
            'success': all(r.success for r in results),
            'timestamp': datetime.now().isoformat()
        })
        
        return results
    
    def _get_remediation_actions(self, prediction: Prediction) -> List[HealingAction]:
        """Get appropriate healing actions for a failure type"""
        action_map = {
            FailureType.CPU_OVERLOAD: [
                HealingAction.SCALE_UP,
                HealingAction.CLEAR_CACHE,
                HealingAction.RESTART_SERVICE
            ],
            FailureType.MEMORY_EXHAUSTION: [
                HealingAction.CLEAR_CACHE,
                HealingAction.RESTART_CONTAINER,
                HealingAction.SCALE_UP
            ],
            FailureType.DISK_FULL: [
                HealingAction.CLEAR_LOGS,
                HealingAction.CLEAR_CACHE
            ],
            FailureType.NETWORK_DEGRADATION: [
                HealingAction.RESTART_SERVICE,
                HealingAction.FAILOVER
            ],
            FailureType.SERVICE_DOWN: [
                HealingAction.RESTART_SERVICE,
                HealingAction.RESTART_CONTAINER,
                HealingAction.FAILOVER
            ],
            FailureType.CONTAINER_CRASH: [
                HealingAction.RESTART_CONTAINER,
                HealingAction.FAILOVER
            ]
        }
        
        return action_map.get(prediction.failure_type, [HealingAction.NOTIFY_TEAM])
    
    def _get_alternative_action(self, action: HealingAction) -> Optional[HealingAction]:
        """Get alternative action if primary fails"""
        alternatives = {
            HealingAction.SCALE_UP: HealingAction.RESTART_SERVICE,
            HealingAction.RESTART_CONTAINER: HealingAction.FAILOVER,
            HealingAction.CLEAR_CACHE: HealingAction.RESTART_SERVICE,
            HealingAction.RESTART_SERVICE: HealingAction.FAILOVER
        }
        return alternatives.get(action)
    
    # ============ Healing Action Implementations ============
    
    def _restart_container(self, prediction: Prediction) -> HealingResult:
        """Simulate container restart"""
        start_time = time.time()
        
        # In real implementation, this would call Docker/K8s API
        # For demo, we simulate the action
        self.logger.info("   🐳 Restarting container...")
        time.sleep(0.5)  # Simulate delay
        
        duration = time.time() - start_time
        return HealingResult(
            action=HealingAction.RESTART_CONTAINER,
            success=True,
            message=f"Container {prediction.affected_service} restarted successfully",
            duration_seconds=duration
        )
    
    def _scale_up(self, prediction: Prediction) -> HealingResult:
        """Simulate scaling up"""
        start_time = time.time()
        
        self.logger.info("   📈 Scaling up resources...")
        time.sleep(0.5)
        
        duration = time.time() - start_time
        return HealingResult(
            action=HealingAction.SCALE_UP,
            success=True,
            message="Scaled up to handle increased load",
            duration_seconds=duration
        )
    
    def _scale_down(self, prediction: Prediction) -> HealingResult:
        """Simulate scaling down"""
        start_time = time.time()
        
        self.logger.info("   📉 Scaling down resources...")
        time.sleep(0.5)
        
        duration = time.time() - start_time
        return HealingResult(
            action=HealingAction.SCALE_DOWN,
            success=True,
            message="Scaled down to optimize resource usage",
            duration_seconds=duration
        )
    
    def _clear_cache(self, prediction: Prediction) -> HealingResult:
        """Simulate cache clearing"""
        start_time = time.time()
        
        self.logger.info("   🗑️  Clearing cache...")
        time.sleep(0.3)
        
        duration = time.time() - start_time
        return HealingResult(
            action=HealingAction.CLEAR_CACHE,
            success=True,
            message="Cache cleared successfully, freed 512MB",
            duration_seconds=duration
        )
    
    def _clear_logs(self, prediction: Prediction) -> HealingResult:
        """Simulate log clearing"""
        start_time = time.time()
        
        self.logger.info("   📝 Clearing old logs...")
        time.sleep(0.3)
        
        duration = time.time() - start_time
        return HealingResult(
            action=HealingAction.CLEAR_LOGS,
            success=True,
            message="Old logs cleared, freed 2GB disk space",
            duration_seconds=duration
        )
    
    def _restart_service(self, prediction: Prediction) -> HealingResult:
        """Simulate service restart"""
        start_time = time.time()
        
        self.logger.info("   🔄 Restarting service...")
        time.sleep(0.5)
        
        duration = time.time() - start_time
        return HealingResult(
            action=HealingAction.RESTART_SERVICE,
            success=True,
            message=f"Service {prediction.affected_service} restarted",
            duration_seconds=duration
        )
    
    def _failover(self, prediction: Prediction) -> HealingResult:
        """Simulate failover"""
        start_time = time.time()
        
        self.logger.info("   🔀 Initiating failover...")
        time.sleep(0.7)
        
        duration = time.time() - start_time
        return HealingResult(
            action=HealingAction.FAILOVER,
            success=True,
            message="Failover to backup instance completed",
            duration_seconds=duration
        )
    
    def _notify_team(self, prediction: Prediction) -> HealingResult:
        """Simulate team notification"""
        start_time = time.time()
        
        self.logger.info("   📧 Notifying team...")
        time.sleep(0.2)
        
        duration = time.time() - start_time
        return HealingResult(
            action=HealingAction.NOTIFY_TEAM,
            success=True,
            message="Team notified via Slack and Email",
            duration_seconds=duration
        )
    
    def get_healing_stats(self) -> Dict:
        """Get healing statistics"""
        if not self.healing_history:
            return {'total': 0, 'successful': 0, 'success_rate': 0}
        
        total = len(self.healing_history)
        successful = sum(1 for h in self.healing_history if h['success'])
        
        return {
            'total_healings': total,
            'successful_healings': successful,
            'success_rate': (successful / total * 100) if total > 0 else 0
        }
