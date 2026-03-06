"""Reachability-Constrained Reinforcement Learning (RCRL) Algorithm.

This module implements a safety-aware RL baseline that integrates
geometric reachability analysis with deep Q-learning for autonomous driving.

Key Features:
- Geometric reachable set computation (OBB for vehicles, Circle for pedestrians)
- OBB-OBB, Circle-Circle, and Circle-OBB collision detection
- Configurable hard/soft safety constraints
- Online learning with DQN
- Strict adherence to C2OSR architectural patterns
"""

from c2o_drive.algorithms.rcrl.config import (
    RCRLPlannerConfig,
    ReachabilityConfig,
    ConstraintConfig,
    NetworkConfig,
    TrainingConfig,
)
from c2o_drive.algorithms.rcrl.planner import RCRLPlanner
from c2o_drive.algorithms.rcrl.factory import (
    create_rcrl_planner,
    create_hard_constraint_planner,
    create_soft_constraint_planner,
)
from c2o_drive.algorithms.rcrl.reachability_geometric import (
    GeometricReachableSet,
    GeometricReachabilityModule,
)
from c2o_drive.algorithms.rcrl.constraints import (
    GeometricConstraintEnforcer,
)
from c2o_drive.algorithms.rcrl.trajectory_visualizer import (
    RCRLTrajectoryVisualizer,
    plot_reachability_and_trajectories,
)

__all__ = [
    # Planner
    "RCRLPlanner",
    # Configuration
    "RCRLPlannerConfig",
    "ReachabilityConfig",
    "ConstraintConfig",
    "NetworkConfig",
    "TrainingConfig",
    # Factory functions
    "create_rcrl_planner",
    "create_hard_constraint_planner",
    "create_soft_constraint_planner",
    # Geometric reachability
    "GeometricReachableSet",
    "GeometricReachabilityModule",
    "GeometricConstraintEnforcer",
    # Visualization
    "RCRLTrajectoryVisualizer",
    "plot_reachability_and_trajectories",
]

__version__ = "0.2.0"  # Updated for geometric reachability
