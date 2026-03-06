"""Configuration dataclasses for RCRL algorithm.

This module defines the hierarchical configuration structure following
the C2OSR pattern with single source of truth for shared parameters.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Literal

from c2o_drive.algorithms.base import PlannerConfig


@dataclass
class ReachabilityConfig:
    """Configuration for geometric reachability set computation.

    Attributes:
        horizon: Planning horizon in timesteps (synced from parent)
        dt: Time step duration in seconds (synced from parent)
        use_ego_reachability: Whether to compute ego reachable sets
        use_agent_reachability: Whether to compute agent reachable sets
        ego_expansion_margin: Safety margin (m) to expand ego OBB
        vehicle_lateral_expansion: Lateral expansion (m) for vehicle reachable sets
        pedestrian_radius_expansion: Radius expansion (m) for pedestrian circles
    """

    horizon: int = 10
    dt: float = 0.1
    use_ego_reachability: bool = True
    use_agent_reachability: bool = True
    # Geometric parameters (conservative defaults for safety)
    ego_expansion_margin: float = 1.0  # meters - accounts for control error
    vehicle_lateral_expansion: float = 2.0  # meters - accounts for lane changes
    pedestrian_radius_expansion: float = 1.0  # meters - accounts for unpredictability


@dataclass
class ConstraintConfig:
    """Configuration for safety constraint enforcement.

    Attributes:
        mode: Constraint mode - "hard" (filter unsafe) or "soft" (penalty)
        soft_penalty_weight: Weight for safety penalty in soft mode
        collision_threshold: Distance threshold for collision detection (meters)
        use_probabilistic: Whether to use probabilistic collision checking
        use_virtual_negatives: Whether to use virtual negative samples for hard constraint mode
        virtual_negative_reward: Reward value for virtual negative samples (should be negative)
        max_virtual_negatives: Maximum number of virtual negative samples per timestep
    """

    mode: Literal["hard", "soft"] = "hard"  # Default to hard for safety
    soft_penalty_weight: float = 1e5
    collision_threshold: float = 2.0  # Increased from 0.1m for better safety margin
    use_probabilistic: bool = False
    # Virtual negative sample configuration (for hard constraint mode convergence)
    use_virtual_negatives: bool = True
    virtual_negative_reward: float = -100.0
    max_virtual_negatives: int = 3


@dataclass
class NetworkConfig:
    """Configuration for DQN neural network architecture.

    Attributes:
        state_dim: Dimension of state feature vector
        hidden_dims: List of hidden layer dimensions
        use_dueling: Whether to use Dueling DQN architecture
        use_noisy: Whether to use Noisy Networks for exploration
        activation: Activation function name ("relu", "tanh", "elu")
        dropout_rate: Dropout rate (0 means no dropout)
    """

    state_dim: int = 128
    hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    use_dueling: bool = True
    use_noisy: bool = False
    activation: str = "relu"
    dropout_rate: float = 0.0


@dataclass
class TrainingConfig:
    """Configuration for DQN training process.

    Attributes:
        gamma: Discount factor for future rewards (synced from parent)
        learning_rate: Learning rate for optimizer
        batch_size: Batch size for training
        buffer_capacity: Maximum capacity of replay buffer
        min_buffer_size: Minimum buffer size before training starts
        target_update_freq: Frequency (in steps) to update target network
        train_freq: Frequency (in steps) to perform training update
        epsilon_start: Initial epsilon for epsilon-greedy exploration
        epsilon_end: Final epsilon after decay
        epsilon_decay_steps: Number of steps for epsilon decay
        double_dqn: Whether to use Double DQN algorithm
        grad_clip_norm: Maximum gradient norm for clipping (0 means no clipping)
    """

    gamma: float = 0.99
    learning_rate: float = 1e-4  # 降低学习率，防止在少量数据上震荡
    batch_size: int = 64
    buffer_capacity: int = 50000
    min_buffer_size: int = 100
    target_update_freq: int = 50  # 每50个episode更新target网络
    train_freq: int = 10  # 每10个episode训练一次，让数据积累
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 500
    double_dqn: bool = True
    grad_clip_norm: float = 10.0


@dataclass
class LatticePlannerConfig:
    """Configuration for lattice trajectory generation.

    Attributes:
        horizon: Planning horizon in timesteps (synced from parent)
        dt: Time step duration in seconds (synced from parent)
        lateral_offsets: Lateral offset options in meters
        target_speeds: Target speed options in m/s
        include_emergency_brake: Whether to include emergency brake action

    Note:
        num_trajectories is dynamically computed from lateral_offsets × target_speeds
        plus optional extra_low_speed (single straight trajectory).
    """

    horizon: int | None = None  # None = read from global config
    dt: float | None = None  # None = read from global config
    lateral_offsets: List[float] | None = None  # None = read from global config
    target_speeds: List[float] | None = None  # None = read from global config
    extra_low_speed: float | None = None  # None = read from global config
    include_emergency_brake: bool = False

    @property
    def num_trajectories(self) -> int:
        """Dynamically compute number of trajectories.

        Returns:
            len(lateral_offsets) × len(target_speeds) (+1 if extra_low_speed enabled)
        """
        base = len(self.lateral_offsets) * len(self.target_speeds)
        return base + (1 if self.extra_low_speed is not None else 0)

    def __post_init__(self):
        """Load all parameters from global config if not explicitly set."""
        from c2o_drive.config.global_config import get_global_config
        gc = get_global_config()

        # Load all lattice parameters from global config
        if self.horizon is None:
            self.horizon = gc.time.default_horizon
        if self.dt is None:
            self.dt = gc.time.dt
        if self.lateral_offsets is None:
            self.lateral_offsets = gc.lattice.lateral_offsets
        if self.target_speeds is None:
            self.target_speeds = gc.lattice.speed_variations
        if self.extra_low_speed is None:
            self.extra_low_speed = gc.lattice.extra_low_speed


@dataclass
class StateEncoderConfig:
    """Configuration for state encoding.

    Attributes:
        state_dim: Target dimension for encoded state
        max_agents: Maximum number of agents to encode
        normalization_vmax: Maximum speed for velocity normalization (m/s)
        normalization_dmax: Maximum distance for position normalization (m)
    """

    state_dim: int = 128
    max_agents: int = 10
    normalization_vmax: float = 20.0
    normalization_dmax: float = 100.0


@dataclass
class RCRLPlannerConfig(PlannerConfig):
    """Main configuration for RCRL planner algorithm.

    This configuration follows the C2OSR pattern with hierarchical structure
    and single source of truth for shared parameters (horizon, dt, gamma).

    Attributes:
        horizon: Planning horizon in timesteps (single source of truth)
        dt: Time step duration in seconds (single source of truth)
        gamma: Discount factor for rewards (single source of truth)
        device: Device for neural network ("cpu", "cuda", "cuda:0", etc.)
        use_reference_path: Whether to use reference path for planning
        max_episode_steps: Maximum steps per episode
        reachability: Reachability computation configuration
        constraint: Safety constraint configuration
        network: Neural network architecture configuration
        training: DQN training configuration
        lattice: Lattice planner configuration
        state_encoder: State encoding configuration
    """

    # Single source of truth parameters
    horizon: int = 10
    dt: float = 0.1
    gamma: float = 0.99

    # Device configuration
    device: str = "cpu"

    # Planning configuration
    use_reference_path: bool = True
    max_episode_steps: int = 500

    # Sub-configurations
    reachability: ReachabilityConfig = field(default_factory=ReachabilityConfig)
    constraint: ConstraintConfig = field(default_factory=ConstraintConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    lattice: LatticePlannerConfig = field(default_factory=LatticePlannerConfig)
    state_encoder: StateEncoderConfig = field(default_factory=StateEncoderConfig)

    def __post_init__(self):
        """Synchronize shared parameters to all sub-configurations.

        This ensures single source of truth for horizon, dt, and gamma.
        Following the C2OSR pattern.
        """
        # Synchronize horizon
        self.reachability.horizon = self.horizon
        self.lattice.horizon = self.horizon

        # Synchronize dt
        self.reachability.dt = self.dt
        self.lattice.dt = self.dt

        # Synchronize gamma
        self.training.gamma = self.gamma

        # Ensure state_dim consistency
        self.network.state_dim = self.state_encoder.state_dim

    @classmethod
    def from_global_config(cls) -> "RCRLPlannerConfig":
        """Create configuration from global config.

        Returns:
            RCRLPlannerConfig instance with parameters from global config
        """
        from c2o_drive.config.global_config import get_global_config

        gc = get_global_config()

        return cls(
            horizon=gc.lattice.horizon,
            dt=gc.lattice.dt,
            gamma=gc.reward.gamma,
            lattice=LatticePlannerConfig(
                lateral_offsets=gc.lattice.lateral_offsets,
                target_speeds=gc.lattice.speed_variations,
                extra_low_speed=gc.lattice.extra_low_speed,
                horizon=gc.lattice.horizon,
                dt=gc.lattice.dt,
            ),
        )

    def get_n_actions(self) -> int:
        """Calculate total number of actions.

        Returns:
            Total number of discrete actions
        """
        n_lattice = len(self.lattice.lateral_offsets) * len(self.lattice.target_speeds)
        if self.lattice.extra_low_speed is not None:
            n_lattice += 1
        if self.lattice.include_emergency_brake:
            return n_lattice + 1
        return n_lattice


__all__ = [
    "ReachabilityConfig",
    "ConstraintConfig",
    "NetworkConfig",
    "TrainingConfig",
    "LatticePlannerConfig",
    "StateEncoderConfig",
    "RCRLPlannerConfig",
]
