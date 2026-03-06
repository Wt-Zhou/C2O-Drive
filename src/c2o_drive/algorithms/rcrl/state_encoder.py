"""State encoder module for RCRL algorithm.

Aligned with PPO hand-crafted feature extraction for consistency across algorithms.
"""

from typing import List, Optional, Tuple
import numpy as np

from c2o_drive.core.types import WorldState, EgoState, AgentState
from c2o_drive.algorithms.rcrl.config import StateEncoderConfig


class StateEncoder:
    """Encodes WorldState into fixed-dimension feature vectors.

    Uses PPO-style hand-crafted features:
    - Ego: normalized position, speed, heading (cos/sin)
    - Goal (if available): relative position
    - Agent features (nearest N): relative position, speed, heading (cos/sin)
    - Zero padding to state_dim
    """

    def __init__(self, config: StateEncoderConfig):
        """Initialize state encoder.

        Args:
            config: State encoder configuration
        """
        self.config = config
        self.state_dim = config.state_dim
        self.max_agents = config.max_agents
        self.vmax = config.normalization_vmax
        self.dmax = config.normalization_dmax

    def encode(
        self,
        world_state: WorldState,
        reference_path: Optional[List[Tuple[float, float]]] = None,
    ) -> np.ndarray:
        """Encode WorldState into feature vector.

        Feature structure (ALL RELATIVE TO EGO FRAME):
        - Ego features (3): [|v|, 0, 0] (position is always 0 in ego frame)
        - Goal features (2): [rel_x_ego, rel_y_ego] (in ego frame)
        - Agent features (max_agents × 5):
            [rel_x_ego, rel_y_ego, speed, rel_cos_heading, rel_sin_heading]
        - Zero padding to state_dim

        Key insight: Action semantics (lateral offset) are relative to ego heading,
        so state encoding must also be relative for the network to generalize.

        Args:
            world_state: Current world state
            reference_path: Optional reference path for goal extraction

        Returns:
            Feature vector of shape (state_dim,)
        """
        features = []

        ego = world_state.ego
        ego_speed = np.linalg.norm(ego.velocity_mps)
        ego_yaw = ego.yaw_rad

        # Ego features: only speed (position is 0 in ego frame, heading is forward)
        # We keep 5 slots for compatibility but use them differently
        features.extend(
            [
                ego_speed / self.vmax,  # Normalized speed
                0.0,  # Ego is always at origin in ego frame
                0.0,  # Ego is always at origin in ego frame
                1.0,  # cos(0) - ego heading is forward in ego frame
                0.0,  # sin(0) - ego heading is forward in ego frame
            ]
        )

        # Goal features (transformed to ego frame)
        if hasattr(world_state, "goal") and world_state.goal is not None:
            # Transform goal to ego frame
            goal_world = np.array(world_state.goal.position_m) - np.array(ego.position_m)
            goal_ego_x = goal_world[0] * np.cos(ego_yaw) + goal_world[1] * np.sin(ego_yaw)
            goal_ego_y = -goal_world[0] * np.sin(ego_yaw) + goal_world[1] * np.cos(ego_yaw)
            features.extend([goal_ego_x / self.dmax, goal_ego_y / self.dmax])
        else:
            features.extend([0.0, 0.0])

        # Agent features (transformed to ego frame)
        for i, agent in enumerate(world_state.agents[: self.max_agents]):
            # Position relative to ego, then transform to ego frame
            agent_world = np.array(agent.position_m) - np.array(ego.position_m)
            agent_ego_x = agent_world[0] * np.cos(ego_yaw) + agent_world[1] * np.sin(ego_yaw)
            agent_ego_y = -agent_world[0] * np.sin(ego_yaw) + agent_world[1] * np.cos(ego_yaw)

            # Heading relative to ego heading
            rel_heading = agent.heading_rad - ego_yaw

            agent_speed = np.linalg.norm(agent.velocity_mps)
            features.extend(
                [
                    agent_ego_x / self.dmax,
                    agent_ego_y / self.dmax,
                    agent_speed / self.vmax,
                    np.cos(rel_heading),
                    np.sin(rel_heading),
                ]
            )

        # Pad remaining agent slots
        missing = self.max_agents - min(len(world_state.agents), self.max_agents)
        if missing > 0:
            features.extend([0.0] * (missing * 5))

        # Pad or truncate to state_dim
        if len(features) < self.state_dim:
            features.extend([0.0] * (self.state_dim - len(features)))
        else:
            features = features[: self.state_dim]

        return np.array(features, dtype=np.float32)

    def get_feature_dim(self) -> int:
        """Get the dimension of encoded features.

        Returns:
            Feature dimension
        """
        return self.state_dim


__all__ = ["StateEncoder"]
