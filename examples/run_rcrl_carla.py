#!/usr/bin/env python3
"""
RCRL + CARLA Integration Script

Integrates Reachability-Constrained Reinforcement Learning (RCRL) algorithm
with CARLA simulation environment.

Features:
- Uses RCRLPlanner (following standard planner interface)
- Uses CarlaEnvironment (Gym standard interface)
- Forward reachable set computation for safety
- Configurable hard/soft safety constraints
- Supports predefined scenario library
- TensorBoard logging
- Model checkpointing

Prerequisites:
- CARLA server must be running (default: localhost:2000)
- carla python package must be installed or path configured
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np
import matplotlib.pyplot as plt
import time
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

# Add project root to path
_repo_root = Path(__file__).resolve().parents[1]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

_src_path = _repo_root / "src"
if _src_path.exists() and str(_src_path) not in sys.path:
    sys.path.insert(0, str(_src_path))

# RCRL components
from c2o_drive.algorithms.rcrl import (
    RCRLPlanner,
    RCRLPlannerConfig,
    create_rcrl_planner,
    create_hard_constraint_planner,
    create_soft_constraint_planner,
)
import c2o_drive
from c2o_drive.algorithms.rcrl import planner as rcrl_planner_mod
from c2o_drive.environments.carla import simulator as carla_sim_mod

# CARLA environment components
from c2o_drive.environments.carla_env import CarlaEnvironment
from c2o_drive.environments.carla.scenarios import (
    get_scenario,
    list_scenarios
)
from c2o_drive.core.planner import Transition
from c2o_drive.core.types import EgoControl, WorldState
from c2o_drive.config import get_global_config

# Metrics collection
from c2o_drive.utils.metrics_collector import MetricsCollector

# Trajectory visualization
from c2o_drive.algorithms.rcrl.trajectory_visualizer import (
    RCRLTrajectoryVisualizer,
    plot_reachability_and_trajectories,
)

# TensorBoard logging
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    print("Warning: TensorBoard not available. Install with: pip install tensorboard")


class RCRLTrainer:
    """RCRL Trainer for CARLA environment."""

    def __init__(
        self,
        planner: RCRLPlanner,
        env: CarlaEnvironment,
        output_dir: Path,
        log_dir: Optional[Path] = None,
        save_interval: int = 50,
        verbose: bool = True,
        eval_mode: bool = False,
        save_reachability: bool = False,
        scenario_name: Optional[str] = None,
    ):
        """Initialize trainer.

        Args:
            planner: RCRL planner instance
            env: CARLA environment
            output_dir: Directory for checkpoints
            log_dir: Directory for TensorBoard logs
            save_interval: Save checkpoint every N episodes
            verbose: Print training progress
            scenario_name: Scenario name for metrics tracking
        """
        self.planner = planner
        self.env = env
        self.output_dir = output_dir
        self.save_interval = save_interval
        self.verbose = verbose
        self.eval_mode = eval_mode
        self.save_reachability = save_reachability
        self.scenario_name = scenario_name or "unknown"

        # Create directories
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # TensorBoard writer
        self.writer = None
        if TENSORBOARD_AVAILABLE and log_dir:
            self.writer = SummaryWriter(log_dir=str(log_dir))

        # Statistics
        self.episode_rewards = []
        self.episode_lengths = []
        self.safety_violations = []

        # Reward/summary logs (aligned with PPO/Rainbow)
        self.reward_log_path = self.output_dir / "reward_breakdown.txt"
        self.summary_log_path = self.output_dir / "episode_summary.csv"

        with open(self.reward_log_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("RCRL Training Reward Breakdown Log\n")
            f.write(f"Scenario: {self.scenario_name}\n")
            f.write(f"Start Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")

        with open(self.summary_log_path, 'w') as f:
            f.write("Episode,Reward,Collision,NearMiss,Steps,Action,Outcome\n")

        # Metrics collector
        self.metrics = MetricsCollector(
            algorithm_name="RCRL",
            scenario_name=self.scenario_name,
            output_dir=str(self.output_dir),
        )

        # Trajectory visualizer for Q-value and safety analysis
        n_trajectories = planner.config.get_n_actions()
        self.trajectory_visualizer = RCRLTrajectoryVisualizer(
            output_dir=str(self.output_dir),
            n_trajectories=n_trajectories,
        )

        if self.save_reachability:
            (self.output_dir / "reachability").mkdir(parents=True, exist_ok=True)

    def _save_reachability_plot(
        self,
        episode_id: int,
        ego_reachable_sets: List[Dict[int, Any]],
        agent_reachable_sets: Dict[str, Dict[int, Any]],
        selected_action_idx: int,
        state: WorldState,
        episode_states: Optional[List[WorldState]] = None,
    ) -> None:
        """Save geometric reachability visualization.

        Plots OBB (Oriented Bounding Box) for vehicles and Circle for pedestrians.
        """
        if not self.save_reachability:
            return

        from matplotlib.patches import Polygon, Circle

        fig, ax = plt.subplots(figsize=(7, 7), dpi=120)
        ax.set_title(f"Geometric Reachability (ep{episode_id})")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.2)

        # Plot selected ego reachable sets (OBBs)
        if 0 <= selected_action_idx < len(ego_reachable_sets):
            for timestep, geo_set in ego_reachable_sets[selected_action_idx].items():
                if geo_set.shape_type == "obb":
                    corners = geo_set.get_obb_corners()
                    poly = Polygon(corners, fill=True, facecolor='gold', edgecolor='orange',
                                   alpha=0.3, linewidth=0.5)
                    ax.add_patch(poly)
                elif geo_set.shape_type == "circle":
                    circle = Circle(geo_set.center, geo_set.radius,
                                    fill=True, facecolor='gold', edgecolor='orange',
                                    alpha=0.3, linewidth=0.5)
                    ax.add_patch(circle)

        # Plot agent reachable sets (OBBs or Circles)
        for agent_id, agent_sets in agent_reachable_sets.items():
            for timestep, geo_set in agent_sets.items():
                if geo_set.shape_type == "obb":
                    corners = geo_set.get_obb_corners()
                    poly = Polygon(corners, fill=True, facecolor='lightblue', edgecolor='blue',
                                   alpha=0.15, linewidth=0.3)
                    ax.add_patch(poly)
                elif geo_set.shape_type == "circle":
                    circle = Circle(geo_set.center, geo_set.radius,
                                    fill=True, facecolor='lightgreen', edgecolor='green',
                                    alpha=0.15, linewidth=0.3)
                    ax.add_patch(circle)

        # Ego/agents current positions
        ego_x, ego_y = state.ego.position_m
        ax.scatter([ego_x], [ego_y], s=30, color="red", marker="x", label="ego")
        for agent in state.agents:
            ax.scatter([agent.position_m[0]], [agent.position_m[1]], s=20, color="blue", marker="o")

        # Plot episode trajectories (ego + agents)
        if episode_states:
            ego_traj = np.array([s.ego.position_m for s in episode_states], dtype=float)
            if ego_traj.size > 0:
                ax.plot(ego_traj[:, 0], ego_traj[:, 1], color="red", linewidth=1.5, alpha=0.8, label="ego traj")

            agent_trajs: Dict[str, List[tuple]] = {}
            for s in episode_states:
                for agent in s.agents:
                    agent_trajs.setdefault(agent.agent_id, []).append(agent.position_m)
            for traj in agent_trajs.values():
                if len(traj) < 2:
                    continue
                arr = np.array(traj, dtype=float)
                ax.plot(arr[:, 0], arr[:, 1], color="gray", linewidth=1.0, alpha=0.35)

        # Auto-zoom around data for readability
        bounds_points = []
        if episode_states:
            bounds_points.extend([s.ego.position_m for s in episode_states])
            for s in episode_states:
                bounds_points.extend([a.position_m for a in s.agents])
        # Add reachable set centers to bounds
        if 0 <= selected_action_idx < len(ego_reachable_sets):
            for timestep, geo_set in ego_reachable_sets[selected_action_idx].items():
                bounds_points.append(geo_set.center)
        for agent_sets in agent_reachable_sets.values():
            for geo_set in agent_sets.values():
                bounds_points.append(geo_set.center)

        if bounds_points:
            pts = np.array(bounds_points, dtype=float)
            min_x, min_y = pts.min(axis=0)
            max_x, max_y = pts.max(axis=0)
            pad = max(5.0, 0.1 * max(max_x - min_x, max_y - min_y))
            ax.set_xlim(min_x - pad, max_x + pad)
            ax.set_ylim(min_y - pad, max_y + pad)
        else:
            ax.set_xlim(-50, 50)
            ax.set_ylim(-50, 50)

        ax.text(0.01, 0.99, f"Selected trajectory = {selected_action_idx}", transform=ax.transAxes,
                ha="left", va="top", fontsize=8)
        out_path = self.output_dir / "reachability" / f"episode_{episode_id:04d}.png"
        fig.tight_layout()
        fig.savefig(out_path)
        plt.close(fig)

        # Save geometric info for inspection
        txt_path = self.output_dir / "reachability" / f"episode_{episode_id:04d}_geometric.txt"
        with open(txt_path, "w") as f:
            f.write("Geometric Reachability Sets\n")
            f.write("=" * 60 + "\n\n")
            for traj_idx, ego_set in enumerate(ego_reachable_sets):
                f.write(f"Trajectory {traj_idx}:\n")
                for timestep, geo_set in sorted(ego_set.items()):
                    if geo_set.shape_type == "obb":
                        f.write(f"  t={timestep}: OBB center={geo_set.center}, "
                                f"L={geo_set.length:.2f}, W={geo_set.width:.2f}, "
                                f"heading={geo_set.heading:.3f}\n")
                    else:
                        f.write(f"  t={timestep}: Circle center={geo_set.center}, "
                                f"r={geo_set.radius:.2f}\n")
            f.write("\nAgent Reachable Sets:\n")
            for agent_id, agent_sets in agent_reachable_sets.items():
                f.write(f"\n  Agent {agent_id}:\n")
                for timestep, geo_set in sorted(agent_sets.items()):
                    if geo_set.shape_type == "obb":
                        f.write(f"    t={timestep}: OBB center={geo_set.center}, "
                                f"L={geo_set.length:.2f}, W={geo_set.width:.2f}\n")
                    else:
                        f.write(f"    t={timestep}: Circle center={geo_set.center}, "
                                f"r={geo_set.radius:.2f}\n")

    def _trajectory_to_control(self, current_state, trajectory, step_idx) -> EgoControl:
        """Convert trajectory waypoint to control command (aligned with C2OSR).

        Args:
            current_state: Current world state
            trajectory: Selected lattice trajectory
            step_idx: Current step index in trajectory

        Returns:
            Control command for this step
        """
        if step_idx + 1 >= len(trajectory.waypoints):
            return EgoControl(throttle=0.0, steer=0.0, brake=1.0)

        target_x, target_y = trajectory.waypoints[step_idx + 1]
        current_x, current_y = current_state.ego.position_m

        # Calculate heading error
        dx = target_x - current_x
        dy = target_y - current_y
        target_heading = np.arctan2(dy, dx)
        heading_error = target_heading - current_state.ego.yaw_rad
        heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))

        # P-controller for steering
        steer = np.clip(heading_error * 0.5, -1.0, 1.0)

        # Speed control
        current_speed = np.linalg.norm(np.array(current_state.ego.velocity_mps))
        speed_error = trajectory.target_speed - current_speed

        if speed_error > 0.5:
            throttle = 0.6
            brake = 0.0
        elif speed_error < -0.5:
            throttle = 0.0
            brake = 0.5
        else:
            throttle = 0.3
            brake = 0.0

        return EgoControl(throttle=throttle, steer=steer, brake=brake)

    def _compute_q_statistics(self, state_features) -> Dict[str, float]:
        """Compute Q-value statistics (using Q-network for RCRL).

        Args:
            state_features: State features tensor

        Returns:
            Dictionary with Q-value statistics (mean, std, min, max)
        """
        with torch.no_grad():
            q_values = self.planner.q_network(state_features)
            q_np = q_values.cpu().numpy().flatten()

        return {
            'mean': float(np.mean(q_np)),
            'std': float(np.std(q_np)),
            'min': float(np.min(q_np)),
            'max': float(np.max(q_np)),
        }

    def _compute_min_distance(self, episode_states) -> float:
        """Compute minimum distance to any agent during episode.

        Args:
            episode_states: List of world states during episode

        Returns:
            Minimum distance to any agent (in meters)
        """
        min_dist = float('inf')

        for state in episode_states:
            ego_pos = np.array(state.ego.position_m)

            for agent in state.agents:
                agent_pos = np.array(agent.position_m)
                dist = np.linalg.norm(ego_pos - agent_pos)
                min_dist = min(min_dist, dist)

        return min_dist if min_dist != float('inf') else 100.0

    def run_episode(
        self,
        episode_id: int,
        max_steps: int,
        scenario_name: Optional[str] = None,
        seed: Optional[int] = None,
        deterministic: bool = False,
    ) -> Dict[str, Any]:
        """Run single episode.

        Args:
            episode_id: Episode number
            max_steps: Maximum steps per episode
            scenario_name: Scenario name (optional)
            seed: Random seed

        Returns:
            Episode statistics
        """
        # Reset environment
        scenario_def = None
        if scenario_name:
            scenario_def = get_scenario(scenario_name)

        reset_options = {}
        if scenario_def:
            reset_options['scenario_config'] = {
                'scenario': scenario_def,
                'scenario_name': scenario_name,
            }

        state, info = self.env.reset(seed=seed, options=reset_options)
        reference_path = info.get('reference_path', [])

        # Reset planner
        self.planner.reset()

        # 1. Generate all candidate trajectories
        if reference_path is None or len(reference_path) == 0:
            # Create a simple forward reference path if none provided
            ego_x, ego_y = state.ego.position_m
            reference_path = [
                (ego_x + i * 5.0, ego_y) for i in range(self.planner.config.lattice.horizon + 1)
            ]

        ego_state_tuple = (
            state.ego.position_m[0],
            state.ego.position_m[1],
            state.ego.yaw_rad,
        )

        if self.planner.lattice_planner is None:
            from c2o_drive.utils.lattice_planner import LatticePlanner
            self.planner.lattice_planner = LatticePlanner(
                lateral_offsets=self.planner.config.lattice.lateral_offsets,
                speed_variations=self.planner.config.lattice.target_speeds,
                num_trajectories=self.planner.config.lattice.num_trajectories,
                extra_low_speed=self.planner.config.lattice.extra_low_speed,
            )
            if self.verbose:
                print(
                    f"[RCRL] lattice_planner: num={self.planner.config.lattice.num_trajectories} "
                    f"extra_low_speed={self.planner.config.lattice.extra_low_speed}"
                )

        candidate_trajectories = self.planner.lattice_planner.generate_trajectories(
            reference_path=reference_path,
            horizon=self.planner.config.lattice.horizon,
            dt=self.planner.config.lattice.dt,
            ego_state=ego_state_tuple,
        )

        if not candidate_trajectories:
            # No valid trajectories, return immediately
            return {
                'episode': episode_id,
                'reward': 0.0,
                'steps': 0,
                'collision': False,
                'safety_violations': 0,
            }

        # 2. Select trajectory using RCRL policy (with safety constraints)
        # Compute geometric reachable sets for each candidate trajectory
        ego_reachable_sets = []
        for traj in candidate_trajectories:
            headings = getattr(traj, 'headings', None)
            ego_reach = self.planner.reachability_module.compute_ego_reachable_set(
                state.ego, traj.waypoints, headings=headings
            )
            ego_reachable_sets.append(ego_reach)

        agents_for_reachability = state.agents
        if self.scenario_name == "s2" and len(state.agents) > 1:
            # In s2, ignore the rear background vehicle for reachability.
            rear_agent = max(state.agents, key=lambda a: a.position_m[1])
            agents_for_reachability = [a for a in state.agents if a is not rear_agent]
        agent_reachable_sets = self.planner.reachability_module.compute_agent_reachable_sets(
            agents_for_reachability
        )
        # Keep verbose reachability prints disabled; risk summary is sufficient.

        state_features_np = self.planner.state_encoder.encode(state, reference_path)
        # IMPORTANT: Save state features to planner for virtual negative samples!
        self.planner._last_state_features = state_features_np

        state_features = torch.tensor(
            state_features_np, dtype=torch.float32, device=self.planner.device
        ).unsqueeze(0)
        with torch.no_grad():
            all_q_values = self.planner.q_network(state_features).squeeze(0)

        if all_q_values.shape[0] >= len(candidate_trajectories):
            q_values = all_q_values[: len(candidate_trajectories)]
        else:
            padding = torch.zeros(
                len(candidate_trajectories) - all_q_values.shape[0],
                device=self.planner.device,
            )
            q_values = torch.cat([all_q_values, padding], dim=0)

        if self.planner.config.constraint.mode == "hard":
            # ========== 详细调试：可达集结构 ==========
            print(f"\n{'='*80}")
            print(f"[DEBUG] ===== 可达集与碰撞检测详细分析 =====")
            print(f"{'='*80}")

            print(f"\n[DEBUG] 候选轨迹数量: {len(candidate_trajectories)}")
            print(f"[DEBUG] ego_reachable_sets 数量: {len(ego_reachable_sets)}")
            print(f"[DEBUG] agent_reachable_sets 数量: {len(agent_reachable_sets)}")

            # 打印每条轨迹的可达集时间步
            for traj_idx, ego_reach in enumerate(ego_reachable_sets[:3]):  # 只打印前3条
                timesteps = sorted(ego_reach.keys())
                print(f"[DEBUG] 轨迹{traj_idx} ego可达集时间步: {timesteps}")

            # 打印智能体可达集
            for agent_id, agent_reach in agent_reachable_sets.items():
                timesteps = sorted(agent_reach.keys())
                print(f"[DEBUG] 智能体'{agent_id}' 可达集时间步: {timesteps}")
                # 打印第一个时间步的形状
                if timesteps:
                    first_set = agent_reach[timesteps[0]]
                    print(f"         形状类型: {first_set.shape_type}, 中心: {first_set.center}")

            # ========== 逐轨迹检查碰撞 ==========
            print(f"\n[DEBUG] ----- 逐轨迹碰撞检测 -----")
            for traj_idx in range(min(5, len(ego_reachable_sets))):  # 检查前5条
                ego_reach = ego_reachable_sets[traj_idx]
                collision_found = False
                collision_detail = ""

                for timestep, ego_set in ego_reach.items():
                    for agent_id, agent_timesteps in agent_reachable_sets.items():
                        if timestep in agent_timesteps:
                            agent_set = agent_timesteps[timestep]
                            is_collision = self.planner.constraint_enforcer.check_collision(ego_set, agent_set)
                            if is_collision:
                                collision_found = True
                                collision_detail = f"t={timestep}, agent={agent_id}"
                                break
                    if collision_found:
                        break

                status = "UNSAFE (collision)" if collision_found else "SAFE"
                print(f"[DEBUG] 轨迹{traj_idx}: {status} {collision_detail}")

            # ========== 使用 apply_constraints 检查 ==========
            safe_indices = self.planner.constraint_enforcer.apply_constraints(
                ego_reachable_sets, agent_reachable_sets, q_values=None
            )
            print(f"\n[DEBUG] apply_constraints 返回的 safe_indices: {safe_indices}")

            # ========== 使用 compute_risks 检查 ==========
            risks_check = self.planner.constraint_enforcer.compute_risks(
                ego_reachable_sets, agent_reachable_sets
            )
            print(f"[DEBUG] compute_risks 返回的风险值: {[f'{r:.4f}' for r in risks_check[:8]]}")

            print(f"\n[DEBUG] Q值: {q_values.cpu().numpy()}")
            print(f"{'='*80}\n")

            action_idx = self.planner._select_action_hard_constraint(
                ego_reachable_sets,
                agent_reachable_sets,
                q_values,
                len(candidate_trajectories),
                deterministic=deterministic,
            )
            print(f"[DEBUG] 最终选择的动作: {action_idx}")
        else:
            action_idx = self.planner._select_action_soft_constraint(
                ego_reachable_sets, agent_reachable_sets, q_values, deterministic=deterministic
            )

        reachability_snapshot = {
            "ego_reachable_sets": ego_reachable_sets,
            "agent_reachable_sets": agent_reachable_sets,
            "selected_action_idx": action_idx,
            "state": state,
        }

        # Compute risks and safe mask for visualization
        risks = self.planner.constraint_enforcer.compute_risks(
            ego_reachable_sets, agent_reachable_sets
        )
        risks_array = np.array(risks)
        safe_mask = risks_array < 1.0  # Safe = risk < 1.0 (no collision predicted)
        q_values_np = q_values.cpu().numpy()

        # Debug: print all trajectories' Q-values and safety status
        try:
            safe_indices = [i for i, r in enumerate(risks) if r < 1.0]
            unsafe_indices = [i for i, r in enumerate(risks) if r >= 1.0]
            safe_count = len(safe_indices)
            selected_risk = risks[action_idx]
            is_safe = "SAFE" if selected_risk < 1.0 else "COLLISION RISK!"

            print(f"\n{'='*70}")
            print(f"[RCRL Episode {episode_id}] mode={self.planner.config.constraint.mode} eps={self.planner._epsilon:.3f}")
            print(f"{'='*70}")

            # Print Q-values table header
            print(f"{'Traj':<6} {'Q-Value':<12} {'Risk':<10} {'Status':<10} {'Selected':<10}")
            print(f"{'-'*50}")

            # Print each trajectory
            for i in range(len(q_values_np)):
                q_val = q_values_np[i]
                risk_val = risks_array[i] if i < len(risks_array) else 0
                status = "SAFE" if risk_val < 1.0 else "UNSAFE"
                selected_mark = "  <====" if i == action_idx else ""
                print(f"T{i:<5} {q_val:<12.4f} {risk_val:<10.4f} {status:<10} {selected_mark}")

            print(f"{'-'*50}")

            # Summary statistics
            safe_q_values = q_values_np[safe_mask] if safe_mask.any() else np.array([])
            unsafe_q_values = q_values_np[~safe_mask] if (~safe_mask).any() else np.array([])

            print(f"Safe trajectories ({safe_count}): ", end="")
            if len(safe_q_values) > 0:
                print(f"Q_mean={safe_q_values.mean():.4f}, Q_max={safe_q_values.max():.4f}, Q_min={safe_q_values.min():.4f}")
            else:
                print("None")

            print(f"Unsafe trajectories ({len(unsafe_indices)}): ", end="")
            if len(unsafe_q_values) > 0:
                print(f"Q_mean={unsafe_q_values.mean():.4f}, Q_max={unsafe_q_values.max():.4f}, Q_min={unsafe_q_values.min():.4f}")
            else:
                print("None")

            print(f"Selected: T{action_idx} (Q={q_values_np[action_idx]:.4f}, risk={selected_risk:.4f}) [{is_safe}]")
            print(f"{'='*70}\n")

        except Exception as e:
            import traceback
            print(f"[RCRL] debug error: {e}")
            traceback.print_exc()

        # Ensure action index is valid
        if action_idx >= len(candidate_trajectories):
            action_idx = 0

        # Keep planner action index in sync for training updates
        self.planner._last_action_idx = action_idx

        selected_trajectory = candidate_trajectories[action_idx]
        num_waypoints = len(selected_trajectory.waypoints)

        # Limit episode length to trajectory length
        max_steps = min(max_steps, num_waypoints - 1)

        # Save spatial visualization of trajectories and reachable sets
        # Only save periodically to avoid too many files (every 10 episodes + first 5)
        should_save_spatial = (episode_id <= 5) or (episode_id % 10 == 0)
        if should_save_spatial:
            spatial_dir = self.output_dir / "spatial_analysis"
            spatial_dir.mkdir(parents=True, exist_ok=True)
            spatial_plot_path = spatial_dir / f"spatial_ep{episode_id:04d}.png"
            try:
                plot_reachability_and_trajectories(
                    output_path=str(spatial_plot_path),
                    candidate_trajectories=candidate_trajectories,
                    ego_reachable_sets=ego_reachable_sets,
                    agent_reachable_sets=agent_reachable_sets,
                    risks=risks_array,
                    q_values=q_values_np,
                    selected_idx=action_idx,
                    ego_state=state.ego,
                    agents=state.agents,
                    episode_id=episode_id,
                    epsilon=self.planner._epsilon,
                    constraint_mode=self.planner.config.constraint.mode,
                )
            except Exception as e:
                print(f"[RCRL] Spatial plot error: {e}")

        # 3. Execute trajectory waypoint by waypoint
        episode_reward = 0.0
        episode_steps = 0
        collision = False
        safety_violations = 0
        episode_states = [state]  # Track all states for metrics
        episode_start_time = time.time()
        initial_state = state
        last_step_info = {}
        last_terminated = False
        last_truncated = False
        reward_breakdown_accum = {}

        for step in range(max_steps):
            # Convert waypoint to control (using step+1 as target)
            control = self._trajectory_to_control(state, selected_trajectory, step)

            # Execute in environment
            step_result = self.env.step(control)

            # Track safety violations (if available in info)
            if step_result.info.get('safety_violation', False):
                safety_violations += 1

            # Accumulate reward breakdown (if provided by env)
            if 'reward_breakdown' in step_result.info:
                for comp_name, comp_data in step_result.info['reward_breakdown'].items():
                    if comp_name not in reward_breakdown_accum:
                        reward_breakdown_accum[comp_name] = {
                            'raw': 0.0,
                            'weighted': 0.0,
                            'weight': comp_data.get('weight', 1.0),
                        }
                    reward_breakdown_accum[comp_name]['raw'] += comp_data.get('raw', 0.0)
                    reward_breakdown_accum[comp_name]['weighted'] += comp_data.get('weighted', 0.0)

            # Update state
            state = step_result.observation
            episode_states.append(state)  # Track states
            episode_reward += step_result.reward
            episode_steps += 1
            last_step_info = step_result.info
            last_terminated = step_result.terminated
            last_truncated = step_result.truncated

            # Check termination
            if step_result.terminated or step_result.truncated:
                collision = step_result.info.get('collision', False)
                break

        episode_time = time.time() - episode_start_time

        # Save offline plot with reachability + episode trajectories
        self._save_reachability_plot(
            episode_id=episode_id,
            ego_reachable_sets=reachability_snapshot["ego_reachable_sets"],
            agent_reachable_sets=reachability_snapshot["agent_reachable_sets"],
            selected_action_idx=reachability_snapshot["selected_action_idx"],
            state=reachability_snapshot["state"],
            episode_states=episode_states,
        )

        # Episode-level update (align with Rainbow DQN single-decision setup)
        metrics = None
        if not self.eval_mode:
            transition = Transition(
                state=initial_state,
                action=control,
                reward=episode_reward,
                next_state=state,
                terminated=True,
                truncated=last_truncated,
                info=last_step_info,
            )
            metrics = self.planner.update(transition)

        # Determine outcome
        if collision:
            outcome = 'collision'
        elif episode_steps >= max_steps:
            outcome = 'timeout'
        elif step_result.terminated and not collision:
            outcome = 'success'
        else:
            outcome = 'success'

        # Compute metrics
        q_stats = self._compute_q_statistics(state_features)
        min_distance = self._compute_min_distance(episode_states)
        # Near-miss判定（包含collision情况：碰撞本身就是最严重的near-miss）
        global_config = get_global_config()
        near_miss = (min_distance < global_config.safety.near_miss_threshold_m) or collision

        # Record episode data for metrics
        episode_data = {
            'episode_id': episode_id,
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'steps': episode_steps,
            'total_reward': episode_reward,
            'episode_time': episode_time,
            'outcome': outcome,
            'collision': collision,
            'near_miss': near_miss,
            'min_distance_to_agents': min_distance,
            'q_value_mean': q_stats['mean'],
            'q_value_std': q_stats['std'],
            'q_value_min': q_stats['min'],
            'q_value_max': q_stats['max'],
            'selected_action_idx': action_idx,
            'q_loss': getattr(metrics, 'q_loss', None) if metrics else None,
            'epsilon': self.planner.epsilon if hasattr(self.planner, 'epsilon') else None,
            'safety_violations': safety_violations,  # RCRL-specific metric
        }

        self.metrics.add_episode(episode_data)

        # Write reward breakdown log (aligned with PPO/Rainbow)
        with open(self.reward_log_path, 'a') as f:
            f.write(f"Episode {episode_id}\n")
            f.write(f"  Total Reward: {episode_reward:.4f}\n")
            f.write("  Reward Breakdown:\n")
            if reward_breakdown_accum:
                for comp_name, comp_data in reward_breakdown_accum.items():
                    f.write(
                        f"    {comp_name}: raw={comp_data['raw']:.4f}, "
                        f"weighted={comp_data['weighted']:.4f}, "
                        f"weight={comp_data['weight']}\n"
                    )
            else:
                f.write("    (no reward_breakdown available)\n")
            f.write("\n")

        # Append episode summary CSV (aligned with PPO/Rainbow)
        with open(self.summary_log_path, 'a') as f:
            f.write(
                f"{episode_id},{episode_reward:.2f},{int(collision)},"
                f"{int(near_miss)},{episode_steps},{action_idx},{outcome}\n"
            )

        # Add data to trajectory visualizer
        self.trajectory_visualizer.add_episode(
            episode_id=episode_id,
            q_values=q_values_np,
            safe_mask=safe_mask,
            risks=risks_array,
            selected_idx=action_idx,
            total_reward=episode_reward,
            collision=collision,
            epsilon=self.planner._epsilon,
        )

        # Episode statistics (for compatibility)
        stats = {
            'episode': episode_id,
            'reward': episode_reward,
            'steps': episode_steps,
            'collision': collision,
            'safety_violations': safety_violations,
        }

        return stats

    def _save_training_curve(self, window: int = 10) -> None:
        """Save training reward curve as PNG image.

        Args:
            window: Moving average window size (default: 10)
        """
        if not self.metrics.episodes:
            return

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            if self.verbose:
                print("Warning: matplotlib not available, skip training curve plot")
            return

        episodes = self.metrics.episodes
        episode_ids = [ep['episode_id'] for ep in episodes]
        rewards = [ep['total_reward'] for ep in episodes]

        # Compute moving average
        moving_avg = []
        for i in range(len(rewards)):
            start_idx = max(0, i - window + 1)
            moving_avg.append(np.mean(rewards[start_idx:i+1]))

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(episode_ids, rewards, alpha=0.3, color='steelblue',
                linewidth=1, label='Episode Reward')
        ax.plot(episode_ids, moving_avg, linewidth=2.5, color='darkblue',
                label=f'Moving Average (window={window})')
        ax.fill_between(episode_ids, rewards, moving_avg, alpha=0.1, color='blue')
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=1)

        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Total Reward', fontsize=12)
        ax.set_title(f'RCRL Training: Episode Reward Progression ({self.scenario_name})',
                     fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=11)
        ax.grid(True, alpha=0.3)

        summary = self.metrics.compute_summary()

        def _fmt(value):
            return "N/A" if value is None else str(value)

        summary_text = (
            f"Episodes: {len(rewards)} | "
            f"Mean: {summary['avg_reward']:.2f} | "
            f"Final 100: {summary['final_100_avg_reward']:.2f}\n"
            f"To 80%: ep={_fmt(summary.get('episodes_to_80_percent'))}, "
            f"steps={_fmt(summary.get('steps_to_80_percent'))}, "
            f"coll={_fmt(summary.get('collisions_before_80_percent'))}, "
            f"near={_fmt(summary.get('near_misses_before_80_percent'))}\n"
            f"To 90%: ep={_fmt(summary.get('episodes_to_90_percent'))}, "
            f"steps={_fmt(summary.get('steps_to_90_percent'))}, "
            f"coll={_fmt(summary.get('collisions_before_90_percent'))}, "
            f"near={_fmt(summary.get('near_misses_before_90_percent'))}"
        )
        ax.text(0.02, 0.98, summary_text, transform=ax.transAxes,
                verticalalignment='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

        plt.tight_layout()
        figure_path = self.output_dir / "training_curve.png"
        plt.savefig(figure_path, dpi=300, bbox_inches='tight')
        plt.close()

        if self.verbose:
            print(f"✓ Training curve saved: {figure_path}")

    def train(
        self,
        num_episodes: int,
        max_steps: int,
        scenario_name: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        """Train RCRL agent.

        Args:
            num_episodes: Number of training episodes
            max_steps: Maximum steps per episode
            scenario_name: Scenario name for training
            seed: Random seed
        """
        if self.verbose:
            print(f"\n{'='*70}")
            print(f" RCRL Training")
            print(f"{'='*70}")
            print(f"  Episodes: {num_episodes}")
            print(f"  Max steps: {max_steps}")
            print(f"  Scenario: {scenario_name or 'default'}")
            print(f"  Constraint mode: {self.planner.config.constraint.mode}")
            print(f"  Action dim: {self.planner.config.get_n_actions()}")
            print(f"{'='*70}\n")

        start_time = time.time()

        for episode in range(1, num_episodes + 1):
            # Run episode
            episode_start = time.time()
            stats = self.run_episode(
                episode_id=episode,
                max_steps=max_steps,
                scenario_name=scenario_name,
                seed=seed + episode if seed else None,
                deterministic=self.eval_mode,
            )
            episode_time = time.time() - episode_start

            # Store statistics
            self.episode_rewards.append(stats['reward'])
            self.episode_lengths.append(stats['steps'])
            self.safety_violations.append(stats['safety_violations'])

            # Compute moving averages
            window = min(100, len(self.episode_rewards))
            avg_reward = np.mean(self.episode_rewards[-window:])
            avg_length = np.mean(self.episode_lengths[-window:])
            avg_violations = np.mean(self.safety_violations[-window:])

            # Log to TensorBoard
            if self.writer:
                self.writer.add_scalar('Train/EpisodeReward', stats['reward'], episode)
                self.writer.add_scalar('Train/EpisodeLength', stats['steps'], episode)
                self.writer.add_scalar('Train/AvgReward', avg_reward, episode)
                self.writer.add_scalar('Train/Collision', int(stats['collision']), episode)
                self.writer.add_scalar('Train/SafetyViolations', stats['safety_violations'], episode)
                self.writer.add_scalar('Train/AvgViolations', avg_violations, episode)

            # Print progress
            if self.verbose:
                collision_str = "[COLLISION]" if stats['collision'] else ""
                violation_str = f"[{stats['safety_violations']} violations]" if stats['safety_violations'] > 0 else ""
                print(f"Episode {episode}/{num_episodes} | "
                      f"Reward: {stats['reward']:.2f} | "
                      f"Avg: {avg_reward:.2f} | "
                      f"Steps: {stats['steps']} | "
                      f"Time: {episode_time:.1f}s {collision_str} {violation_str}")

            # Save checkpoint
            if episode % self.save_interval == 0:
                checkpoint_path = self.output_dir / f"rcrl_episode_{episode}.pt"
                self.planner.save(str(checkpoint_path))
                # 每次保存checkpoint时也画一次reward曲线和轨迹分析图
                self._save_training_curve()
                self.trajectory_visualizer.plot_current_state()
                self.trajectory_visualizer.plot_q_reward_comparison()
                if self.verbose:
                    print(f"  → Saved checkpoint: {checkpoint_path.name}")
                    print(f"  → Updated training curve: {self.output_dir / 'training_curve.png'}")
                    print(f"  → Updated trajectory analysis: {self.output_dir / 'rcrl_trajectory_analysis.png'}")

        # Final summary
        total_time = time.time() - start_time
        if self.verbose:
            print(f"\n{'='*70}")
            print(f" Training Complete")
            print(f"{'='*70}")
            print(f"  Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
            print(f"  Avg reward: {avg_reward:.2f}")
            print(f"  Avg length: {avg_length:.1f}")
            print(f"  Avg safety violations: {avg_violations:.2f}")
            print(f"{'='*70}\n")

        # Save final model
        final_path = self.output_dir / "rcrl_final.pt"
        self.planner.save(str(final_path))
        print(f"✓ Final model saved: {final_path}")

        # Save training curve
        self._save_training_curve()

        # Save trajectory analysis visualizations
        traj_plot_path = self.trajectory_visualizer.plot_current_state()
        q_reward_plot_path = self.trajectory_visualizer.plot_q_reward_comparison()
        summary_path = self.trajectory_visualizer.save_summary()
        if self.verbose:
            print(f"✓ Trajectory analysis saved: {traj_plot_path}")
            print(f"✓ Q-reward comparison saved: {q_reward_plot_path}")
            print(f"✓ Trajectory summary saved: {summary_path}")

        # Save metrics
        metrics_path = self.output_dir / "metrics.json"
        self.metrics.save(str(metrics_path))
        if self.verbose:
            print(f"✓ Metrics saved: {metrics_path}")
            # Print metrics summary
            self.metrics.print_summary()

        # Close writer
        if self.writer:
            self.writer.close()


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="RCRL + CARLA Training Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # CARLA settings
    parser.add_argument("--host", type=str, default="localhost",
                       help="CARLA server host")
    parser.add_argument("--port", type=int, default=2000,
                       help="CARLA server port")
    parser.add_argument("--town", type=str, default="Town03",
                       help="CARLA town/map")
    parser.add_argument("--no-rendering", action="store_true",
                       help="Disable CARLA rendering")

    # Scenario settings
    parser.add_argument("--scenario", type=str, default="s1",
                       help="Scenario name (default: s1)")
    parser.add_argument("--list-scenarios", action="store_true",
                       help="List available scenarios and exit")

    # Training settings
    parser.add_argument("--episodes", type=int, default=1000,
                       help="Number of training episodes")
    parser.add_argument("--max-steps", type=int, default=100,
                       help="Maximum steps per episode")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--eval", action="store_true",
                       help="Evaluation mode (deterministic actions, no training)")

    # RCRL-specific settings
    parser.add_argument("--constraint-mode", type=str, default="soft",
                       choices=["hard", "soft"],
                       help="Safety constraint mode (hard or soft)")
    parser.add_argument("--lr", type=float, default=3e-4,
                       help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99,
                       help="Discount factor")
    parser.add_argument("--batch-size", type=int, default=64,
                       help="Mini-batch size")
    parser.add_argument("--buffer-size", type=int, default=50000,
                       help="Replay buffer size")
    parser.add_argument("--load", type=str, default=None,
                       help="Load trained model checkpoint")

    # Output settings
    parser.add_argument("--output-dir", type=str, default="outputs/rcrl_carla",
                       help="Output directory for checkpoints")
    parser.add_argument("--log-dir", type=str, default="logs/rcrl_carla",
                       help="TensorBoard log directory")
    parser.add_argument("--save-interval", type=int, default=50,
                       help="Save checkpoint every N episodes")
    parser.add_argument("--quiet", action="store_true",
                       help="Suppress verbose output")
    parser.add_argument("--save-reachability", action="store_true",
                       help="Save reachability plots to output_dir/reachability")

    # Use global config
    parser.add_argument("--no-global-config", action="store_true",
                       help="Disable GlobalConfig and use local RCRLPlannerConfig defaults")

    return parser.parse_args()


def main():
    """Main function."""
    args = parse_arguments()

    # Handle --list-scenarios
    if args.list_scenarios:
        print("\nAvailable Scenarios:")
        print("="*60)
        for scenario_name in list_scenarios():
            scenario = get_scenario(scenario_name)
            print(f"\n{scenario_name}:")
            print(f"  Description: {scenario.description}")
            print(f"  Map: {scenario.town}")
            print(f"  Difficulty: {scenario.difficulty}")
        print("\n")
        return

    # Create RCRL config
    if args.no_global_config:
        config = RCRLPlannerConfig()
        config.training.learning_rate = args.lr
        config.training.gamma = args.gamma
        config.training.batch_size = args.batch_size
        config.training.buffer_capacity = args.buffer_size
        print("  Using local RCRLPlannerConfig defaults (no GlobalConfig)")
    else:
        config = RCRLPlannerConfig.from_global_config()
        print("  Using GlobalConfig for lattice parameters")

    # Set constraint mode
    config.constraint.mode = args.constraint_mode

    # Print configuration
    print(f"\n{'='*70}")
    print(f" RCRL + CARLA Training")
    print(f"{'='*70}")
    print(f"\nCode Path Check:")
    print(f"  c2o_drive: {c2o_drive.__file__}")
    print(f"  rcrl.planner: {rcrl_planner_mod.__file__}")
    print(f"  carla.simulator: {carla_sim_mod.__file__}")
    print(f"\nCARLA Configuration:")
    print(f"  Server: {args.host}:{args.port}")
    print(f"  Town: {args.town}")
    print(f"  Scenario: {args.scenario}")
    print(f"  Rendering: {'Disabled' if args.no_rendering else 'Enabled'}")
    print(f"  Env dt: {config.dt}s")
    print(f"\nRCRL Configuration:")
    print(f"  Episodes: {args.episodes}")
    print(f"  Max steps: {args.max_steps}")
    print(f"  Constraint mode: {args.constraint_mode}")
    print(f"  Learning rate: {config.training.learning_rate}")
    print(f"  Gamma: {config.training.gamma}")
    print(f"  Batch size: {config.training.batch_size}")
    print(f"  Buffer size: {config.training.buffer_capacity}")
    print(f"  Lattice horizon: {config.lattice.horizon}")
    print(f"  Lattice dt: {config.lattice.dt}")
    print(f"  Extra low speed: {config.lattice.extra_low_speed}")
    print(f"  Reachability mode: geometric (OBB + Circle)")
    print(f"  Ego expansion margin: {config.reachability.ego_expansion_margin}m")
    print(f"  Vehicle lateral expansion: {config.reachability.vehicle_lateral_expansion}m")
    print(f"  Pedestrian radius expansion: {config.reachability.pedestrian_radius_expansion}m")
    print(f"\nOutput:")
    # Create output directories
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_name = f"{args.scenario}_{timestamp}"
    output_dir = Path(args.output_dir) / run_name
    log_dir = (Path(args.log_dir) / run_name) if TENSORBOARD_AVAILABLE else None
    print(f"  Checkpoints: {output_dir}")
    print(f"  Logs: {log_dir}")
    print(f"{'='*70}\n")

    # Connect to CARLA
    print("Connecting to CARLA server...")
    try:
        env = CarlaEnvironment(
            host=args.host,
            port=args.port,
            town=args.town,
            dt=config.dt,
            max_episode_steps=args.max_steps,
            no_rendering=args.no_rendering,
        )
        print("✓ Successfully connected to CARLA server\n")
    except Exception as e:
        print(f"✗ Failed to connect to CARLA: {e}")
        print(f"\nPlease ensure CARLA server is running:")
        print(f"  cd /path/to/CARLA")
        print(f"  ./CarlaUE4.sh")
        return

    # Create RCRL planner
    print("Creating RCRL planner...")

    # Create planner (use prepared config directly)
    planner = RCRLPlanner(config)

    print(f"✓ Planner created")
    print(f"  Action space: {config.get_n_actions()} discrete actions")
    print(f"  State space: {config.network.state_dim} features")
    print(f"  Lattice: {len(config.lattice.lateral_offsets)} lateral × "
          f"{len(config.lattice.target_speeds)} speeds")
    print(f"  Extra low speed: {config.lattice.extra_low_speed}")
    print(f"  Constraint mode: {config.constraint.mode}\n")

    if args.load:
        print(f"Loading model from: {args.load}")
        planner.load(args.load)
        print("✓ Model loaded successfully\n")
    if args.eval:
        print("=" * 70)
        print("EVALUATION MODE (deterministic actions, no training)")
        print("=" * 70)

    # Create trainer
    trainer = RCRLTrainer(
        planner=planner,
        env=env,
        output_dir=output_dir,
        log_dir=log_dir,
        save_interval=args.save_interval,
        verbose=not args.quiet,
        eval_mode=args.eval,
        save_reachability=args.save_reachability,
        scenario_name=args.scenario,
    )

    # Train
    try:
        trainer.train(
            num_episodes=args.episodes,
            max_steps=args.max_steps,
            scenario_name=args.scenario,
            seed=args.seed,
        )
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        # Save current model
        interrupt_path = output_dir / "rcrl_interrupted.pt"
        planner.save(str(interrupt_path))
        print(f"✓ Model saved: {interrupt_path}")
    finally:
        env.close()
        print("\n✓ Environment closed")


if __name__ == "__main__":
    main()
