"""
RCRL Trajectory Q-Value and Safety Visualizer

Tracks and visualizes:
1. Q-values for each trajectory
2. Safe/unsafe trajectory classification from reachability analysis
3. Selected trajectory and actual rewards
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from typing import List, Dict, Optional, Tuple
import os
from dataclasses import dataclass, field


@dataclass
class TrajectoryStepData:
    """Data for a single step's trajectory analysis."""
    episode_id: int
    step_id: int
    q_values: np.ndarray  # Q-values for all trajectories
    safe_mask: np.ndarray  # Boolean mask: True = safe, False = unsafe
    risks: np.ndarray  # Risk values for all trajectories
    selected_idx: int  # Selected trajectory index
    epsilon: float  # Current epsilon value


@dataclass
class EpisodeData:
    """Data for a complete episode."""
    episode_id: int
    total_reward: float
    selected_trajectory_idx: int
    q_values_at_selection: np.ndarray
    safe_mask_at_selection: np.ndarray
    risks_at_selection: np.ndarray
    collision: bool
    epsilon: float


class RCRLTrajectoryVisualizer:
    """Visualizer for RCRL trajectory Q-values and safety analysis."""

    def __init__(self, output_dir: str, n_trajectories: int):
        """Initialize visualizer.

        Args:
            output_dir: Directory to save plots
            n_trajectories: Number of candidate trajectories
        """
        self.output_dir = output_dir
        self.n_trajectories = n_trajectories

        # History storage
        self.episode_history: List[EpisodeData] = []

        # Per-trajectory statistics across episodes
        self.trajectory_q_history: Dict[int, List[float]] = {i: [] for i in range(n_trajectories)}
        self.trajectory_reward_history: Dict[int, List[float]] = {i: [] for i in range(n_trajectories)}
        self.trajectory_selection_count: Dict[int, int] = {i: 0 for i in range(n_trajectories)}
        self.trajectory_safe_count: Dict[int, int] = {i: 0 for i in range(n_trajectories)}
        self.trajectory_total_count: Dict[int, int] = {i: 0 for i in range(n_trajectories)}

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

    def add_episode(
        self,
        episode_id: int,
        q_values: np.ndarray,
        safe_mask: np.ndarray,
        risks: np.ndarray,
        selected_idx: int,
        total_reward: float,
        collision: bool,
        epsilon: float,
    ):
        """Add episode data.

        Args:
            episode_id: Episode number
            q_values: Q-values for all trajectories
            safe_mask: Boolean mask (True = safe)
            risks: Risk values for all trajectories
            selected_idx: Index of selected trajectory
            total_reward: Total episode reward
            collision: Whether collision occurred
            epsilon: Current epsilon value
        """
        # Ensure arrays have correct size
        n = min(len(q_values), self.n_trajectories)

        episode_data = EpisodeData(
            episode_id=episode_id,
            total_reward=total_reward,
            selected_trajectory_idx=selected_idx,
            q_values_at_selection=q_values[:n].copy() if isinstance(q_values, np.ndarray) else np.array(q_values[:n]),
            safe_mask_at_selection=safe_mask[:n].copy() if isinstance(safe_mask, np.ndarray) else np.array(safe_mask[:n]),
            risks_at_selection=risks[:n].copy() if isinstance(risks, np.ndarray) else np.array(risks[:n]),
            collision=collision,
            epsilon=epsilon,
        )
        self.episode_history.append(episode_data)

        # Update per-trajectory statistics
        for i in range(n):
            self.trajectory_q_history[i].append(float(q_values[i]))
            self.trajectory_total_count[i] += 1
            if safe_mask[i]:
                self.trajectory_safe_count[i] += 1

        # Update selection statistics
        if selected_idx < n:
            self.trajectory_selection_count[selected_idx] += 1
            self.trajectory_reward_history[selected_idx].append(total_reward)

    def plot_current_state(self, save_path: Optional[str] = None):
        """Plot current trajectory analysis state.

        Creates a comprehensive figure showing:
        - Top: Q-values per trajectory with safe/unsafe coloring
        - Middle: Selection frequency and reward distribution
        - Bottom: Q-value evolution over episodes

        Args:
            save_path: Path to save the figure (optional)
        """
        if len(self.episode_history) == 0:
            return

        fig = plt.figure(figsize=(16, 12))

        # Get latest episode data
        latest = self.episode_history[-1]
        n = len(latest.q_values_at_selection)

        # ===== Top Left: Current Q-values per trajectory =====
        ax1 = fig.add_subplot(2, 2, 1)

        traj_indices = np.arange(n)
        q_values = latest.q_values_at_selection
        safe_mask = latest.safe_mask_at_selection

        # Color bars based on safety
        colors = ['green' if safe else 'red' for safe in safe_mask]
        bars = ax1.bar(traj_indices, q_values, color=colors, alpha=0.7, edgecolor='black')

        # Highlight selected trajectory
        selected_idx = latest.selected_trajectory_idx
        if selected_idx < n:
            bars[selected_idx].set_edgecolor('gold')
            bars[selected_idx].set_linewidth(3)
            ax1.axvline(x=selected_idx, color='gold', linestyle='--', linewidth=2, alpha=0.8)

        ax1.set_xlabel('Trajectory Index', fontsize=11)
        ax1.set_ylabel('Q-Value', fontsize=11)
        ax1.set_title(f'Episode {latest.episode_id}: Q-Values per Trajectory\n'
                     f'(Green=Safe, Red=Unsafe, Gold Border=Selected)', fontsize=12)
        ax1.set_xticks(traj_indices)
        ax1.grid(True, alpha=0.3, axis='y')

        # Add risk values as text
        for i, (q, risk) in enumerate(zip(q_values, latest.risks_at_selection)):
            ax1.annotate(f'r={risk:.2f}', (i, q), textcoords="offset points",
                        xytext=(0, 5), ha='center', fontsize=8, color='gray')

        # Add stats text
        safe_count = int(safe_mask.sum())
        stats_text = (f'Safe: {safe_count}/{n} | '
                     f'Selected: {selected_idx} | '
                     f'Reward: {latest.total_reward:.1f} | '
                     f'eps: {latest.epsilon:.3f}')
        ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes,
                verticalalignment='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # ===== Top Right: Selection frequency & average reward =====
        ax2 = fig.add_subplot(2, 2, 2)

        selection_counts = [self.trajectory_selection_count[i] for i in range(n)]
        avg_rewards = []
        for i in range(n):
            if self.trajectory_reward_history[i]:
                avg_rewards.append(np.mean(self.trajectory_reward_history[i]))
            else:
                avg_rewards.append(0)

        # Dual y-axis
        ax2_twin = ax2.twinx()

        bars1 = ax2.bar(traj_indices - 0.2, selection_counts, 0.4,
                       label='Selection Count', color='steelblue', alpha=0.7)
        bars2 = ax2_twin.bar(traj_indices + 0.2, avg_rewards, 0.4,
                            label='Avg Reward', color='coral', alpha=0.7)

        ax2.set_xlabel('Trajectory Index', fontsize=11)
        ax2.set_ylabel('Selection Count', fontsize=11, color='steelblue')
        ax2_twin.set_ylabel('Average Reward', fontsize=11, color='coral')
        ax2.set_title('Trajectory Selection Statistics', fontsize=12)
        ax2.set_xticks(traj_indices)
        ax2.tick_params(axis='y', labelcolor='steelblue')
        ax2_twin.tick_params(axis='y', labelcolor='coral')

        # Combined legend
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

        # ===== Bottom Left: Q-value evolution for each trajectory =====
        ax3 = fig.add_subplot(2, 2, 3)

        episodes = list(range(len(self.episode_history)))
        cmap = plt.cm.get_cmap('tab10', n)

        for i in range(n):
            if self.trajectory_q_history[i]:
                q_hist = self.trajectory_q_history[i]
                # Compute safety ratio for this trajectory
                safety_ratio = (self.trajectory_safe_count[i] /
                               max(1, self.trajectory_total_count[i]))
                linestyle = '-' if safety_ratio > 0.5 else '--'
                ax3.plot(episodes[:len(q_hist)], q_hist,
                        color=cmap(i), alpha=0.7, linewidth=1.5,
                        linestyle=linestyle, label=f'Traj {i}')

        ax3.set_xlabel('Episode', fontsize=11)
        ax3.set_ylabel('Q-Value', fontsize=11)
        ax3.set_title('Q-Value Evolution per Trajectory\n(Solid=Mostly Safe, Dashed=Mostly Unsafe)',
                     fontsize=12)
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=8, ncol=1)

        # ===== Bottom Right: Safety ratio heatmap over time =====
        ax4 = fig.add_subplot(2, 2, 4)

        # Create safety ratio matrix (episodes x trajectories)
        window_size = min(20, len(self.episode_history))
        if len(self.episode_history) >= window_size:
            n_windows = len(self.episode_history) // window_size
            safety_matrix = np.zeros((n_windows, n))

            for w in range(n_windows):
                start_idx = w * window_size
                end_idx = start_idx + window_size
                for i in range(n):
                    safe_in_window = sum(
                        1 for ep in self.episode_history[start_idx:end_idx]
                        if i < len(ep.safe_mask_at_selection) and ep.safe_mask_at_selection[i]
                    )
                    safety_matrix[w, i] = safe_in_window / window_size

            im = ax4.imshow(safety_matrix.T, aspect='auto', cmap='RdYlGn',
                           vmin=0, vmax=1)
            ax4.set_xlabel(f'Episode Window (size={window_size})', fontsize=11)
            ax4.set_ylabel('Trajectory Index', fontsize=11)
            ax4.set_title('Safety Ratio Over Time\n(Green=Safe, Red=Unsafe)', fontsize=12)
            ax4.set_yticks(range(n))
            plt.colorbar(im, ax=ax4, label='Safety Ratio')
        else:
            ax4.text(0.5, 0.5, f'Need {window_size} episodes\nfor safety heatmap',
                    ha='center', va='center', transform=ax4.transAxes, fontsize=12)
            ax4.set_title('Safety Ratio Over Time', fontsize=12)

        plt.tight_layout()

        if save_path is None:
            save_path = os.path.join(self.output_dir, 'rcrl_trajectory_analysis.png')

        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        return save_path

    def plot_q_reward_comparison(self, save_path: Optional[str] = None):
        """Plot Q-value vs actual reward comparison.

        Shows how well Q-values predict actual rewards.

        Args:
            save_path: Path to save the figure
        """
        if len(self.episode_history) < 5:
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # ===== Left: Q-value of selected trajectory vs actual reward =====
        ax1 = axes[0]

        selected_q_values = []
        rewards = []
        collisions = []

        for ep in self.episode_history:
            idx = ep.selected_trajectory_idx
            if idx < len(ep.q_values_at_selection):
                selected_q_values.append(ep.q_values_at_selection[idx])
                rewards.append(ep.total_reward)
                collisions.append(ep.collision)

        colors = ['red' if c else 'green' for c in collisions]
        ax1.scatter(selected_q_values, rewards, c=colors, alpha=0.6, s=50)

        # Add trend line
        if len(selected_q_values) > 2:
            z = np.polyfit(selected_q_values, rewards, 1)
            p = np.poly1d(z)
            x_line = np.linspace(min(selected_q_values), max(selected_q_values), 100)
            ax1.plot(x_line, p(x_line), 'b--', linewidth=2, alpha=0.7, label='Trend')

            # Correlation coefficient
            corr = np.corrcoef(selected_q_values, rewards)[0, 1]
            ax1.text(0.02, 0.98, f'Correlation: {corr:.3f}',
                    transform=ax1.transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        ax1.set_xlabel('Q-Value of Selected Trajectory', fontsize=11)
        ax1.set_ylabel('Actual Episode Reward', fontsize=11)
        ax1.set_title('Q-Value vs Actual Reward\n(Green=Success, Red=Collision)', fontsize=12)
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # ===== Right: Average reward per trajectory vs average Q-value =====
        ax2 = axes[1]

        n = self.n_trajectories
        avg_q_per_traj = []
        avg_reward_per_traj = []
        selection_counts = []

        for i in range(n):
            if self.trajectory_q_history[i]:
                avg_q_per_traj.append(np.mean(self.trajectory_q_history[i]))
            else:
                avg_q_per_traj.append(0)

            if self.trajectory_reward_history[i]:
                avg_reward_per_traj.append(np.mean(self.trajectory_reward_history[i]))
            else:
                avg_reward_per_traj.append(np.nan)

            selection_counts.append(self.trajectory_selection_count[i])

        # Size based on selection count
        sizes = [max(30, min(300, c * 5)) for c in selection_counts]

        # Color based on safety ratio
        safety_ratios = [self.trajectory_safe_count[i] / max(1, self.trajectory_total_count[i])
                        for i in range(n)]

        scatter = ax2.scatter(avg_q_per_traj, avg_reward_per_traj,
                             s=sizes, c=safety_ratios, cmap='RdYlGn',
                             alpha=0.7, edgecolors='black', vmin=0, vmax=1)

        # Add trajectory labels
        for i, (q, r) in enumerate(zip(avg_q_per_traj, avg_reward_per_traj)):
            if not np.isnan(r):
                ax2.annotate(str(i), (q, r), fontsize=8, ha='center', va='center')

        plt.colorbar(scatter, ax=ax2, label='Safety Ratio')

        ax2.set_xlabel('Average Q-Value', fontsize=11)
        ax2.set_ylabel('Average Reward (when selected)', fontsize=11)
        ax2.set_title('Per-Trajectory: Avg Q vs Avg Reward\n(Size=Selection Count, Color=Safety Ratio)',
                     fontsize=12)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path is None:
            save_path = os.path.join(self.output_dir, 'rcrl_q_reward_comparison.png')

        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

        return save_path

    def save_summary(self, save_path: Optional[str] = None):
        """Save text summary of trajectory statistics.

        Args:
            save_path: Path to save summary
        """
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'rcrl_trajectory_summary.txt')

        with open(save_path, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("RCRL Trajectory Analysis Summary\n")
            f.write("=" * 70 + "\n\n")

            f.write(f"Total Episodes: {len(self.episode_history)}\n")
            f.write(f"Number of Trajectories: {self.n_trajectories}\n\n")

            f.write("-" * 70 + "\n")
            f.write("Per-Trajectory Statistics:\n")
            f.write("-" * 70 + "\n")
            f.write(f"{'Traj':<6} {'Selected':<10} {'Avg Q':<12} {'Avg Reward':<12} {'Safety %':<10}\n")
            f.write("-" * 70 + "\n")

            for i in range(self.n_trajectories):
                sel_count = self.trajectory_selection_count[i]
                avg_q = np.mean(self.trajectory_q_history[i]) if self.trajectory_q_history[i] else 0
                avg_r = np.mean(self.trajectory_reward_history[i]) if self.trajectory_reward_history[i] else float('nan')
                safety = (self.trajectory_safe_count[i] / max(1, self.trajectory_total_count[i])) * 100

                avg_r_str = f"{avg_r:.2f}" if not np.isnan(avg_r) else "N/A"
                f.write(f"{i:<6} {sel_count:<10} {avg_q:<12.2f} {avg_r_str:<12} {safety:<10.1f}%\n")

            f.write("\n" + "=" * 70 + "\n")

        return save_path


# Convenience function for integration
def create_trajectory_visualizer(output_dir: str, n_trajectories: int) -> RCRLTrajectoryVisualizer:
    """Create a trajectory visualizer instance.

    Args:
        output_dir: Output directory
        n_trajectories: Number of candidate trajectories

    Returns:
        RCRLTrajectoryVisualizer instance
    """
    return RCRLTrajectoryVisualizer(output_dir, n_trajectories)


def plot_reachability_and_trajectories(
    output_path: str,
    candidate_trajectories: List,
    ego_reachable_sets: List[Dict],
    agent_reachable_sets: Dict[str, Dict],
    risks: np.ndarray,
    q_values: np.ndarray,
    selected_idx: int,
    ego_state,
    agents: List,
    episode_id: int,
    epsilon: float,
    constraint_mode: str = "hard",
):
    """Plot spatial visualization of reachable sets, trajectories, and safety analysis.

    This creates a comprehensive spatial plot showing:
    - All candidate trajectories from lattice planner (color-coded by safety)
    - Ego reachable sets (OBB) for each trajectory
    - Agent reachable sets (OBB/Circle)
    - Q-values annotated on each trajectory
    - Selected trajectory highlighted

    Args:
        output_path: Path to save the figure
        candidate_trajectories: List of candidate trajectories from lattice planner
        ego_reachable_sets: List of ego reachable sets (one dict per trajectory)
        agent_reachable_sets: Dict of agent reachable sets
        risks: Risk values for each trajectory
        q_values: Q-values for each trajectory
        selected_idx: Index of selected trajectory
        ego_state: Current ego state
        agents: List of agent states
        episode_id: Current episode ID
        epsilon: Current epsilon value
        constraint_mode: "hard" or "soft"
    """
    from matplotlib.patches import Polygon, Circle, FancyArrowPatch
    from matplotlib.collections import PatchCollection
    import matplotlib.cm as cm

    fig, axes = plt.subplots(1, 2, figsize=(18, 9))

    # ===== Left plot: Spatial view with trajectories and reachable sets =====
    ax1 = axes[0]

    n_traj = len(candidate_trajectories)
    safe_mask = risks < 1.0

    # Color map for trajectories based on Q-value
    q_min, q_max = q_values.min(), q_values.max()
    if q_max - q_min < 1e-6:
        q_normalized = np.zeros_like(q_values)
    else:
        q_normalized = (q_values - q_min) / (q_max - q_min)

    # Plot all candidate trajectories
    for traj_idx, traj in enumerate(candidate_trajectories):
        waypoints = np.array(traj.waypoints)
        if len(waypoints) < 2:
            continue

        is_safe = safe_mask[traj_idx]
        is_selected = (traj_idx == selected_idx)

        # Line style based on safety
        if is_selected:
            color = 'gold'
            linewidth = 4
            alpha = 1.0
            zorder = 100
        elif is_safe:
            color = 'green'
            linewidth = 2
            alpha = 0.7
            zorder = 50
        else:
            color = 'red'
            linewidth = 1.5
            alpha = 0.5
            zorder = 30

        ax1.plot(waypoints[:, 0], waypoints[:, 1],
                color=color, linewidth=linewidth, alpha=alpha, zorder=zorder)

        # Add trajectory index and Q-value label at midpoint
        mid_idx = len(waypoints) // 2
        mid_x, mid_y = waypoints[mid_idx]
        q_val = q_values[traj_idx]
        risk_val = risks[traj_idx]

        label_text = f"T{traj_idx}\nQ={q_val:.1f}\nr={risk_val:.2f}"
        bbox_color = 'lightgreen' if is_safe else 'lightcoral'
        if is_selected:
            bbox_color = 'gold'

        ax1.annotate(label_text, (mid_x, mid_y),
                    fontsize=7, ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor=bbox_color, alpha=0.8),
                    zorder=zorder + 1)

        # Mark start and end of trajectory
        ax1.scatter(waypoints[0, 0], waypoints[0, 1], s=20, color=color, marker='o', zorder=zorder)
        ax1.scatter(waypoints[-1, 0], waypoints[-1, 1], s=30, color=color, marker='s', zorder=zorder)

    # Plot ego reachable sets for ALL trajectories (to compare safe vs unsafe)
    ego_reach_count = 0
    for traj_idx in range(len(ego_reachable_sets)):
        is_selected = (traj_idx == selected_idx)
        is_safe = safe_mask[traj_idx] if traj_idx < len(safe_mask) else True

        # Color and style based on selection and safety
        if is_selected:
            facecolor = 'gold'
            edgecolor = 'orange'
            alpha = 0.35
            linewidth = 1.5
            zorder = 25
        elif not is_safe:
            facecolor = 'red'
            edgecolor = 'darkred'
            alpha = 0.15
            linewidth = 0.5
            zorder = 18
        else:
            facecolor = 'green'
            edgecolor = 'darkgreen'
            alpha = 0.1
            linewidth = 0.3
            zorder = 15

        for timestep, geo_set in ego_reachable_sets[traj_idx].items():
            try:
                if geo_set.shape_type == "obb":
                    corners = geo_set.get_obb_corners()
                    poly = Polygon(corners, fill=True, facecolor=facecolor, edgecolor=edgecolor,
                                  alpha=alpha, linewidth=linewidth, zorder=zorder)
                    ax1.add_patch(poly)
                    ego_reach_count += 1
                elif geo_set.shape_type == "circle":
                    circle = Circle(geo_set.center, geo_set.radius,
                                   fill=True, facecolor=facecolor, edgecolor=edgecolor,
                                   alpha=alpha, linewidth=linewidth, zorder=zorder)
                    ax1.add_patch(circle)
                    ego_reach_count += 1
                elif geo_set.shape_type == "sector":
                    sector_points = geo_set.get_sector_polygon(num_points=12)
                    poly = Polygon(sector_points, fill=True, facecolor=facecolor, edgecolor=edgecolor,
                                  alpha=alpha, linewidth=linewidth, zorder=zorder)
                    ax1.add_patch(poly)
                    ego_reach_count += 1
            except Exception as e:
                print(f"[Viz] Error drawing ego reach traj={traj_idx} t={timestep}: {e}")

    # Plot agent reachable sets (use consistent light blue color)
    agent_reach_count = 0
    for agent_idx, (agent_id, agent_sets) in enumerate(agent_reachable_sets.items()):
        for timestep, geo_set in agent_sets.items():
            try:
                if geo_set.shape_type == "obb":
                    corners = geo_set.get_obb_corners()
                    poly = Polygon(corners, fill=True, facecolor='lightblue', edgecolor='blue',
                                  alpha=0.25, linewidth=0.8, zorder=10)
                    ax1.add_patch(poly)
                    agent_reach_count += 1
                elif geo_set.shape_type == "circle":
                    circle = Circle(geo_set.center, geo_set.radius,
                                   fill=True, facecolor='lightblue', edgecolor='blue',
                                   alpha=0.25, linewidth=0.8, zorder=10)
                    ax1.add_patch(circle)
                    agent_reach_count += 1
                elif geo_set.shape_type == "sector":
                    # Draw sector as polygon (fan shape for vehicles)
                    sector_points = geo_set.get_sector_polygon(num_points=16)
                    poly = Polygon(sector_points, fill=True, facecolor='lightblue', edgecolor='blue',
                                  alpha=0.25, linewidth=0.8, zorder=10)
                    ax1.add_patch(poly)
                    agent_reach_count += 1
            except Exception as e:
                print(f"[Viz] Error drawing agent {agent_id} reach t={timestep}: {e}")

    # Debug: print reachable set counts
    print(f"[Viz] Drawn {ego_reach_count} ego reach sets, {agent_reach_count} agent reach sets")

    # Plot current ego position
    ego_x, ego_y = ego_state.position_m
    ax1.scatter([ego_x], [ego_y], s=150, color='red', marker='*', zorder=200, label='Ego')

    # Plot ego heading arrow
    heading = ego_state.yaw_rad
    arrow_len = 3.0
    ax1.annotate('', xy=(ego_x + arrow_len * np.cos(heading), ego_y + arrow_len * np.sin(heading)),
                xytext=(ego_x, ego_y),
                arrowprops=dict(arrowstyle='->', color='red', lw=2),
                zorder=200)

    # Plot agent positions
    for agent in agents:
        ax1.scatter([agent.position_m[0]], [agent.position_m[1]],
                   s=80, color='blue', marker='o', zorder=150, edgecolors='black')
        # Agent heading arrow
        if hasattr(agent, 'yaw_rad'):
            agent_heading = agent.yaw_rad
            ax1.annotate('', xy=(agent.position_m[0] + 2.0 * np.cos(agent_heading),
                                agent.position_m[1] + 2.0 * np.sin(agent_heading)),
                        xytext=(agent.position_m[0], agent.position_m[1]),
                        arrowprops=dict(arrowstyle='->', color='blue', lw=1.5),
                        zorder=150)

    # Auto-scale view
    all_x, all_y = [ego_x], [ego_y]
    for traj in candidate_trajectories:
        for wp in traj.waypoints:
            all_x.append(wp[0])
            all_y.append(wp[1])
    for agent in agents:
        all_x.append(agent.position_m[0])
        all_y.append(agent.position_m[1])

    x_min, x_max = min(all_x) - 5, max(all_x) + 5
    y_min, y_max = min(all_y) - 5, max(all_y) + 5

    # Make aspect ratio equal
    x_range = x_max - x_min
    y_range = y_max - y_min
    max_range = max(x_range, y_range)
    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2

    ax1.set_xlim(x_center - max_range / 2, x_center + max_range / 2)
    ax1.set_ylim(y_center - max_range / 2, y_center + max_range / 2)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlabel('X (m)', fontsize=11)
    ax1.set_ylabel('Y (m)', fontsize=11)
    ax1.set_title(f'Episode {episode_id}: Trajectories & Reachable Sets\n'
                 f'(Green=Safe, Red=Unsafe, Gold=Selected)', fontsize=12)

    # Legend
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    legend_elements = [
        Line2D([0], [0], color='green', linewidth=2, label='Safe Trajectory'),
        Line2D([0], [0], color='red', linewidth=2, label='Unsafe Trajectory'),
        Line2D([0], [0], color='gold', linewidth=4, label='Selected Trajectory'),
        Patch(facecolor='gold', edgecolor='orange', alpha=0.35, label='Selected Reach Set'),
        Patch(facecolor='green', edgecolor='darkgreen', alpha=0.15, label='Safe Reach Set'),
        Patch(facecolor='red', edgecolor='darkred', alpha=0.15, label='Unsafe Reach Set'),
        Patch(facecolor='lightblue', edgecolor='blue', alpha=0.2, label='Agent Reach Set'),
        Line2D([0], [0], marker='*', color='red', markersize=12, linestyle='None', label='Ego'),
        Line2D([0], [0], marker='o', color='blue', markersize=8, linestyle='None', label='Agent'),
    ]
    ax1.legend(handles=legend_elements, loc='upper right', fontsize=8)

    # ===== Right plot: Q-value bar chart with risk overlay =====
    ax2 = axes[1]

    traj_indices = np.arange(n_traj)
    bar_colors = ['green' if safe else 'red' for safe in safe_mask]

    # Plot Q-values as bars
    bars = ax2.bar(traj_indices, q_values, color=bar_colors, alpha=0.7, edgecolor='black', label='Q-value')

    # Highlight selected
    if 0 <= selected_idx < n_traj:
        bars[selected_idx].set_edgecolor('gold')
        bars[selected_idx].set_linewidth(3)

    ax2.set_xlabel('Trajectory Index', fontsize=11)
    ax2.set_ylabel('Q-Value', fontsize=11, color='black')
    ax2.set_xticks(traj_indices)
    ax2.tick_params(axis='y', labelcolor='black')

    # Secondary y-axis for risk
    ax2_twin = ax2.twinx()
    ax2_twin.plot(traj_indices, risks, 'ko-', linewidth=2, markersize=6, label='Risk')
    ax2_twin.axhline(y=1.0, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Risk=1.0 (unsafe)')
    ax2_twin.set_ylabel('Risk', fontsize=11, color='gray')
    ax2_twin.tick_params(axis='y', labelcolor='gray')
    ax2_twin.set_ylim(0, max(2.0, risks.max() * 1.2))

    ax2.set_title(f'Q-Values and Risk per Trajectory\n'
                 f'Mode={constraint_mode}, eps={epsilon:.3f}, Selected={selected_idx}', fontsize=12)
    ax2.grid(True, alpha=0.3, axis='y')

    # Combined legend
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=9)

    # Stats text box
    safe_count = int(safe_mask.sum())
    selected_q = q_values[selected_idx] if 0 <= selected_idx < n_traj else 0
    selected_risk = risks[selected_idx] if 0 <= selected_idx < n_traj else 0
    stats_text = (f'Safe trajectories: {safe_count}/{n_traj}\n'
                 f'Selected: T{selected_idx}\n'
                 f'Q[{selected_idx}]={selected_q:.2f}\n'
                 f'Risk[{selected_idx}]={selected_risk:.3f}')
    ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes,
            verticalalignment='top', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return output_path
