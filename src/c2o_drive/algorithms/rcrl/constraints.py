"""Geometric constraint enforcement module for RCRL algorithm.

This module applies safety constraints (hard or soft) to candidate trajectories
based on geometric reachability set collision analysis.

Supports collision detection between:
- OBB vs OBB (Separating Axis Theorem)
- Circle vs Circle (distance check)
- Circle vs OBB (closest point)
"""

from typing import Dict, List, Optional, Union, Tuple
import torch
import numpy as np
import math

from c2o_drive.algorithms.rcrl.config import ConstraintConfig
from c2o_drive.algorithms.rcrl.reachability_geometric import GeometricReachableSet
from c2o_drive.utils.collision import VehicleShape, ShapeBasedCollisionDetector


class GeometricConstraintEnforcer:
    """Enforces safety constraints using geometric collision detection.

    Supports two modes:
    - Hard constraints: Filter out all unsafe trajectories
    - Soft constraints: Apply safety penalties to Q-values

    Collision detection supports:
    - OBB vs OBB: Uses Separating Axis Theorem (SAT)
    - Circle vs Circle: Distance check
    - Circle vs OBB: Closest point distance
    """

    def __init__(self, config: ConstraintConfig):
        """Initialize geometric constraint enforcer.

        Args:
            config: Constraint configuration
        """
        self.config = config
        self.obb_detector = ShapeBasedCollisionDetector()

    def apply_constraints(
        self,
        ego_reachable_sets: List[Dict[int, GeometricReachableSet]],
        agent_reachable_sets: Dict[str, Dict[int, GeometricReachableSet]],
        q_values: Optional[torch.Tensor] = None,
    ) -> Union[List[int], torch.Tensor]:
        """Apply safety constraints to trajectories.

        Args:
            ego_reachable_sets: List of ego reachable sets (one per trajectory)
            agent_reachable_sets: Agent reachable sets {agent_id: {timestep: GeometricReachableSet}}
            q_values: Optional Q-values tensor [n_trajectories]

        Returns:
            If hard mode: List of safe trajectory indices
            If soft mode: Adjusted Q-values tensor
        """
        n_trajectories = len(ego_reachable_sets)

        if self.config.mode == "hard":
            return self._apply_hard_constraints(
                ego_reachable_sets, agent_reachable_sets, n_trajectories
            )
        else:  # soft mode
            if q_values is None:
                raise ValueError("Q-values required for soft constraint mode")
            return self._apply_soft_constraints(
                ego_reachable_sets, agent_reachable_sets, q_values
            )

    def _apply_hard_constraints(
        self,
        ego_reachable_sets: List[Dict[int, GeometricReachableSet]],
        agent_reachable_sets: Dict[str, Dict[int, GeometricReachableSet]],
        n_trajectories: int,
    ) -> List[int]:
        """Apply hard constraints (filter unsafe trajectories).

        Args:
            ego_reachable_sets: Ego reachable sets per trajectory
            agent_reachable_sets: Agent reachable sets
            n_trajectories: Total number of trajectories

        Returns:
            List of safe trajectory indices
        """
        safe_indices = []

        for traj_idx in range(n_trajectories):
            if self._is_trajectory_safe(
                ego_reachable_sets[traj_idx], agent_reachable_sets
            ):
                safe_indices.append(traj_idx)

        return safe_indices

    def _apply_soft_constraints(
        self,
        ego_reachable_sets: List[Dict[int, GeometricReachableSet]],
        agent_reachable_sets: Dict[str, Dict[int, GeometricReachableSet]],
        q_values: torch.Tensor,
    ) -> torch.Tensor:
        """Apply soft constraints (penalize Q-values for unsafe trajectories).

        Args:
            ego_reachable_sets: Ego reachable sets per trajectory
            agent_reachable_sets: Agent reachable sets
            q_values: Original Q-values [n_trajectories]

        Returns:
            Adjusted Q-values [n_trajectories]
        """
        n_trajectories = len(ego_reachable_sets)
        penalties = torch.zeros(n_trajectories, dtype=q_values.dtype, device=q_values.device)

        for traj_idx in range(n_trajectories):
            risk_score = self._compute_trajectory_risk(
                ego_reachable_sets[traj_idx], agent_reachable_sets
            )
            penalties[traj_idx] = risk_score * self.config.soft_penalty_weight

        # Adjust Q-values: Q_new = Q_original - penalty
        adjusted_q_values = q_values - penalties

        return adjusted_q_values

    def _is_trajectory_safe(
        self,
        ego_reachable_set: Dict[int, GeometricReachableSet],
        agent_reachable_sets: Dict[str, Dict[int, GeometricReachableSet]],
    ) -> bool:
        """Check if a trajectory is safe (no collision risk).

        Args:
            ego_reachable_set: Ego reachable set {timestep: GeometricReachableSet}
            agent_reachable_sets: All agent reachable sets

        Returns:
            True if trajectory is safe, False otherwise
        """
        for timestep, ego_set in ego_reachable_set.items():
            for agent_id, agent_timesteps in agent_reachable_sets.items():
                if timestep in agent_timesteps:
                    agent_set = agent_timesteps[timestep]

                    # Check for geometric collision
                    if self.check_collision(ego_set, agent_set):
                        return False

        return True

    def _compute_trajectory_risk(
        self,
        ego_reachable_set: Dict[int, GeometricReachableSet],
        agent_reachable_sets: Dict[str, Dict[int, GeometricReachableSet]],
    ) -> float:
        """Compute risk score for a trajectory.

        Risk is computed based on collision overlap and proximity.
        CRITICAL: Actual collision (check_collision=True) returns risk=1.0 WITHOUT time weight.
        Time weight only applies to proximity-based risk (near-miss scenarios).

        Args:
            ego_reachable_set: Ego reachable set {timestep: GeometricReachableSet}
            agent_reachable_sets: All agent reachable sets

        Returns:
            Risk score: 1.0 = collision (unsafe), < 1.0 = safe or near-miss
        """
        max_risk = 0.0

        for timestep, ego_set in ego_reachable_set.items():
            for agent_id, agent_timesteps in agent_reachable_sets.items():
                if timestep in agent_timesteps:
                    agent_set = agent_timesteps[timestep]

                    # First check for actual collision
                    if self.check_collision(ego_set, agent_set):
                        # Collision detected - return 1.0 immediately
                        # NO time weight applied to actual collisions
                        return 1.0

                    # No collision - compute proximity-based risk
                    overlap_risk = self._compute_overlap_risk(ego_set, agent_set)

                    # Temporal discount only for proximity risk (< 1.0)
                    # Earlier near-misses are more critical
                    if overlap_risk > 0:
                        time_weight = 1.0 / (1.0 + 0.1 * timestep)
                        weighted_risk = overlap_risk * time_weight
                        max_risk = max(max_risk, weighted_risk)

        return max_risk

    def compute_risks(
        self,
        ego_reachable_sets: List[Dict[int, GeometricReachableSet]],
        agent_reachable_sets: Dict[str, Dict[int, GeometricReachableSet]],
    ) -> List[float]:
        """Compute risk score for each trajectory (helper for debugging).

        Args:
            ego_reachable_sets: Ego reachable sets per trajectory
            agent_reachable_sets: Agent reachable sets

        Returns:
            List of risk scores, one per trajectory
        """
        return [
            self._compute_trajectory_risk(ego_set, agent_reachable_sets)
            for ego_set in ego_reachable_sets
        ]

    def check_collision(
        self,
        set1: GeometricReachableSet,
        set2: GeometricReachableSet,
    ) -> bool:
        """Unified collision detection entry point.

        Supports: OBB, Sector (fan), Circle

        Args:
            set1: First geometric reachable set
            set2: Second geometric reachable set

        Returns:
            True if collision detected, False otherwise
        """
        types = (set1.shape_type, set2.shape_type)

        # OBB vs OBB
        if types == ("obb", "obb"):
            return self._check_obb_obb(set1, set2)

        # Circle vs Circle
        elif types == ("circle", "circle"):
            return self._check_circle_circle(set1, set2)

        # Circle vs OBB
        elif "circle" in types and "obb" in types:
            if set1.shape_type == "circle":
                return self._check_circle_obb(set1, set2)
            else:
                return self._check_circle_obb(set2, set1)

        # Sector vs OBB (ego OBB vs agent sector)
        elif "sector" in types and "obb" in types:
            if set1.shape_type == "sector":
                return self._check_sector_obb(set1, set2)
            else:
                return self._check_sector_obb(set2, set1)

        # Sector vs Circle
        elif "sector" in types and "circle" in types:
            if set1.shape_type == "sector":
                return self._check_sector_circle(set1, set2)
            else:
                return self._check_sector_circle(set2, set1)

        # Sector vs Sector
        elif types == ("sector", "sector"):
            return self._check_sector_sector(set1, set2)

        else:
            # Unknown combination, assume collision for safety
            return True

    def _check_obb_obb(
        self,
        set1: GeometricReachableSet,
        set2: GeometricReachableSet,
    ) -> bool:
        """Check collision between two OBBs using SAT.

        Args:
            set1: First OBB reachable set
            set2: Second OBB reachable set

        Returns:
            True if collision detected, False otherwise
        """
        # Convert to VehicleShape for existing SAT implementation
        shape1 = VehicleShape(
            center=set1.center,
            length=set1.length,
            width=set1.width,
            heading=set1.heading,
        )
        shape2 = VehicleShape(
            center=set2.center,
            length=set2.length,
            width=set2.width,
            heading=set2.heading,
        )

        return self.obb_detector._check_obb_collision(shape1, shape2)

    def _check_circle_circle(
        self,
        set1: GeometricReachableSet,
        set2: GeometricReachableSet,
    ) -> bool:
        """Check collision between two circles.

        Args:
            set1: First circle reachable set
            set2: Second circle reachable set

        Returns:
            True if collision detected, False otherwise
        """
        dx = set1.center[0] - set2.center[0]
        dy = set1.center[1] - set2.center[1]
        distance = math.sqrt(dx**2 + dy**2)

        return distance < (set1.radius + set2.radius)

    def _check_circle_obb(
        self,
        circle: GeometricReachableSet,
        obb: GeometricReachableSet,
    ) -> bool:
        """Check collision between a circle and an OBB.

        Algorithm:
        1. Transform circle center to OBB local coordinate system
        2. Find closest point on OBB to circle center
        3. Check if distance < circle radius

        Args:
            circle: Circle reachable set
            obb: OBB reachable set

        Returns:
            True if collision detected, False otherwise
        """
        # Transform circle center to OBB local frame
        dx = circle.center[0] - obb.center[0]
        dy = circle.center[1] - obb.center[1]

        cos_h = math.cos(-obb.heading)  # Negative to inverse rotation
        sin_h = math.sin(-obb.heading)

        # Circle center in OBB local frame
        local_x = cos_h * dx - sin_h * dy
        local_y = sin_h * dx + cos_h * dy

        # Find closest point on OBB (axis-aligned in local frame)
        half_length = obb.length / 2
        half_width = obb.width / 2

        closest_x = max(-half_length, min(local_x, half_length))
        closest_y = max(-half_width, min(local_y, half_width))

        # Distance from circle center to closest point
        dist_x = local_x - closest_x
        dist_y = local_y - closest_y
        distance = math.sqrt(dist_x**2 + dist_y**2)

        return distance < circle.radius

    def _check_sector_obb(
        self,
        sector: GeometricReachableSet,
        obb: GeometricReachableSet,
    ) -> bool:
        """Check collision between a sector (fan) and an OBB.

        Uses polygon approximation of sector for SAT collision detection.

        Args:
            sector: Sector reachable set
            obb: OBB reachable set

        Returns:
            True if collision detected, False otherwise
        """
        # Get polygon approximation of sector
        sector_polygon = sector.get_sector_polygon(num_points=12)
        obb_corners = obb.get_obb_corners()

        # Use SAT for polygon-polygon collision
        return self._check_polygon_collision(sector_polygon, obb_corners)

    def _check_sector_circle(
        self,
        sector: GeometricReachableSet,
        circle: GeometricReachableSet,
    ) -> bool:
        """Check collision between a sector and a circle.

        Args:
            sector: Sector reachable set
            circle: Circle reachable set

        Returns:
            True if collision detected, False otherwise
        """
        # Transform circle center to sector local frame
        dx = circle.center[0] - sector.center[0]
        dy = circle.center[1] - sector.center[1]

        cos_h = math.cos(-sector.heading)
        sin_h = math.sin(-sector.heading)

        local_x = cos_h * dx - sin_h * dy
        local_y = sin_h * dx + cos_h * dy

        # Distance from sector origin to circle center
        dist = math.sqrt(local_x**2 + local_y**2)
        angle = math.atan2(local_y, local_x)

        # Check if circle center is within sector angular range
        in_angle = abs(angle) <= sector.half_angle

        # Check radial range (considering circle radius)
        in_radial = (dist - circle.radius <= sector.outer_radius and
                     dist + circle.radius >= sector.inner_radius)

        if in_angle and in_radial:
            return True

        # Check if circle intersects sector edges
        # Left edge
        left_angle = sector.half_angle
        left_edge_end_x = sector.outer_radius * math.cos(left_angle)
        left_edge_end_y = sector.outer_radius * math.sin(left_angle)
        if self._point_to_segment_distance(
            local_x, local_y, 0, 0, left_edge_end_x, left_edge_end_y
        ) < circle.radius:
            return True

        # Right edge
        right_angle = -sector.half_angle
        right_edge_end_x = sector.outer_radius * math.cos(right_angle)
        right_edge_end_y = sector.outer_radius * math.sin(right_angle)
        if self._point_to_segment_distance(
            local_x, local_y, 0, 0, right_edge_end_x, right_edge_end_y
        ) < circle.radius:
            return True

        return False

    def _check_sector_sector(
        self,
        sector1: GeometricReachableSet,
        sector2: GeometricReachableSet,
    ) -> bool:
        """Check collision between two sectors.

        Uses polygon approximation for both.

        Args:
            sector1: First sector
            sector2: Second sector

        Returns:
            True if collision detected, False otherwise
        """
        poly1 = sector1.get_sector_polygon(num_points=12)
        poly2 = sector2.get_sector_polygon(num_points=12)
        return self._check_polygon_collision(poly1, poly2)

    def _check_polygon_collision(
        self,
        poly1: List[Tuple[float, float]],
        poly2: List[Tuple[float, float]],
    ) -> bool:
        """Check collision between two convex polygons using SAT.

        Args:
            poly1: First polygon vertices
            poly2: Second polygon vertices

        Returns:
            True if collision detected, False otherwise
        """
        # Get all edge normals (potential separating axes)
        axes = []

        for poly in [poly1, poly2]:
            for i in range(len(poly)):
                p1 = np.array(poly[i])
                p2 = np.array(poly[(i + 1) % len(poly)])
                edge = p2 - p1
                # Normal (perpendicular to edge)
                normal = np.array([-edge[1], edge[0]])
                norm_len = np.linalg.norm(normal)
                if norm_len > 1e-8:
                    axes.append(normal / norm_len)

        # Test each axis
        for axis in axes:
            # Project both polygons onto axis
            proj1 = [np.dot(np.array(p), axis) for p in poly1]
            proj2 = [np.dot(np.array(p), axis) for p in poly2]

            min1, max1 = min(proj1), max(proj1)
            min2, max2 = min(proj2), max(proj2)

            # Check for separation
            if max1 < min2 or max2 < min1:
                return False  # Separating axis found, no collision

        return True  # No separating axis, collision detected

    def _point_to_segment_distance(
        self,
        px: float, py: float,
        x1: float, y1: float,
        x2: float, y2: float,
    ) -> float:
        """Compute distance from point to line segment.

        Args:
            px, py: Point coordinates
            x1, y1: Segment start
            x2, y2: Segment end

        Returns:
            Minimum distance from point to segment
        """
        dx = x2 - x1
        dy = y2 - y1
        seg_len_sq = dx**2 + dy**2

        if seg_len_sq < 1e-10:
            # Segment is a point
            return math.sqrt((px - x1)**2 + (py - y1)**2)

        # Project point onto line
        t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / seg_len_sq))

        # Closest point on segment
        closest_x = x1 + t * dx
        closest_y = y1 + t * dy

        return math.sqrt((px - closest_x)**2 + (py - closest_y)**2)

    def _compute_overlap_risk(
        self,
        set1: GeometricReachableSet,
        set2: GeometricReachableSet,
    ) -> float:
        """Compute overlap risk between two geometric sets.

        Returns 1.0 if collision, otherwise returns proximity-based risk.

        Args:
            set1: First geometric reachable set
            set2: Second geometric reachable set

        Returns:
            Risk score in [0, 1]
        """
        if self.check_collision(set1, set2):
            return 1.0

        # Compute distance-based risk for non-colliding cases
        distance = self._compute_distance(set1, set2)

        # Risk decays with distance (threshold at collision_threshold)
        threshold = self.config.collision_threshold
        if distance <= 0:
            return 1.0
        elif distance < threshold:
            return 1.0 - (distance / threshold)
        else:
            return 0.0

    def _compute_distance(
        self,
        set1: GeometricReachableSet,
        set2: GeometricReachableSet,
    ) -> float:
        """Compute minimum distance between two geometric sets.

        Args:
            set1: First geometric reachable set
            set2: Second geometric reachable set

        Returns:
            Minimum distance (negative if overlapping)
        """
        if set1.shape_type == "circle" and set2.shape_type == "circle":
            # Circle-circle distance
            dx = set1.center[0] - set2.center[0]
            dy = set1.center[1] - set2.center[1]
            center_dist = math.sqrt(dx**2 + dy**2)
            return center_dist - set1.radius - set2.radius

        elif set1.shape_type == "obb" and set2.shape_type == "obb":
            # OBB-OBB distance (approximate using center distance minus radii)
            dx = set1.center[0] - set2.center[0]
            dy = set1.center[1] - set2.center[1]
            center_dist = math.sqrt(dx**2 + dy**2)

            # Approximate bounding radius
            r1 = math.sqrt((set1.length/2)**2 + (set1.width/2)**2)
            r2 = math.sqrt((set2.length/2)**2 + (set2.width/2)**2)
            return center_dist - r1 - r2

        elif "sector" in (set1.shape_type, set2.shape_type):
            # For sector, use outer_radius as bounding radius
            dx = set1.center[0] - set2.center[0]
            dy = set1.center[1] - set2.center[1]
            center_dist = math.sqrt(dx**2 + dy**2)

            # Get bounding radius for each shape
            def get_bounding_radius(s):
                if s.shape_type == "sector":
                    return s.outer_radius
                elif s.shape_type == "obb":
                    return math.sqrt((s.length/2)**2 + (s.width/2)**2)
                elif s.shape_type == "circle":
                    return s.radius
                return 0

            r1 = get_bounding_radius(set1)
            r2 = get_bounding_radius(set2)
            return center_dist - r1 - r2

        else:
            # Circle-OBB distance
            if set1.shape_type == "circle":
                circle, obb = set1, set2
            else:
                circle, obb = set2, set1

            # Transform to OBB local frame
            dx = circle.center[0] - obb.center[0]
            dy = circle.center[1] - obb.center[1]
            cos_h = math.cos(-obb.heading)
            sin_h = math.sin(-obb.heading)
            local_x = cos_h * dx - sin_h * dy
            local_y = sin_h * dx + cos_h * dy

            # Find closest point
            half_length = obb.length / 2
            half_width = obb.width / 2
            closest_x = max(-half_length, min(local_x, half_length))
            closest_y = max(-half_width, min(local_y, half_width))

            # Distance
            dist_x = local_x - closest_x
            dist_y = local_y - closest_y
            return math.sqrt(dist_x**2 + dist_y**2) - circle.radius


# Backward compatibility alias
ConstraintEnforcer = GeometricConstraintEnforcer


__all__ = ["GeometricConstraintEnforcer", "ConstraintEnforcer"]
