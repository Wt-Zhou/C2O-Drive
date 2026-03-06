"""Geometric reachability computation module for RCRL algorithm.

This module computes forward reachable sets using geometric representations:
- Vehicles: Oriented Bounding Box (OBB)
- Pedestrians: Circle

This replaces the grid-based sampling approach with direct geometric computation.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Literal
import numpy as np
import math

from c2o_drive.core.types import AgentState, EgoState, AgentType, AgentDynamicsParams
from c2o_drive.algorithms.rcrl.config import ReachabilityConfig


@dataclass
class GeometricReachableSet:
    """Unified geometric reachable set representation.

    Supports three shape types:
    - OBB (Oriented Bounding Box): For ego vehicle along trajectory
    - Sector (Fan shape): For agent vehicles (considers steering)
    - Circle: For pedestrians

    Attributes:
        shape_type: "obb", "sector", or "circle"
        center: Center/origin position (x, y)
        heading: Heading angle in radians (OBB/Sector)
        length: Longitudinal extent in meters (OBB only)
        width: Lateral extent in meters (OBB only)
        radius: Radius in meters (Circle only)
        inner_radius: Inner radius (Sector only)
        outer_radius: Outer radius (Sector only)
        half_angle: Half of sector angle in radians (Sector only)
        timestep: The timestep this reachable set corresponds to
    """
    shape_type: Literal["obb", "sector", "circle"]
    center: Tuple[float, float]
    timestep: int = 0
    # OBB-specific
    heading: Optional[float] = None
    length: Optional[float] = None
    width: Optional[float] = None
    # Circle-specific
    radius: Optional[float] = None
    # Sector-specific (fan shape for vehicles)
    inner_radius: Optional[float] = None
    outer_radius: Optional[float] = None
    half_angle: Optional[float] = None  # Half of sector angle (radians)

    def get_obb_corners(self) -> List[Tuple[float, float]]:
        """Get the four corners of the OBB in world coordinates.

        Returns:
            List of four corner points [(x, y), ...]

        Raises:
            ValueError: If shape_type is not "obb"
        """
        if self.shape_type != "obb":
            raise ValueError("get_obb_corners() only valid for OBB shape type")

        half_length = self.length / 2
        half_width = self.width / 2

        # Local corners (vehicle frame)
        local_corners = [
            (-half_length, -half_width),  # rear-left
            (-half_length, half_width),   # rear-right
            (half_length, half_width),    # front-right
            (half_length, -half_width),   # front-left
        ]

        # Transform to world frame
        cos_h = math.cos(self.heading)
        sin_h = math.sin(self.heading)

        world_corners = []
        for local_x, local_y in local_corners:
            world_x = cos_h * local_x - sin_h * local_y + self.center[0]
            world_y = sin_h * local_x + cos_h * local_y + self.center[1]
            world_corners.append((world_x, world_y))

        return world_corners

    def get_sector_polygon(self, num_points: int = 16) -> List[Tuple[float, float]]:
        """Get polygon approximation of sector for collision detection.

        Returns a polygon that approximates the fan/sector shape.

        Args:
            num_points: Number of points on the arc (more = better approximation)

        Returns:
            List of polygon vertices [(x, y), ...]

        Raises:
            ValueError: If shape_type is not "sector"
        """
        if self.shape_type != "sector":
            raise ValueError("get_sector_polygon() only valid for sector shape type")

        points = []
        cos_h = math.cos(self.heading)
        sin_h = math.sin(self.heading)

        # Start angle and end angle (relative to heading)
        start_angle = -self.half_angle
        end_angle = self.half_angle

        # Inner arc points (from left to right)
        if self.inner_radius > 0:
            for i in range(num_points + 1):
                angle = start_angle + (end_angle - start_angle) * i / num_points
                local_x = self.inner_radius * math.cos(angle)
                local_y = self.inner_radius * math.sin(angle)
                # Transform to world
                world_x = cos_h * local_x - sin_h * local_y + self.center[0]
                world_y = sin_h * local_x + cos_h * local_y + self.center[1]
                points.append((world_x, world_y))
        else:
            # Inner radius is 0, start from center
            points.append(self.center)

        # Outer arc points (from right to left, to close the polygon)
        for i in range(num_points, -1, -1):
            angle = start_angle + (end_angle - start_angle) * i / num_points
            local_x = self.outer_radius * math.cos(angle)
            local_y = self.outer_radius * math.sin(angle)
            # Transform to world
            world_x = cos_h * local_x - sin_h * local_y + self.center[0]
            world_y = sin_h * local_x + cos_h * local_y + self.center[1]
            points.append((world_x, world_y))

        return points


class GeometricReachabilityModule:
    """Computes forward reachable sets using geometric representations.

    For vehicles (OBB):
    - Longitudinal: s_max = v*t + 0.5*a_max*t^2 + L/2
    - Longitudinal: s_min = max(0, v*t - 0.5*a_decel*t^2) - L/2
    - Lateral: lat = max_yaw_rate * v * t^2 + W/2

    For pedestrians (Circle):
    - Radius: r = v_max * t + 0.5 * a_max * t^2
    """

    def __init__(self, config: ReachabilityConfig):
        """Initialize geometric reachability module.

        Args:
            config: Reachability configuration
        """
        self.config = config

    def compute_ego_reachable_set(
        self,
        ego_state: EgoState,
        trajectory: List[Tuple[float, float]],
        headings: Optional[List[float]] = None,
    ) -> Dict[int, GeometricReachableSet]:
        """Compute ego vehicle reachable set along planned trajectory.

        For each waypoint in the trajectory, computes an OBB that bounds
        the possible positions of the ego vehicle accounting for control errors.

        Args:
            ego_state: Current ego vehicle state
            trajectory: Planned trajectory waypoints [(x, y), ...]
            headings: Optional heading angles for each waypoint. If not provided,
                     headings are computed from trajectory direction.

        Returns:
            Dictionary mapping timestep to GeometricReachableSet (OBB)
        """
        if not self.config.use_ego_reachability:
            return {}

        reachable_sets = {}
        ego_dynamics = AgentDynamicsParams.for_agent_type(AgentType.VEHICLE)

        # Compute headings if not provided
        if headings is None:
            headings = self._compute_headings_from_trajectory(trajectory, ego_state.yaw_rad)

        for timestep in range(min(len(trajectory), self.config.horizon)):
            waypoint = trajectory[timestep]
            heading = headings[timestep] if timestep < len(headings) else headings[-1]

            # Ego expansion margin from config
            margin = self.config.ego_expansion_margin

            # Create OBB at waypoint with expansion
            reachable_sets[timestep] = GeometricReachableSet(
                shape_type="obb",
                center=waypoint,
                heading=heading,
                length=ego_dynamics.length_m + 2 * margin,
                width=ego_dynamics.width_m + 2 * margin,
                timestep=timestep,
            )

        return reachable_sets

    def compute_agent_reachable_sets(
        self,
        agents: List[AgentState],
    ) -> Dict[str, Dict[int, GeometricReachableSet]]:
        """Compute reachable sets for all agents.

        For each agent, computes multi-timestep reachable sets:
        - Vehicles/Bicycles/Motorcycles: OBB
        - Pedestrians: Circle

        Args:
            agents: List of agent states

        Returns:
            Dictionary mapping agent_id to {timestep: GeometricReachableSet}
        """
        if not self.config.use_agent_reachability:
            return {}

        agent_reachable_sets = {}

        for agent in agents:
            if agent.agent_type == AgentType.PEDESTRIAN:
                reachable_sets = self._compute_pedestrian_reachable_sets(agent)
            elif agent.agent_type == AgentType.OBSTACLE:
                # Static obstacles: just a single OBB at current position
                reachable_sets = self._compute_obstacle_reachable_sets(agent)
            else:
                # Vehicle, Bicycle, Motorcycle: OBB
                reachable_sets = self._compute_vehicle_reachable_sets(agent)

            agent_reachable_sets[agent.agent_id] = reachable_sets

        return agent_reachable_sets

    def _compute_vehicle_reachable_sets(
        self,
        agent: AgentState,
    ) -> Dict[int, GeometricReachableSet]:
        """Compute vehicle reachable sets (Sector/Fan) for multiple timesteps.

        Uses kinematic model to compute a fan-shaped reachable region:
        - Inner radius: minimum distance (full braking)
        - Outer radius: maximum distance (full acceleration)
        - Half angle: maximum steering angle over time

        The fan shape correctly models that a vehicle can:
        - Accelerate or brake (radial extent)
        - Turn left or right (angular extent)

        Args:
            agent: Agent state

        Returns:
            Dictionary mapping timestep to GeometricReachableSet (Sector)
        """
        reachable_sets = {}
        dynamics = AgentDynamicsParams.for_agent_type(agent.agent_type)

        # Current state
        x, y = agent.position_m
        vx, vy = agent.velocity_mps
        speed = math.sqrt(vx**2 + vy**2)
        heading = agent.heading_rad

        # Vehicle half-dimensions for expansion
        half_length = dynamics.length_m / 2
        half_width = dynamics.width_m / 2

        # Additional expansion from config
        lateral_expansion = self.config.vehicle_lateral_expansion

        for timestep in range(self.config.horizon):
            t = (timestep + 1) * self.config.dt

            # Longitudinal reachable range (radii of the sector)
            # Outer radius: full acceleration
            outer_r = speed * t + 0.5 * dynamics.max_accel_mps2 * t**2 + half_length
            # Inner radius: full braking (but not behind current position)
            inner_r = max(0, speed * t - 0.5 * dynamics.max_decel_mps2 * t**2 - half_length)

            # Angular extent: how much the vehicle can turn
            # half_angle = max_yaw_rate * t + atan(half_width / outer_r)
            # The yaw_rate gives the angular velocity, so total angle = yaw_rate * t
            max_turn_angle = dynamics.max_yaw_rate_rps * t
            # Add some margin for vehicle width
            width_angle = math.atan2(half_width + lateral_expansion, max(outer_r, 1.0))
            half_angle = max_turn_angle + width_angle

            # Clamp half_angle to reasonable range (max 90 degrees each side)
            half_angle = min(half_angle, math.pi / 2)

            reachable_sets[timestep] = GeometricReachableSet(
                shape_type="sector",
                center=(x, y),  # Sector origin is at vehicle position
                heading=heading,
                inner_radius=inner_r,
                outer_radius=outer_r,
                half_angle=half_angle,
                timestep=timestep,
            )

        return reachable_sets

    def _compute_pedestrian_reachable_sets(
        self,
        agent: AgentState,
    ) -> Dict[int, GeometricReachableSet]:
        """Compute pedestrian reachable sets (Circle) for multiple timesteps.

        Pedestrians can move in any direction, so we use a circle:
        radius = v_max * t + 0.5 * a_max * t^2

        Args:
            agent: Agent state

        Returns:
            Dictionary mapping timestep to GeometricReachableSet (Circle)
        """
        reachable_sets = {}
        dynamics = AgentDynamicsParams.for_agent_type(AgentType.PEDESTRIAN)

        # Current state
        x, y = agent.position_m
        vx, vy = agent.velocity_mps

        # Radius expansion from config
        radius_expansion = self.config.pedestrian_radius_expansion

        # Pedestrian body radius (half of width)
        body_radius = dynamics.width_m / 2

        for timestep in range(self.config.horizon):
            t = (timestep + 1) * self.config.dt

            # Reachable radius: max speed * time + acceleration term
            # Note: pedestrians can change direction quickly, so we use full max speed
            radius = dynamics.max_speed_mps * t + 0.5 * dynamics.max_accel_mps2 * t**2
            radius += body_radius + radius_expansion

            # Center moves with current velocity (best estimate)
            center_x = x + vx * t
            center_y = y + vy * t

            reachable_sets[timestep] = GeometricReachableSet(
                shape_type="circle",
                center=(center_x, center_y),
                radius=radius,
                timestep=timestep,
            )

        return reachable_sets

    def _compute_obstacle_reachable_sets(
        self,
        agent: AgentState,
    ) -> Dict[int, GeometricReachableSet]:
        """Compute obstacle reachable sets (static OBB) for multiple timesteps.

        Static obstacles don't move, so the reachable set is just the obstacle shape.

        Args:
            agent: Agent state

        Returns:
            Dictionary mapping timestep to GeometricReachableSet (OBB)
        """
        reachable_sets = {}
        dynamics = AgentDynamicsParams.for_agent_type(AgentType.OBSTACLE)

        x, y = agent.position_m
        heading = agent.heading_rad

        # Same shape for all timesteps (static)
        for timestep in range(self.config.horizon):
            reachable_sets[timestep] = GeometricReachableSet(
                shape_type="obb",
                center=(x, y),
                heading=heading,
                length=dynamics.length_m,
                width=dynamics.width_m,
                timestep=timestep,
            )

        return reachable_sets

    def _compute_headings_from_trajectory(
        self,
        trajectory: List[Tuple[float, float]],
        initial_heading: float,
    ) -> List[float]:
        """Compute heading angles from trajectory waypoints.

        Args:
            trajectory: List of waypoints [(x, y), ...]
            initial_heading: Initial heading angle

        Returns:
            List of heading angles (same length as trajectory)
        """
        if len(trajectory) <= 1:
            return [initial_heading] * len(trajectory)

        headings = []
        for i in range(len(trajectory)):
            if i == 0:
                # Use direction to next point
                dx = trajectory[1][0] - trajectory[0][0]
                dy = trajectory[1][1] - trajectory[0][1]
                if dx == 0 and dy == 0:
                    headings.append(initial_heading)
                else:
                    headings.append(math.atan2(dy, dx))
            elif i == len(trajectory) - 1:
                # Use direction from previous point
                dx = trajectory[i][0] - trajectory[i-1][0]
                dy = trajectory[i][1] - trajectory[i-1][1]
                if dx == 0 and dy == 0:
                    headings.append(headings[-1])
                else:
                    headings.append(math.atan2(dy, dx))
            else:
                # Use average direction
                dx = trajectory[i+1][0] - trajectory[i-1][0]
                dy = trajectory[i+1][1] - trajectory[i-1][1]
                if dx == 0 and dy == 0:
                    headings.append(headings[-1] if headings else initial_heading)
                else:
                    headings.append(math.atan2(dy, dx))

        return headings


__all__ = ["GeometricReachableSet", "GeometricReachabilityModule"]
