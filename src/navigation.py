"""
Potential field navigation and waypoint following for swarm agents.

Implements artificial potential field (APF) methodology where goal positions
generate attractive potentials and obstacles generate repulsive potentials.
The negative gradient of the combined potential field yields navigation forces.
"""

import numpy as np
from typing import List, Optional
from src.agent import SwarmAgent
from src.environment import Environment, Obstacle
from src.utils import normalize, distance, limit_magnitude


class PotentialFieldNavigator:
    """Computes navigation forces using artificial potential fields.

    The attractive potential pulls agents toward the current goal waypoint:
        U_att(q) = 0.5 * k_att * ||q - q_goal||^2

    The repulsive potential pushes agents away from obstacles:
        U_rep(q) = 0.5 * k_rep * (1/rho - 1/rho_0)^2   if rho < rho_0
                 = 0                                       otherwise

    where rho is the distance to the obstacle surface and rho_0 is the
    influence range.

    Attributes:
        attractive_gain: Gain for the attractive potential (k_att).
        repulsive_gain: Gain for the repulsive potential (k_rep).
        repulsive_range: Obstacle influence distance (rho_0).
        goal_tolerance: Distance within which a waypoint is considered reached.
    """

    def __init__(
        self,
        attractive_gain: float = 1.5,
        repulsive_gain: float = 100.0,
        repulsive_range: float = 4.0,
        goal_tolerance: float = 1.5,
    ):
        self.attractive_gain = attractive_gain
        self.repulsive_gain = repulsive_gain
        self.repulsive_range = repulsive_range
        self.goal_tolerance = goal_tolerance

    def attractive_force(
        self, position: np.ndarray, goal: np.ndarray
    ) -> np.ndarray:
        """Compute the attractive force pulling toward the goal.

        The force is the negative gradient of the quadratic attractive potential:
            F_att(q) = -grad U_att = k_att * (q_goal - q)

        Args:
            position: Agent's current 2D position.
            goal: Goal waypoint 2D position.

        Returns:
            2D attractive force vector.
        """
        diff = goal - position
        d = np.linalg.norm(diff)

        if d < self.goal_tolerance:
            # Linear decay near the goal to prevent oscillation
            return self.attractive_gain * diff
        else:
            # Capped attractive force to avoid excessive pull at large distances
            return self.attractive_gain * normalize(diff) * min(d, 10.0)

    def repulsive_force(
        self, position: np.ndarray, obstacle: Obstacle
    ) -> np.ndarray:
        """Compute the repulsive force from a single obstacle.

        Uses the negative gradient of the repulsive potential:
            F_rep(q) = k_rep * (1/rho - 1/rho_0) * (1/rho^2) * grad(rho)

        where rho is the distance to the obstacle surface.

        Args:
            position: Agent's current 2D position.
            obstacle: The obstacle generating the repulsive field.

        Returns:
            2D repulsive force vector.
        """
        rho = obstacle.distance_to_surface(position)

        # No repulsion if outside influence range
        if rho >= self.repulsive_range or rho <= 0:
            if rho <= 0:
                # Emergency: agent is inside obstacle, push outward strongly
                direction = normalize(position - obstacle.center)
                return direction * self.repulsive_gain * 2.0
            return np.zeros(2, dtype=np.float64)

        # Gradient of distance points away from the obstacle
        grad_rho = normalize(position - obstacle.center)

        # Repulsive force magnitude from potential field gradient
        magnitude = self.repulsive_gain * (
            (1.0 / rho) - (1.0 / self.repulsive_range)
        ) * (1.0 / (rho ** 2))

        return magnitude * grad_rho

    def compute_navigation_force(
        self,
        agent: SwarmAgent,
        goal: np.ndarray,
        environment: Environment,
    ) -> np.ndarray:
        """Compute the total navigation force for an agent.

        Combines the attractive force toward the goal with repulsive
        forces from all nearby obstacles and boundary forces.

        Args:
            agent: The agent to navigate.
            goal: Current goal waypoint position.
            environment: The simulation environment with obstacles.

        Returns:
            Total 2D navigation force vector.
        """
        position = agent.position

        # Attractive force toward goal
        f_att = self.attractive_force(position, goal)

        # Sum of repulsive forces from nearby obstacles
        f_rep = np.zeros(2, dtype=np.float64)
        nearby = environment.get_obstacles_in_range(position, self.repulsive_range)
        for obstacle, dist in nearby:
            f_rep += self.repulsive_force(position, obstacle)

        # Boundary force
        f_boundary = environment.compute_boundary_force(position)

        total = f_att + f_rep + f_boundary
        return limit_magnitude(total, agent.max_acceleration * 3.0)


class WaypointManager:
    """Manages a sequence of waypoints for the swarm to follow.

    Tracks progress through the waypoint list and advances to the next
    waypoint when the swarm centroid reaches the current one.

    Attributes:
        waypoints: Ordered list of 2D waypoint positions.
        current_index: Index of the active waypoint.
        tolerance: Distance threshold for waypoint completion.
    """

    def __init__(
        self,
        waypoints: List[np.ndarray],
        tolerance: float = 1.5,
        loop: bool = False,
    ):
        self.waypoints = [np.array(wp, dtype=np.float64) for wp in waypoints]
        self.current_index = 0
        self.tolerance = tolerance
        self.loop = loop

    @property
    def current_waypoint(self) -> Optional[np.ndarray]:
        """The currently active waypoint, or None if all are completed."""
        if self.current_index < len(self.waypoints):
            return self.waypoints[self.current_index]
        return None

    @property
    def is_complete(self) -> bool:
        """True if all waypoints have been reached."""
        return self.current_index >= len(self.waypoints)

    def check_and_advance(self, swarm_center: np.ndarray) -> bool:
        """Check if the swarm has reached the current waypoint and advance.

        Args:
            swarm_center: Centroid of the swarm.

        Returns:
            True if the waypoint was reached and index advanced.
        """
        if self.is_complete:
            return False

        d = distance(swarm_center, self.current_waypoint)
        if d < self.tolerance:
            self.current_index += 1

            # Loop back to start if enabled
            if self.loop and self.current_index >= len(self.waypoints):
                self.current_index = 0

            return True
        return False

    def reset(self) -> None:
        """Reset waypoint progress to the beginning."""
        self.current_index = 0

    @property
    def progress(self) -> float:
        """Fractional progress through the waypoint sequence (0.0 to 1.0)."""
        if len(self.waypoints) == 0:
            return 1.0
        return min(self.current_index / len(self.waypoints), 1.0)
