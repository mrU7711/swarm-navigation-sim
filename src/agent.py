"""
SwarmAgent class representing an individual agent in the swarm.

Each agent maintains its own kinematic state (position, velocity, acceleration)
and applies forces computed by the swarm manager's flocking and navigation
algorithms. Agents obey configurable speed and acceleration limits.
"""

import numpy as np
from typing import Optional
from src.utils import normalize, limit_magnitude, compute_heading


class SwarmAgent:
    """A single autonomous agent within the swarm.

    Attributes:
        agent_id: Unique identifier for this agent.
        position: Current 2D position vector.
        velocity: Current 2D velocity vector.
        acceleration: Current 2D acceleration vector (reset each step).
        max_speed: Maximum speed the agent can reach.
        max_acceleration: Maximum acceleration magnitude.
        mass: Agent mass used in force-to-acceleration conversion.
        perception_radius: Range within which the agent senses neighbors.
    """

    def __init__(
        self,
        agent_id: int,
        position: np.ndarray,
        velocity: Optional[np.ndarray] = None,
        max_speed: float = 4.0,
        max_acceleration: float = 2.0,
        mass: float = 1.0,
        perception_radius: float = 8.0,
    ):
        """Initialize a swarm agent.

        Args:
            agent_id: Unique integer identifier.
            position: Initial 2D position as numpy array.
            velocity: Initial 2D velocity; defaults to zero vector.
            max_speed: Maximum allowed speed.
            max_acceleration: Maximum allowed acceleration magnitude.
            mass: Agent mass for Newton's second law.
            perception_radius: Sensing radius for neighbor detection.
        """
        self.agent_id = agent_id
        self.position = np.array(position, dtype=np.float64)
        self.velocity = (
            np.array(velocity, dtype=np.float64)
            if velocity is not None
            else np.zeros(2, dtype=np.float64)
        )
        self.acceleration = np.zeros(2, dtype=np.float64)
        self.max_speed = max_speed
        self.max_acceleration = max_acceleration
        self.mass = mass
        self.perception_radius = perception_radius

        # History for visualization trails
        self._position_history: list = []
        self._max_history = 50

    @property
    def speed(self) -> float:
        """Current speed (magnitude of velocity)."""
        return float(np.linalg.norm(self.velocity))

    @property
    def heading(self) -> float:
        """Current heading angle in radians."""
        return compute_heading(self.velocity)

    @property
    def position_history(self) -> list:
        """List of recent positions for trail rendering."""
        return self._position_history

    def apply_force(self, force: np.ndarray) -> None:
        """Apply a force to the agent using Newton's second law (F = ma).

        The force is accumulated into the acceleration vector. Multiple
        forces can be applied per time step before calling update().

        Args:
            force: 2D force vector to apply.
        """
        self.acceleration += force / self.mass

    def update(self, dt: float) -> None:
        """Update the agent's kinematic state using Euler integration.

        Integrates acceleration into velocity, then velocity into position.
        Applies speed and acceleration limits. Resets acceleration for
        the next time step.

        Args:
            dt: Time step duration in seconds.
        """
        # Limit acceleration
        self.acceleration = limit_magnitude(self.acceleration, self.max_acceleration)

        # Euler integration for velocity
        self.velocity = self.velocity + self.acceleration * dt

        # Enforce speed limit
        self.velocity = limit_magnitude(self.velocity, self.max_speed)

        # Store position in history before updating
        self._position_history.append(self.position.copy())
        if len(self._position_history) > self._max_history:
            self._position_history.pop(0)

        # Euler integration for position
        self.position = self.position + self.velocity * dt

        # Reset acceleration for next step
        self.acceleration = np.zeros(2, dtype=np.float64)

    def distance_to(self, other: "SwarmAgent") -> float:
        """Compute the Euclidean distance to another agent.

        Args:
            other: Another SwarmAgent instance.

        Returns:
            Distance as a float.
        """
        return float(np.linalg.norm(self.position - other.position))

    def can_perceive(self, other: "SwarmAgent") -> bool:
        """Check if another agent is within this agent's perception radius.

        Args:
            other: Another SwarmAgent instance.

        Returns:
            True if the other agent is within perception range.
        """
        return self.distance_to(other) <= self.perception_radius

    def get_neighbors(self, agents: list) -> list:
        """Filter a list of agents to only those within perception radius.

        Args:
            agents: List of all SwarmAgent instances in the swarm.

        Returns:
            List of neighboring agents (excluding self).
        """
        neighbors = []
        for agent in agents:
            if agent.agent_id != self.agent_id and self.can_perceive(agent):
                neighbors.append(agent)
        return neighbors

    def reset(self, position: np.ndarray, velocity: Optional[np.ndarray] = None) -> None:
        """Reset the agent to a new state.

        Args:
            position: New 2D position.
            velocity: New 2D velocity; defaults to zero.
        """
        self.position = np.array(position, dtype=np.float64)
        self.velocity = (
            np.array(velocity, dtype=np.float64)
            if velocity is not None
            else np.zeros(2, dtype=np.float64)
        )
        self.acceleration = np.zeros(2, dtype=np.float64)
        self._position_history.clear()

    def __repr__(self) -> str:
        return (
            f"SwarmAgent(id={self.agent_id}, "
            f"pos=[{self.position[0]:.2f}, {self.position[1]:.2f}], "
            f"speed={self.speed:.2f})"
        )
