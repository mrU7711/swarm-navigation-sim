"""
Swarm manager implementing Reynolds flocking behaviors.

Manages a collection of SwarmAgent instances and computes the three
fundamental flocking rules (separation, alignment, cohesion) as described
by Craig Reynolds (1987). Forces are weighted and combined to produce
emergent collective behavior.
"""

import numpy as np
from typing import List, Dict, Optional
from src.agent import SwarmAgent
from src.utils import normalize, limit_magnitude, distance, centroid


class Swarm:
    """Manages a collection of swarm agents and computes flocking forces.

    Attributes:
        agents: List of SwarmAgent instances.
        separation_weight: Scaling factor for separation force.
        alignment_weight: Scaling factor for alignment force.
        cohesion_weight: Scaling factor for cohesion force.
        separation_radius: Distance threshold for separation behavior.
        alignment_radius: Distance threshold for alignment behavior.
        cohesion_radius: Distance threshold for cohesion behavior.
    """

    def __init__(
        self,
        agents: Optional[List[SwarmAgent]] = None,
        separation_weight: float = 1.8,
        alignment_weight: float = 1.0,
        cohesion_weight: float = 1.2,
        separation_radius: float = 2.5,
        alignment_radius: float = 6.0,
        cohesion_radius: float = 7.0,
    ):
        self.agents = agents if agents is not None else []
        self.separation_weight = separation_weight
        self.alignment_weight = alignment_weight
        self.cohesion_weight = cohesion_weight
        self.separation_radius = separation_radius
        self.alignment_radius = alignment_radius
        self.cohesion_radius = cohesion_radius

    @property
    def num_agents(self) -> int:
        """Number of agents in the swarm."""
        return len(self.agents)

    @property
    def center_of_mass(self) -> np.ndarray:
        """Centroid of all agent positions."""
        if not self.agents:
            return np.zeros(2)
        positions = np.array([a.position for a in self.agents])
        return centroid(positions)

    def compute_separation(self, agent: SwarmAgent, neighbors: List[SwarmAgent]) -> np.ndarray:
        """Compute the separation steering force (Reynolds Rule 1).

        Agents steer away from nearby neighbors to avoid crowding.
        The repulsion strength is inversely proportional to distance.

        Args:
            agent: The agent to compute the force for.
            neighbors: List of neighboring agents.

        Returns:
            2D separation force vector.
        """
        steer = np.zeros(2, dtype=np.float64)
        count = 0

        for neighbor in neighbors:
            d = distance(agent.position, neighbor.position)
            if 0 < d < self.separation_radius:
                # Vector pointing away from the neighbor
                diff = agent.position - neighbor.position
                # Weight inversely by distance (closer = stronger repulsion)
                diff = normalize(diff) / max(d, 1e-6)
                steer += diff
                count += 1

        if count > 0:
            steer /= count
            # Implement Reynolds steering: desired - current velocity
            if np.linalg.norm(steer) > 0:
                steer = normalize(steer) * agent.max_speed
                steer = steer - agent.velocity
                steer = limit_magnitude(steer, agent.max_acceleration)

        return steer * self.separation_weight

    def compute_alignment(self, agent: SwarmAgent, neighbors: List[SwarmAgent]) -> np.ndarray:
        """Compute the alignment steering force (Reynolds Rule 2).

        Agents steer toward the average heading of their local neighbors,
        promoting coordinated group movement.

        Args:
            agent: The agent to compute the force for.
            neighbors: List of neighboring agents.

        Returns:
            2D alignment force vector.
        """
        avg_velocity = np.zeros(2, dtype=np.float64)
        count = 0

        for neighbor in neighbors:
            d = distance(agent.position, neighbor.position)
            if 0 < d < self.alignment_radius:
                avg_velocity += neighbor.velocity
                count += 1

        if count > 0:
            avg_velocity /= count
            # Reynolds steering: desired velocity - current velocity
            if np.linalg.norm(avg_velocity) > 0:
                avg_velocity = normalize(avg_velocity) * agent.max_speed
                steer = avg_velocity - agent.velocity
                steer = limit_magnitude(steer, agent.max_acceleration)
                return steer * self.alignment_weight

        return np.zeros(2, dtype=np.float64)

    def compute_cohesion(self, agent: SwarmAgent, neighbors: List[SwarmAgent]) -> np.ndarray:
        """Compute the cohesion steering force (Reynolds Rule 3).

        Agents steer toward the centroid of nearby neighbors to maintain
        group unity and prevent the swarm from dispersing.

        Args:
            agent: The agent to compute the force for.
            neighbors: List of neighboring agents.

        Returns:
            2D cohesion force vector.
        """
        center = np.zeros(2, dtype=np.float64)
        count = 0

        for neighbor in neighbors:
            d = distance(agent.position, neighbor.position)
            if 0 < d < self.cohesion_radius:
                center += neighbor.position
                count += 1

        if count > 0:
            center /= count
            # Desired velocity points toward the neighborhood centroid
            desired = center - agent.position
            if np.linalg.norm(desired) > 0:
                desired = normalize(desired) * agent.max_speed
                steer = desired - agent.velocity
                steer = limit_magnitude(steer, agent.max_acceleration)
                return steer * self.cohesion_weight

        return np.zeros(2, dtype=np.float64)

    def compute_flocking_forces(self, agent: SwarmAgent) -> Dict[str, np.ndarray]:
        """Compute all three flocking forces for a given agent.

        Args:
            agent: The agent to compute forces for.

        Returns:
            Dictionary mapping force names to their 2D vectors.
        """
        neighbors = agent.get_neighbors(self.agents)

        separation = self.compute_separation(agent, neighbors)
        alignment = self.compute_alignment(agent, neighbors)
        cohesion = self.compute_cohesion(agent, neighbors)

        return {
            "separation": separation,
            "alignment": alignment,
            "cohesion": cohesion,
        }

    def apply_flocking(self) -> None:
        """Apply combined flocking forces to every agent in the swarm."""
        for agent in self.agents:
            forces = self.compute_flocking_forces(agent)
            total_force = forces["separation"] + forces["alignment"] + forces["cohesion"]
            agent.apply_force(total_force)

    def update(self, dt: float) -> None:
        """Advance all agents by one time step.

        Args:
            dt: Time step in seconds.
        """
        for agent in self.agents:
            agent.update(dt)

    def get_positions(self) -> np.ndarray:
        """Return all agent positions as an (N, 2) array."""
        return np.array([a.position for a in self.agents])

    def get_velocities(self) -> np.ndarray:
        """Return all agent velocities as an (N, 2) array."""
        return np.array([a.velocity for a in self.agents])

    def mean_speed(self) -> float:
        """Average speed across all agents."""
        if not self.agents:
            return 0.0
        return float(np.mean([a.speed for a in self.agents]))

    def spawn_agents(
        self,
        num_agents: int,
        center: np.ndarray,
        spawn_radius: float,
        agent_config: dict,
    ) -> None:
        """Create and add agents with random positions around a center point.

        Args:
            num_agents: Number of agents to spawn.
            center: 2D center position for spawning.
            spawn_radius: Radius of the spawn area.
            agent_config: Dictionary of SwarmAgent keyword arguments.
        """
        self.agents.clear()
        for i in range(num_agents):
            angle = np.random.uniform(0, 2 * np.pi)
            r = np.random.uniform(0, spawn_radius)
            offset = np.array([r * np.cos(angle), r * np.sin(angle)])
            position = np.array(center) + offset

            agent = SwarmAgent(agent_id=i, position=position, **agent_config)
            self.agents.append(agent)
