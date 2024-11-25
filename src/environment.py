"""
2D simulation environment with obstacles and boundaries.

Manages the physical space in which swarm agents operate, including
static circular obstacles and soft repulsive boundary walls. Provides
collision detection and boundary enforcement utilities.
"""

import json
import numpy as np
from typing import List, Tuple, Optional
from src.utils import normalize, distance


class Obstacle:
    """A circular obstacle in the 2D environment.

    Attributes:
        center: 2D position of the obstacle center.
        radius: Radius of the circular obstacle.
    """

    def __init__(self, center: np.ndarray, radius: float):
        self.center = np.array(center, dtype=np.float64)
        self.radius = radius

    def distance_to_surface(self, point: np.ndarray) -> float:
        """Compute the distance from a point to the obstacle surface.

        Args:
            point: 2D position to measure from.

        Returns:
            Distance to the nearest surface point. Negative if inside.
        """
        return float(np.linalg.norm(point - self.center)) - self.radius

    def is_inside(self, point: np.ndarray) -> bool:
        """Check if a point lies inside the obstacle.

        Args:
            point: 2D position to test.

        Returns:
            True if the point is inside the obstacle boundary.
        """
        return self.distance_to_surface(point) < 0

    def nearest_surface_point(self, point: np.ndarray) -> np.ndarray:
        """Find the closest point on the obstacle surface to a given point.

        Args:
            point: 2D query position.

        Returns:
            2D position on the obstacle surface.
        """
        direction = normalize(point - self.center)
        return self.center + direction * self.radius

    def __repr__(self) -> str:
        return f"Obstacle(center={self.center}, radius={self.radius:.1f})"


class Environment:
    """2D rectangular environment with obstacles and soft boundaries.

    The environment defines the physical space and manages obstacle
    interactions and boundary repulsion forces.

    Attributes:
        width: Horizontal extent of the environment.
        height: Vertical extent of the environment.
        obstacles: List of Obstacle instances.
        boundary_margin: Distance from wall where repulsion begins.
        boundary_force: Strength of the boundary repulsion.
    """

    def __init__(
        self,
        width: float = 100.0,
        height: float = 100.0,
        boundary_margin: float = 3.0,
        boundary_force: float = 5.0,
    ):
        self.width = width
        self.height = height
        self.obstacles: List[Obstacle] = []
        self.boundary_margin = boundary_margin
        self.boundary_force = boundary_force

    def add_obstacle(self, center: np.ndarray, radius: float) -> Obstacle:
        """Add a circular obstacle to the environment.

        Args:
            center: 2D center position.
            radius: Obstacle radius.

        Returns:
            The newly created Obstacle instance.
        """
        obstacle = Obstacle(center=center, radius=radius)
        self.obstacles.append(obstacle)
        return obstacle

    def load_obstacles_from_json(self, filepath: str, environment_name: str) -> None:
        """Load obstacle configurations from a JSON file.

        Args:
            filepath: Path to the JSON file.
            environment_name: Key name of the environment configuration to load.
        """
        with open(filepath, "r") as f:
            data = json.load(f)

        env_data = data["environments"].get(environment_name)
        if env_data is None:
            available = list(data["environments"].keys())
            raise ValueError(
                f"Environment '{environment_name}' not found. "
                f"Available: {available}"
            )

        self.obstacles.clear()
        for obs in env_data["obstacles"]:
            self.add_obstacle(
                center=np.array(obs["center"]),
                radius=obs["radius"],
            )

    def compute_boundary_force(self, position: np.ndarray) -> np.ndarray:
        """Compute soft repulsive force from environment boundaries.

        A smooth repulsive force pushes agents away from walls when
        they enter the boundary margin zone.

        Args:
            position: Agent's current 2D position.

        Returns:
            2D boundary repulsion force vector.
        """
        force = np.zeros(2, dtype=np.float64)
        margin = self.boundary_margin

        # Left wall
        if position[0] < margin:
            strength = self.boundary_force * (margin - position[0]) / margin
            force[0] += strength

        # Right wall
        if position[0] > self.width - margin:
            strength = self.boundary_force * (position[0] - (self.width - margin)) / margin
            force[0] -= strength

        # Bottom wall
        if position[1] < margin:
            strength = self.boundary_force * (margin - position[1]) / margin
            force[1] += strength

        # Top wall
        if position[1] > self.height - margin:
            strength = self.boundary_force * (position[1] - (self.height - margin)) / margin
            force[1] -= strength

        return force

    def is_position_valid(self, position: np.ndarray, safety_margin: float = 0.5) -> bool:
        """Check if a position is valid (inside bounds and not in obstacles).

        Args:
            position: 2D position to validate.
            safety_margin: Extra clearance from obstacle surfaces.

        Returns:
            True if the position is valid and collision-free.
        """
        # Check environment bounds
        if (position[0] < 0 or position[0] > self.width or
                position[1] < 0 or position[1] > self.height):
            return False

        # Check obstacle collisions
        for obstacle in self.obstacles:
            if obstacle.distance_to_surface(position) < safety_margin:
                return False

        return True

    def get_nearest_obstacle(
        self, position: np.ndarray
    ) -> Optional[Tuple[Obstacle, float]]:
        """Find the nearest obstacle to a given position.

        Args:
            position: 2D query position.

        Returns:
            Tuple of (nearest Obstacle, surface distance), or None if
            there are no obstacles.
        """
        if not self.obstacles:
            return None

        nearest = None
        min_dist = float("inf")

        for obstacle in self.obstacles:
            d = obstacle.distance_to_surface(position)
            if d < min_dist:
                min_dist = d
                nearest = obstacle

        return (nearest, min_dist)

    def get_obstacles_in_range(
        self, position: np.ndarray, range_radius: float
    ) -> List[Tuple[Obstacle, float]]:
        """Find all obstacles within a specified range of a position.

        Args:
            position: 2D query position.
            range_radius: Maximum surface distance to include.

        Returns:
            List of (Obstacle, surface distance) tuples within range.
        """
        result = []
        for obstacle in self.obstacles:
            d = obstacle.distance_to_surface(position)
            if d < range_radius:
                result.append((obstacle, d))
        return result

    def __repr__(self) -> str:
        return (
            f"Environment(size=({self.width}, {self.height}), "
            f"obstacles={len(self.obstacles)})"
        )
