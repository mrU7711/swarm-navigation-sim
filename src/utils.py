"""
Vector mathematics and distance calculation utilities.

Provides helper functions for 2D vector operations used throughout
the swarm navigation simulator, including normalization, distance
computation, rotation, and angle calculations.
"""

import numpy as np
from typing import Tuple


def normalize(vector: np.ndarray) -> np.ndarray:
    """Normalize a vector to unit length.

    Args:
        vector: Input vector as a numpy array.

    Returns:
        Unit vector in the same direction, or zero vector if input has zero magnitude.
    """
    magnitude = np.linalg.norm(vector)
    if magnitude < 1e-10:
        return np.zeros_like(vector)
    return vector / magnitude


def distance(point_a: np.ndarray, point_b: np.ndarray) -> float:
    """Compute the Euclidean distance between two points.

    Args:
        point_a: First point coordinates.
        point_b: Second point coordinates.

    Returns:
        Euclidean distance as a float.
    """
    return float(np.linalg.norm(point_a - point_b))


def limit_magnitude(vector: np.ndarray, max_magnitude: float) -> np.ndarray:
    """Clamp a vector's magnitude to a maximum value.

    Args:
        vector: Input vector.
        max_magnitude: Maximum allowed magnitude.

    Returns:
        Vector with magnitude clamped to max_magnitude.
    """
    magnitude = np.linalg.norm(vector)
    if magnitude > max_magnitude and magnitude > 1e-10:
        return vector * (max_magnitude / magnitude)
    return vector.copy()


def angle_between(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    """Compute the angle in radians between two vectors.

    Args:
        vector_a: First vector.
        vector_b: Second vector.

    Returns:
        Angle in radians between 0 and pi.
    """
    norm_a = normalize(vector_a)
    norm_b = normalize(vector_b)
    dot = np.clip(np.dot(norm_a, norm_b), -1.0, 1.0)
    return float(np.arccos(dot))


def rotate_vector(vector: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate a 2D vector by a given angle.

    Args:
        vector: 2D vector to rotate.
        angle_rad: Rotation angle in radians (counter-clockwise positive).

    Returns:
        Rotated 2D vector.
    """
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    rotation_matrix = np.array([
        [cos_a, -sin_a],
        [sin_a,  cos_a]
    ])
    return rotation_matrix @ vector


def centroid(points: np.ndarray) -> np.ndarray:
    """Compute the centroid (mean position) of a set of points.

    Args:
        points: Array of shape (N, 2) containing N 2D points.

    Returns:
        Centroid as a 1D array of shape (2,).
    """
    if len(points) == 0:
        return np.zeros(2)
    return np.mean(points, axis=0)


def pairwise_distances(positions: np.ndarray) -> np.ndarray:
    """Compute pairwise Euclidean distances between all points.

    Uses vectorized operations for efficiency with large swarms.

    Args:
        positions: Array of shape (N, 2) containing agent positions.

    Returns:
        Distance matrix of shape (N, N) where entry (i, j) is the
        distance between point i and point j.
    """
    diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=-1))


def random_unit_vector() -> np.ndarray:
    """Generate a random 2D unit vector with uniform angular distribution.

    Returns:
        Random unit vector as a numpy array of shape (2,).
    """
    angle = np.random.uniform(0, 2 * np.pi)
    return np.array([np.cos(angle), np.sin(angle)])


def wrap_to_bounds(position: np.ndarray, width: float, height: float) -> np.ndarray:
    """Wrap a position to stay within environment boundaries (toroidal).

    Args:
        position: 2D position vector.
        width: Environment width.
        height: Environment height.

    Returns:
        Wrapped position within [0, width] x [0, height].
    """
    wrapped = position.copy()
    wrapped[0] = wrapped[0] % width
    wrapped[1] = wrapped[1] % height
    return wrapped


def compute_heading(velocity: np.ndarray) -> float:
    """Compute the heading angle from a velocity vector.

    Args:
        velocity: 2D velocity vector.

    Returns:
        Heading angle in radians from the positive x-axis, range [-pi, pi].
    """
    if np.linalg.norm(velocity) < 1e-10:
        return 0.0
    return float(np.arctan2(velocity[1], velocity[0]))
