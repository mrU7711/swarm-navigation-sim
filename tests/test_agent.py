"""
Unit tests for the SwarmAgent class.

Tests cover initialization, kinematic updates, force application,
neighbor detection, speed limits, and position history tracking.
"""

import numpy as np
import pytest
from src.agent import SwarmAgent


class TestSwarmAgentInit:
    """Tests for SwarmAgent initialization."""

    def test_default_initialization(self):
        agent = SwarmAgent(agent_id=0, position=np.array([5.0, 10.0]))
        assert agent.agent_id == 0
        np.testing.assert_array_equal(agent.position, [5.0, 10.0])
        np.testing.assert_array_equal(agent.velocity, [0.0, 0.0])
        np.testing.assert_array_equal(agent.acceleration, [0.0, 0.0])

    def test_custom_velocity_initialization(self):
        vel = np.array([1.0, -2.0])
        agent = SwarmAgent(agent_id=1, position=np.array([0.0, 0.0]), velocity=vel)
        np.testing.assert_array_equal(agent.velocity, [1.0, -2.0])

    def test_custom_parameters(self):
        agent = SwarmAgent(
            agent_id=5,
            position=np.array([0.0, 0.0]),
            max_speed=10.0,
            max_acceleration=5.0,
            mass=2.0,
            perception_radius=15.0,
        )
        assert agent.max_speed == 10.0
        assert agent.max_acceleration == 5.0
        assert agent.mass == 2.0
        assert agent.perception_radius == 15.0

    def test_position_dtype_float64(self):
        agent = SwarmAgent(agent_id=0, position=np.array([1, 2]))
        assert agent.position.dtype == np.float64


class TestSwarmAgentProperties:
    """Tests for SwarmAgent computed properties."""

    def test_speed_stationary(self):
        agent = SwarmAgent(agent_id=0, position=np.array([0.0, 0.0]))
        assert agent.speed == pytest.approx(0.0)

    def test_speed_moving(self):
        agent = SwarmAgent(
            agent_id=0,
            position=np.array([0.0, 0.0]),
            velocity=np.array([3.0, 4.0]),
        )
        assert agent.speed == pytest.approx(5.0)

    def test_heading_east(self):
        agent = SwarmAgent(
            agent_id=0,
            position=np.array([0.0, 0.0]),
            velocity=np.array([1.0, 0.0]),
        )
        assert agent.heading == pytest.approx(0.0)

    def test_heading_north(self):
        agent = SwarmAgent(
            agent_id=0,
            position=np.array([0.0, 0.0]),
            velocity=np.array([0.0, 1.0]),
        )
        assert agent.heading == pytest.approx(np.pi / 2)

    def test_heading_stationary(self):
        agent = SwarmAgent(agent_id=0, position=np.array([0.0, 0.0]))
        assert agent.heading == pytest.approx(0.0)


class TestSwarmAgentForces:
    """Tests for force application and kinematic updates."""

    def test_apply_single_force(self):
        agent = SwarmAgent(agent_id=0, position=np.array([0.0, 0.0]), mass=1.0)
        agent.apply_force(np.array([2.0, 3.0]))
        np.testing.assert_array_almost_equal(agent.acceleration, [2.0, 3.0])

    def test_apply_multiple_forces(self):
        agent = SwarmAgent(agent_id=0, position=np.array([0.0, 0.0]), mass=1.0)
        agent.apply_force(np.array([1.0, 0.0]))
        agent.apply_force(np.array([0.0, 2.0]))
        np.testing.assert_array_almost_equal(agent.acceleration, [1.0, 2.0])

    def test_force_with_mass(self):
        agent = SwarmAgent(agent_id=0, position=np.array([0.0, 0.0]), mass=2.0)
        agent.apply_force(np.array([4.0, 6.0]))
        np.testing.assert_array_almost_equal(agent.acceleration, [2.0, 3.0])

    def test_update_position(self):
        agent = SwarmAgent(
            agent_id=0,
            position=np.array([0.0, 0.0]),
            velocity=np.array([1.0, 0.0]),
        )
        agent.update(dt=1.0)
        np.testing.assert_array_almost_equal(agent.position, [1.0, 0.0])

    def test_update_with_acceleration(self):
        agent = SwarmAgent(
            agent_id=0,
            position=np.array([0.0, 0.0]),
            velocity=np.array([0.0, 0.0]),
            mass=1.0,
        )
        agent.apply_force(np.array([1.0, 0.0]))
        agent.update(dt=1.0)
        # After update: velocity = 0 + 1*1 = 1, position = 0 + 1*1 = 1
        assert agent.velocity[0] == pytest.approx(1.0, abs=0.1)
        assert agent.position[0] == pytest.approx(1.0, abs=0.1)

    def test_acceleration_reset_after_update(self):
        agent = SwarmAgent(agent_id=0, position=np.array([0.0, 0.0]), mass=1.0)
        agent.apply_force(np.array([5.0, 5.0]))
        agent.update(dt=0.1)
        np.testing.assert_array_almost_equal(agent.acceleration, [0.0, 0.0])

    def test_speed_limit_enforced(self):
        agent = SwarmAgent(
            agent_id=0,
            position=np.array([0.0, 0.0]),
            velocity=np.array([0.0, 0.0]),
            max_speed=2.0,
            max_acceleration=100.0,
            mass=1.0,
        )
        agent.apply_force(np.array([1000.0, 0.0]))
        agent.update(dt=1.0)
        assert agent.speed <= agent.max_speed + 1e-6


class TestSwarmAgentNeighbors:
    """Tests for neighbor detection and distance computation."""

    def test_distance_to_other(self):
        a = SwarmAgent(agent_id=0, position=np.array([0.0, 0.0]))
        b = SwarmAgent(agent_id=1, position=np.array([3.0, 4.0]))
        assert a.distance_to(b) == pytest.approx(5.0)

    def test_can_perceive_within_range(self):
        a = SwarmAgent(agent_id=0, position=np.array([0.0, 0.0]), perception_radius=10.0)
        b = SwarmAgent(agent_id=1, position=np.array([5.0, 0.0]))
        assert a.can_perceive(b) is True

    def test_cannot_perceive_outside_range(self):
        a = SwarmAgent(agent_id=0, position=np.array([0.0, 0.0]), perception_radius=3.0)
        b = SwarmAgent(agent_id=1, position=np.array([5.0, 0.0]))
        assert a.can_perceive(b) is False

    def test_get_neighbors_excludes_self(self):
        agents = [
            SwarmAgent(agent_id=0, position=np.array([0.0, 0.0]), perception_radius=100.0),
            SwarmAgent(agent_id=1, position=np.array([1.0, 0.0])),
            SwarmAgent(agent_id=2, position=np.array([2.0, 0.0])),
        ]
        neighbors = agents[0].get_neighbors(agents)
        ids = [n.agent_id for n in neighbors]
        assert 0 not in ids
        assert 1 in ids
        assert 2 in ids

    def test_get_neighbors_filters_by_distance(self):
        agents = [
            SwarmAgent(agent_id=0, position=np.array([0.0, 0.0]), perception_radius=3.0),
            SwarmAgent(agent_id=1, position=np.array([2.0, 0.0])),
            SwarmAgent(agent_id=2, position=np.array([10.0, 0.0])),
        ]
        neighbors = agents[0].get_neighbors(agents)
        ids = [n.agent_id for n in neighbors]
        assert 1 in ids
        assert 2 not in ids


class TestSwarmAgentHistory:
    """Tests for position history tracking."""

    def test_history_recorded_on_update(self):
        agent = SwarmAgent(
            agent_id=0,
            position=np.array([0.0, 0.0]),
            velocity=np.array([1.0, 0.0]),
        )
        agent.update(dt=1.0)
        assert len(agent.position_history) == 1
        np.testing.assert_array_almost_equal(agent.position_history[0], [0.0, 0.0])

    def test_history_capped_at_max(self):
        agent = SwarmAgent(
            agent_id=0,
            position=np.array([0.0, 0.0]),
            velocity=np.array([1.0, 0.0]),
        )
        agent._max_history = 5
        for _ in range(10):
            agent.update(dt=0.1)
        assert len(agent.position_history) == 5

    def test_reset_clears_history(self):
        agent = SwarmAgent(
            agent_id=0,
            position=np.array([0.0, 0.0]),
            velocity=np.array([1.0, 0.0]),
        )
        agent.update(dt=1.0)
        agent.reset(position=np.array([5.0, 5.0]))
        assert len(agent.position_history) == 0
        np.testing.assert_array_equal(agent.position, [5.0, 5.0])


class TestSwarmAgentRepr:
    """Tests for string representation."""

    def test_repr_format(self):
        agent = SwarmAgent(agent_id=7, position=np.array([12.5, 3.14]))
        text = repr(agent)
        assert "SwarmAgent" in text
        assert "id=7" in text
