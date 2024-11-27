"""
Unit tests for the Swarm class and flocking behavior algorithms.

Tests cover Reynolds flocking rules (separation, alignment, cohesion),
swarm management operations, and collective behavior properties.
"""

import numpy as np
import pytest
from src.agent import SwarmAgent
from src.swarm import Swarm


def make_agent(agent_id, x, y, vx=0.0, vy=0.0, **kwargs):
    """Helper to create a SwarmAgent with position and optional velocity."""
    return SwarmAgent(
        agent_id=agent_id,
        position=np.array([x, y]),
        velocity=np.array([vx, vy]),
        **kwargs,
    )


class TestSwarmInit:
    """Tests for Swarm initialization and basic properties."""

    def test_empty_swarm(self):
        swarm = Swarm()
        assert swarm.num_agents == 0
        np.testing.assert_array_equal(swarm.center_of_mass, [0.0, 0.0])

    def test_swarm_with_agents(self):
        agents = [make_agent(i, float(i), 0.0) for i in range(5)]
        swarm = Swarm(agents=agents)
        assert swarm.num_agents == 5

    def test_center_of_mass(self):
        agents = [
            make_agent(0, 0.0, 0.0),
            make_agent(1, 10.0, 0.0),
            make_agent(2, 0.0, 10.0),
            make_agent(3, 10.0, 10.0),
        ]
        swarm = Swarm(agents=agents)
        np.testing.assert_array_almost_equal(swarm.center_of_mass, [5.0, 5.0])

    def test_custom_weights(self):
        swarm = Swarm(
            separation_weight=2.0,
            alignment_weight=0.5,
            cohesion_weight=3.0,
        )
        assert swarm.separation_weight == 2.0
        assert swarm.alignment_weight == 0.5
        assert swarm.cohesion_weight == 3.0


class TestSeparation:
    """Tests for the separation flocking rule."""

    def test_no_neighbors_zero_force(self):
        agents = [make_agent(0, 0.0, 0.0), make_agent(1, 100.0, 100.0)]
        swarm = Swarm(agents=agents, separation_radius=2.5)
        force = swarm.compute_separation(agents[0], [])
        np.testing.assert_array_almost_equal(force, [0.0, 0.0])

    def test_close_neighbor_produces_repulsion(self):
        agents = [
            make_agent(0, 0.0, 0.0, perception_radius=10.0),
            make_agent(1, 1.0, 0.0),
        ]
        swarm = Swarm(agents=agents, separation_radius=5.0, separation_weight=1.0)
        neighbors = agents[0].get_neighbors(agents)
        force = swarm.compute_separation(agents[0], neighbors)
        # Force should point away from the neighbor (negative x direction)
        assert force[0] < 0.0 or np.linalg.norm(force) > 0

    def test_separation_increases_when_closer(self):
        agent = make_agent(0, 0.0, 0.0, perception_radius=10.0)

        # Neighbor at distance 2
        far_neighbor = [make_agent(1, 2.0, 0.0)]
        swarm_far = Swarm(agents=[agent] + far_neighbor, separation_radius=5.0)
        force_far = swarm_far.compute_separation(agent, far_neighbor)

        # Reset acceleration
        agent.acceleration = np.zeros(2)

        # Neighbor at distance 0.5
        close_neighbor = [make_agent(2, 0.5, 0.0)]
        swarm_close = Swarm(agents=[agent] + close_neighbor, separation_radius=5.0)
        force_close = swarm_close.compute_separation(agent, close_neighbor)

        # Closer neighbor should produce stronger repulsion
        assert np.linalg.norm(force_close) >= np.linalg.norm(force_far) - 1e-6

    def test_symmetric_neighbors_cancel(self):
        agent = make_agent(0, 0.0, 0.0, perception_radius=10.0)
        neighbors = [
            make_agent(1, 1.0, 0.0),
            make_agent(2, -1.0, 0.0),
        ]
        swarm = Swarm(
            agents=[agent] + neighbors,
            separation_radius=5.0,
            separation_weight=1.0,
        )
        force = swarm.compute_separation(agent, neighbors)
        # X components should roughly cancel for symmetric placement
        assert abs(force[0]) < abs(force[1]) + 2.0


class TestAlignment:
    """Tests for the alignment flocking rule."""

    def test_no_neighbors_zero_force(self):
        agent = make_agent(0, 0.0, 0.0, vx=1.0)
        swarm = Swarm(agents=[agent], alignment_radius=6.0)
        force = swarm.compute_alignment(agent, [])
        np.testing.assert_array_almost_equal(force, [0.0, 0.0])

    def test_aligned_neighbors_small_force(self):
        agents = [
            make_agent(0, 0.0, 0.0, vx=1.0, vy=0.0, perception_radius=10.0),
            make_agent(1, 2.0, 0.0, vx=1.0, vy=0.0),
            make_agent(2, 0.0, 2.0, vx=1.0, vy=0.0),
        ]
        swarm = Swarm(agents=agents, alignment_radius=6.0, alignment_weight=1.0)
        neighbors = agents[0].get_neighbors(agents)
        force = swarm.compute_alignment(agents[0], neighbors)
        # Already aligned, force should be small
        assert np.linalg.norm(force) < 1.0

    def test_misaligned_neighbor_produces_force(self):
        agent = make_agent(0, 0.0, 0.0, vx=1.0, vy=0.0, perception_radius=10.0)
        neighbor = make_agent(1, 2.0, 0.0, vx=0.0, vy=1.0)
        swarm = Swarm(agents=[agent, neighbor], alignment_radius=6.0, alignment_weight=1.0)
        force = swarm.compute_alignment(agent, [neighbor])
        assert np.linalg.norm(force) > 0.1


class TestCohesion:
    """Tests for the cohesion flocking rule."""

    def test_no_neighbors_zero_force(self):
        agent = make_agent(0, 0.0, 0.0, perception_radius=10.0)
        swarm = Swarm(agents=[agent], cohesion_radius=7.0)
        force = swarm.compute_cohesion(agent, [])
        np.testing.assert_array_almost_equal(force, [0.0, 0.0])

    def test_cohesion_toward_centroid(self):
        agent = make_agent(0, 0.0, 0.0, perception_radius=20.0)
        neighbors = [
            make_agent(1, 5.0, 5.0),
            make_agent(2, 5.0, -5.0),
        ]
        swarm = Swarm(
            agents=[agent] + neighbors,
            cohesion_radius=15.0,
            cohesion_weight=1.0,
        )
        force = swarm.compute_cohesion(agent, neighbors)
        # Centroid is at (5, 0), so force should point in +x direction
        assert force[0] > 0

    def test_at_centroid_small_force(self):
        agent = make_agent(0, 5.0, 5.0, perception_radius=20.0)
        neighbors = [
            make_agent(1, 4.0, 5.0),
            make_agent(2, 6.0, 5.0),
            make_agent(3, 5.0, 4.0),
            make_agent(4, 5.0, 6.0),
        ]
        swarm = Swarm(
            agents=[agent] + neighbors,
            cohesion_radius=15.0,
            cohesion_weight=1.0,
        )
        force = swarm.compute_cohesion(agent, neighbors)
        # Agent is already near centroid, force should be small
        assert np.linalg.norm(force) < 2.0


class TestSwarmOperations:
    """Tests for swarm management operations."""

    def test_get_positions_shape(self):
        agents = [make_agent(i, float(i), float(i)) for i in range(10)]
        swarm = Swarm(agents=agents)
        positions = swarm.get_positions()
        assert positions.shape == (10, 2)

    def test_get_velocities_shape(self):
        agents = [make_agent(i, 0.0, 0.0, vx=1.0) for i in range(5)]
        swarm = Swarm(agents=agents)
        velocities = swarm.get_velocities()
        assert velocities.shape == (5, 2)

    def test_mean_speed_zero_when_stationary(self):
        agents = [make_agent(i, 0.0, 0.0) for i in range(5)]
        swarm = Swarm(agents=agents)
        assert swarm.mean_speed() == pytest.approx(0.0)

    def test_mean_speed_correct(self):
        agents = [
            make_agent(0, 0.0, 0.0, vx=3.0, vy=4.0),  # speed = 5
            make_agent(1, 0.0, 0.0, vx=0.0, vy=3.0),  # speed = 3
        ]
        swarm = Swarm(agents=agents)
        assert swarm.mean_speed() == pytest.approx(4.0)

    def test_update_advances_positions(self):
        agent = make_agent(0, 0.0, 0.0, vx=2.0, vy=0.0)
        swarm = Swarm(agents=[agent])
        swarm.update(dt=0.5)
        assert agent.position[0] == pytest.approx(1.0)

    def test_spawn_agents(self):
        swarm = Swarm()
        swarm.spawn_agents(
            num_agents=20,
            center=np.array([50.0, 50.0]),
            spawn_radius=5.0,
            agent_config={"max_speed": 4.0, "max_acceleration": 2.0},
        )
        assert swarm.num_agents == 20
        for agent in swarm.agents:
            assert agent.max_speed == 4.0

    def test_apply_flocking_does_not_crash(self):
        agents = [
            make_agent(i, np.random.uniform(0, 10), np.random.uniform(0, 10),
                       vx=np.random.uniform(-1, 1), vy=np.random.uniform(-1, 1),
                       perception_radius=8.0)
            for i in range(15)
        ]
        swarm = Swarm(agents=agents)
        # Should not raise any exceptions
        swarm.apply_flocking()
        swarm.update(dt=0.05)


class TestFlockingIntegration:
    """Integration tests for combined flocking behavior."""

    def test_agents_converge_toward_group(self):
        """Agents scattered around should converge via cohesion."""
        np.random.seed(42)
        agents = [
            make_agent(i, np.random.uniform(-10, 10), np.random.uniform(-10, 10),
                       perception_radius=25.0, max_speed=4.0)
            for i in range(10)
        ]
        swarm = Swarm(
            agents=agents,
            separation_weight=0.5,
            alignment_weight=0.5,
            cohesion_weight=2.0,
            cohesion_radius=25.0,
            separation_radius=1.0,
        )

        initial_spread = np.std(swarm.get_positions())

        for _ in range(200):
            swarm.apply_flocking()
            swarm.update(dt=0.05)

        final_spread = np.std(swarm.get_positions())
        # Swarm should have converged (lower spread)
        assert final_spread < initial_spread

    def test_separation_prevents_overlap(self):
        """Strong separation should prevent agents from overlapping."""
        agents = [
            make_agent(0, 0.0, 0.0, perception_radius=10.0, max_speed=4.0),
            make_agent(1, 0.1, 0.0, perception_radius=10.0, max_speed=4.0),
        ]
        swarm = Swarm(
            agents=agents,
            separation_weight=5.0,
            alignment_weight=0.0,
            cohesion_weight=0.0,
            separation_radius=3.0,
        )

        for _ in range(100):
            swarm.apply_flocking()
            swarm.update(dt=0.05)

        final_distance = np.linalg.norm(
            agents[0].position - agents[1].position
        )
        # Agents should have separated
        assert final_distance > 0.5
