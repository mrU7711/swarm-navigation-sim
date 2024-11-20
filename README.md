# Swarm Navigation Simulator

Multi-agent swarm navigation simulator with obstacle avoidance using Reynolds flocking rules and artificial potential fields.

## Overview

This project implements a 2D multi-agent swarm navigation system where autonomous agents coordinate their movement using bio-inspired flocking behaviors combined with artificial potential field (APF) navigation. The simulator models a group of agents that must navigate through environments with circular obstacles, following a sequence of waypoints while maintaining cohesive swarm formation.

The system is grounded in two well-established robotics frameworks:

- **Reynolds Flocking Rules** (1987): Three simple local interaction rules (separation, alignment, cohesion) that produce emergent collective behavior.
- **Artificial Potential Fields** (Khatib, 1986): Goals generate attractive potentials and obstacles generate repulsive potentials, with navigation driven by the negative gradient of the combined field.

## Key Features

- Configurable multi-agent swarm with Reynolds flocking behaviors
- Potential field-based obstacle avoidance with smooth repulsive gradients
- Waypoint following with automatic progression
- Real-time matplotlib animation with agent trails and velocity vectors
- Soft boundary repulsion to keep agents within the environment
- Multiple pre-defined obstacle environments (corridor, maze, scattered, funnel)
- Comprehensive unit test suite
- YAML-based simulation configuration

## Theoretical Background

### Reynolds Flocking Rules

Craig Reynolds introduced three steering behaviors that, when combined, produce realistic flocking motion:

1. **Separation**: Steer to avoid crowding local flockmates. Each agent computes a repulsive force inversely proportional to the distance to nearby neighbors within the separation radius.

2. **Alignment**: Steer toward the average heading of local flockmates. Agents adjust their velocity direction to match the mean velocity of neighbors within the alignment radius.

3. **Cohesion**: Steer toward the average position of local flockmates. Agents are attracted toward the centroid of their neighborhood, preventing the group from dispersing.

Each force is computed independently and weighted before summation:

```
F_total = w_sep * F_separation + w_ali * F_alignment + w_coh * F_cohesion
```

The implementation follows the Reynolds steering model where forces are computed as:

```
F_steer = normalize(F_desired) * max_speed - velocity_current
```

### Artificial Potential Fields

The navigation layer uses artificial potential fields to guide agents toward goals while avoiding obstacles:

**Attractive Potential** (goal):
```
U_att(q) = 0.5 * k_att * ||q - q_goal||^2
F_att(q) = k_att * (q_goal - q)
```

**Repulsive Potential** (obstacle):
```
U_rep(q) = 0.5 * k_rep * (1/rho - 1/rho_0)^2    if rho < rho_0
         = 0                                        otherwise

F_rep(q) = k_rep * (1/rho - 1/rho_0) * (1/rho^2) * grad(rho)
```

Where `rho` is the distance to the obstacle surface and `rho_0` is the influence range.

## Project Structure

```
swarm-navigation-sim/
├── src/
│   ├── __init__.py           # Package initialization
│   ├── agent.py              # SwarmAgent class with kinematics
│   ├── swarm.py              # Swarm manager and flocking behaviors
│   ├── environment.py        # 2D environment with obstacles
│   ├── navigation.py         # Potential field navigation and waypoints
│   ├── visualization.py      # Matplotlib animation renderer
│   └── utils.py              # Vector math and distance utilities
├── tests/
│   ├── __init__.py           # Test package
│   ├── test_agent.py         # Unit tests for SwarmAgent
│   └── test_swarm.py         # Unit tests for Swarm flocking
├── config/
│   └── simulation_config.yaml  # Simulation parameters
├── data/
│   └── obstacles.json        # Pre-defined obstacle configurations
├── requirements.txt          # Python dependencies
├── .gitignore
└── README.md
```

## Module Descriptions

### `src/agent.py` - SwarmAgent

The `SwarmAgent` class represents an individual autonomous agent with:
- 2D position, velocity, and acceleration state vectors
- Force accumulation using Newton's second law (F = ma)
- Euler integration for kinematic updates
- Speed and acceleration limits
- Neighbor detection within a configurable perception radius
- Position history for trail visualization

### `src/swarm.py` - Swarm Manager

The `Swarm` class manages the agent collection and implements the three Reynolds flocking rules:
- `compute_separation()`: Inversely distance-weighted repulsion from nearby agents
- `compute_alignment()`: Velocity matching with local neighborhood
- `compute_cohesion()`: Attraction toward neighborhood centroid
- Configurable weights and radii for each behavior
- Batch agent spawning with random positioning

### `src/environment.py` - Environment

The `Environment` class defines the physical simulation space:
- Rectangular bounded area with configurable dimensions
- Circular obstacle support with collision detection
- Soft boundary repulsion forces (linear decay in margin zone)
- JSON-based obstacle loading with multiple pre-defined configurations
- Obstacle proximity queries for efficient force computation

### `src/navigation.py` - Navigation

The `PotentialFieldNavigator` implements APF-based navigation:
- Quadratic attractive potential toward goal waypoints
- Inverse-distance repulsive potential from obstacle surfaces
- Emergency repulsion for agents inside obstacles
- Force magnitude limiting to prevent instability

The `WaypointManager` handles sequential goal tracking:
- Ordered waypoint progression
- Distance-based waypoint completion detection
- Optional looping for continuous navigation
- Progress tracking

### `src/visualization.py` - Visualization

The `SwarmVisualizer` provides real-time rendering:
- Animated agent positions with scatter plots
- Velocity vector quiver plots
- Position trail lines for trajectory visualization
- Obstacle rendering as filled circles
- Waypoint markers with labels
- HUD with step count, average speed, and waypoint index
- Animation saving to GIF/MP4

### `src/utils.py` - Utilities

Vector math and geometry helpers:
- Vector normalization and magnitude limiting
- Euclidean distance computation
- 2D vector rotation
- Angle computation between vectors
- Pairwise distance matrix (vectorized)
- Random unit vector generation
- Heading angle from velocity

## Installation

### Prerequisites

- Python 3.9 or higher
- pip package manager

### Setup

1. Clone the repository:

```bash
git clone https://github.com/mrU7711/swarm-navigation-sim.git
cd swarm-navigation-sim
```

2. Create and activate a virtual environment (recommended):

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Running a Simulation

```python
import numpy as np
import yaml
from src.agent import SwarmAgent
from src.swarm import Swarm
from src.environment import Environment
from src.navigation import PotentialFieldNavigator, WaypointManager
from src.visualization import SwarmVisualizer

# Load configuration
with open("config/simulation_config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Create environment and load obstacles
env = Environment(
    width=config["environment"]["width"],
    height=config["environment"]["height"],
    boundary_margin=config["environment"]["boundary_margin"],
    boundary_force=config["environment"]["boundary_force"],
)
env.load_obstacles_from_json("data/obstacles.json", "scattered")

# Create swarm
swarm = Swarm(
    separation_weight=config["flocking"]["separation_weight"],
    alignment_weight=config["flocking"]["alignment_weight"],
    cohesion_weight=config["flocking"]["cohesion_weight"],
    separation_radius=config["flocking"]["separation_radius"],
    alignment_radius=config["flocking"]["alignment_radius"],
    cohesion_radius=config["flocking"]["cohesion_radius"],
)

swarm.spawn_agents(
    num_agents=config["swarm"]["num_agents"],
    center=np.array(config["swarm"]["spawn_center"]),
    spawn_radius=config["swarm"]["spawn_radius"],
    agent_config={
        "max_speed": config["agent"]["max_speed"],
        "max_acceleration": config["agent"]["max_acceleration"],
        "mass": config["agent"]["mass"],
        "perception_radius": config["agent"]["perception_radius"],
    },
)

# Setup navigation
navigator = PotentialFieldNavigator(
    attractive_gain=config["navigation"]["attractive_gain"],
    repulsive_gain=config["navigation"]["repulsive_gain"],
    repulsive_range=config["navigation"]["repulsive_range"],
    goal_tolerance=config["navigation"]["goal_tolerance"],
)

waypoints = WaypointManager(
    waypoints=config["navigation"]["waypoints"],
    tolerance=config["navigation"]["goal_tolerance"],
)

# Simulation step function
dt = config["simulation"]["dt"]

def step(frame):
    if not waypoints.is_complete:
        goal = waypoints.current_waypoint
        for agent in swarm.agents:
            nav_force = navigator.compute_navigation_force(agent, goal, env)
            agent.apply_force(nav_force)
    swarm.apply_flocking()
    swarm.update(dt)
    waypoints.check_and_advance(swarm.center_of_mass)

# Visualize
viz = SwarmVisualizer(env, swarm, waypoints, config.get("visualization"))
anim = viz.create_animation(step, num_frames=config["simulation"]["max_steps"])
viz.show()
```

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_agent.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=term-missing
```

## Configuration

All simulation parameters are defined in `config/simulation_config.yaml`. Key parameters:

| Parameter | Section | Description | Default |
|-----------|---------|-------------|---------|
| `num_agents` | swarm | Number of agents | 30 |
| `max_speed` | agent | Maximum speed (m/s) | 4.0 |
| `separation_weight` | flocking | Separation force weight | 1.8 |
| `alignment_weight` | flocking | Alignment force weight | 1.0 |
| `cohesion_weight` | flocking | Cohesion force weight | 1.2 |
| `attractive_gain` | navigation | Goal attraction strength | 1.5 |
| `repulsive_gain` | navigation | Obstacle repulsion strength | 100.0 |
| `repulsive_range` | navigation | Obstacle influence range (m) | 4.0 |

### Obstacle Environments

Pre-defined obstacle configurations in `data/obstacles.json`:

- **corridor**: Two pairs of obstacles forming a narrow passage
- **maze_simple**: Five obstacles creating a simple maze layout
- **scattered**: Eight randomly distributed obstacles
- **funnel**: Funnel-shaped passage with converging obstacles
- **open_field**: No obstacles (for testing flocking in free space)

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | >= 1.24.0 | Vector math and numerical computation |
| matplotlib | >= 3.7.0 | Visualization and animation |
| pyyaml | >= 6.0 | Configuration file parsing |
| pytest | >= 7.3.0 | Unit testing framework |
| scipy | >= 1.10.0 | Scientific computation utilities |

## References

- Reynolds, C. W. (1987). "Flocks, herds and schools: A distributed behavioral model." *ACM SIGGRAPH Computer Graphics*, 21(4), 25-34.
- Khatib, O. (1986). "Real-time obstacle avoidance for manipulators and mobile robots." *International Journal of Robotics Research*, 5(1), 90-98.
- Olfati-Saber, R. (2006). "Flocking for multi-agent dynamic systems: Algorithms and theory." *IEEE Transactions on Automatic Control*, 51(3), 401-420.

## License

This project is provided for educational purposes as part of a Master 1 Robotics course.
