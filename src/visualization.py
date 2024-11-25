"""
Matplotlib-based visualization and animation for the swarm simulation.

Provides real-time rendering of agent positions, velocity vectors,
obstacle fields, waypoints, and trajectory trails using matplotlib's
animation framework.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
from typing import Optional, List

from src.swarm import Swarm
from src.environment import Environment
from src.navigation import WaypointManager


class SwarmVisualizer:
    """Real-time visualization of the swarm navigation simulation.

    Creates a matplotlib figure with animated agents, obstacles, and
    navigation waypoints. Supports optional display of perception
    radii and velocity vectors.

    Attributes:
        environment: The simulation environment to render.
        swarm: The swarm instance containing agents.
        waypoint_manager: Optional waypoint manager for goal display.
        config: Visualization configuration dictionary.
    """

    def __init__(
        self,
        environment: Environment,
        swarm: Swarm,
        waypoint_manager: Optional[WaypointManager] = None,
        config: Optional[dict] = None,
    ):
        self.environment = environment
        self.swarm = swarm
        self.waypoint_manager = waypoint_manager

        # Default configuration
        self.config = {
            "fps": 30,
            "trail_length": 15,
            "agent_size": 40,
            "obstacle_color": "#d62728",
            "agent_color": "#1f77b4",
            "goal_color": "#2ca02c",
            "show_perception": False,
            "show_velocity": True,
            "figsize": [12, 10],
        }
        if config is not None:
            self.config.update(config)

        self.fig = None
        self.ax = None
        self._agent_scatter = None
        self._velocity_quiver = None
        self._trail_lines = []
        self._goal_marker = None
        self._step_text = None

    def setup_figure(self) -> None:
        """Initialize the matplotlib figure, axes, and static elements."""
        self.fig, self.ax = plt.subplots(
            figsize=tuple(self.config["figsize"])
        )
        self.ax.set_xlim(0, self.environment.width)
        self.ax.set_ylim(0, self.environment.height)
        self.ax.set_aspect("equal")
        self.ax.set_xlabel("X Position (m)")
        self.ax.set_ylabel("Y Position (m)")
        self.ax.set_title("Swarm Navigation Simulator")
        self.ax.grid(True, alpha=0.3)

        # Draw obstacles as filled circles
        for obstacle in self.environment.obstacles:
            circle = Circle(
                obstacle.center,
                obstacle.radius,
                color=self.config["obstacle_color"],
                alpha=0.6,
                zorder=2,
            )
            self.ax.add_patch(circle)

        # Draw all waypoints as markers
        if self.waypoint_manager is not None:
            for i, wp in enumerate(self.waypoint_manager.waypoints):
                marker_style = "D" if i == 0 else "s"
                self.ax.plot(
                    wp[0], wp[1],
                    marker=marker_style,
                    color=self.config["goal_color"],
                    markersize=12,
                    alpha=0.5,
                    zorder=3,
                )
                self.ax.annotate(
                    f"WP{i}",
                    xy=(wp[0], wp[1]),
                    xytext=(5, 5),
                    textcoords="offset points",
                    fontsize=9,
                    color=self.config["goal_color"],
                )

        # Initialize agent scatter plot
        positions = self.swarm.get_positions()
        self._agent_scatter = self.ax.scatter(
            positions[:, 0],
            positions[:, 1],
            s=self.config["agent_size"],
            c=self.config["agent_color"],
            alpha=0.8,
            zorder=5,
            edgecolors="white",
            linewidth=0.5,
        )

        # Initialize velocity quiver
        if self.config["show_velocity"]:
            velocities = self.swarm.get_velocities()
            self._velocity_quiver = self.ax.quiver(
                positions[:, 0],
                positions[:, 1],
                velocities[:, 0],
                velocities[:, 1],
                color=self.config["agent_color"],
                alpha=0.5,
                scale=50,
                width=0.003,
                zorder=4,
            )

        # Initialize trail lines for each agent
        self._trail_lines = []
        for _ in self.swarm.agents:
            (line,) = self.ax.plot(
                [], [],
                color=self.config["agent_color"],
                alpha=0.2,
                linewidth=0.8,
                zorder=1,
            )
            self._trail_lines.append(line)

        # Active goal marker
        self._goal_marker = self.ax.plot(
            [], [],
            marker="*",
            color=self.config["goal_color"],
            markersize=18,
            zorder=6,
        )[0]

        # Step counter text
        self._step_text = self.ax.text(
            0.02, 0.98, "",
            transform=self.ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )

    def update_frame(self, step: int) -> list:
        """Update the visualization for a single animation frame.

        Args:
            step: Current simulation step number.

        Returns:
            List of updated matplotlib artists.
        """
        artists = []

        # Update agent positions
        positions = self.swarm.get_positions()
        self._agent_scatter.set_offsets(positions)
        artists.append(self._agent_scatter)

        # Update velocity arrows
        if self.config["show_velocity"] and self._velocity_quiver is not None:
            velocities = self.swarm.get_velocities()
            self._velocity_quiver.set_offsets(positions)
            self._velocity_quiver.set_UVC(velocities[:, 0], velocities[:, 1])
            artists.append(self._velocity_quiver)

        # Update trails
        trail_len = self.config["trail_length"]
        for i, agent in enumerate(self.swarm.agents):
            history = agent.position_history[-trail_len:]
            if len(history) > 1:
                trail = np.array(history)
                self._trail_lines[i].set_data(trail[:, 0], trail[:, 1])
            artists.append(self._trail_lines[i])

        # Update active goal marker
        if self.waypoint_manager and not self.waypoint_manager.is_complete:
            wp = self.waypoint_manager.current_waypoint
            self._goal_marker.set_data([wp[0]], [wp[1]])
        else:
            self._goal_marker.set_data([], [])
        artists.append(self._goal_marker)

        # Update step counter
        mean_speed = self.swarm.mean_speed()
        wp_idx = (
            self.waypoint_manager.current_index
            if self.waypoint_manager
            else 0
        )
        info_text = (
            f"Step: {step:5d}  |  "
            f"Avg Speed: {mean_speed:.2f} m/s  |  "
            f"Waypoint: {wp_idx}"
        )
        self._step_text.set_text(info_text)
        artists.append(self._step_text)

        return artists

    def create_animation(
        self,
        step_callback,
        num_frames: int = 1000,
        interval: Optional[int] = None,
    ) -> animation.FuncAnimation:
        """Create a matplotlib FuncAnimation for the simulation.

        Args:
            step_callback: Function called each frame to advance the simulation.
                           Signature: step_callback(frame_number) -> None
            num_frames: Total number of animation frames.
            interval: Delay between frames in milliseconds.

        Returns:
            A matplotlib FuncAnimation object.
        """
        if self.fig is None:
            self.setup_figure()

        if interval is None:
            interval = int(1000 / self.config["fps"])

        def animate(frame):
            step_callback(frame)
            return self.update_frame(frame)

        anim = animation.FuncAnimation(
            self.fig,
            animate,
            frames=num_frames,
            interval=interval,
            blit=True,
        )
        return anim

    def show(self) -> None:
        """Display the current state of the visualization (static)."""
        if self.fig is None:
            self.setup_figure()
            self.update_frame(0)
        plt.tight_layout()
        plt.show()

    def save_animation(
        self,
        anim: animation.FuncAnimation,
        filepath: str,
        writer: str = "pillow",
        dpi: int = 100,
    ) -> None:
        """Save an animation to a file.

        Args:
            anim: The FuncAnimation to save.
            filepath: Output file path (e.g., 'output.gif').
            writer: Animation writer ('pillow' for GIF, 'ffmpeg' for MP4).
            dpi: Resolution in dots per inch.
        """
        anim.save(filepath, writer=writer, dpi=dpi)
        print(f"Animation saved to {filepath}")
