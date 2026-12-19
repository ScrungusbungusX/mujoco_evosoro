import math
import numpy as np
from controller.base_controller import BaseController
from morphology.cube import VoxelType

class CPGController(BaseController):
    def __init__(
        self,
        amplitude: float = 1.0,
        frequency: float = 1.0,
        phase_offset: float = 1.57,
        direction: str = "x",
        reverse: bool = False,
        direction_vector=None,
    ):
        if direction not in ("x", "y", "z"):
            raise ValueError("Direction must be x, y or z")

        self.amplitude = amplitude
        self.frequency = frequency
        self.phase_offset = phase_offset
        self.direction = direction
        self.reverse = reverse

        self.axis_index = {"x": 0, "y": 1, "z": 2}[direction]

        if direction_vector is None:
            self.direction_vector = None
        else:
            vector = np.asarray(direction_vector, dtype=float)

            if vector.shape != (3,):
                raise ValueError("direction_vector must contain 3 values")

            magnitude = np.linalg.norm(vector)

            if magnitude < 1e-8:
                raise ValueError("direction_vector cannot be zero")

            self.direction_vector = vector / magnitude

    def get_actions(self, time: float, robot) -> dict[int, float]:
        actions = {}
        active_cubes = robot.active_cubes

        if not active_cubes:
            return actions

        positions = [
            cube.grid_position[self.axis_index]
            for cube in active_cubes
        ]

        min_position = min(positions)

        direction_multiplier = -1.0 if self.reverse else 1.0

        for cube in active_cubes:
            position = cube.grid_position[self.axis_index]

            spatial_phase = (
                position - min_position
            ) * self.phase_offset

            amplitude = (
                cube.actuation_amplitude
                if cube.actuation_amplitude is not None
                else self.amplitude
            )

            frequency = (
                cube.actuation_frequency
                if cube.actuation_frequency is not None
                else self.frequency
            )

            individual_phase = (
                cube.actuation_phase
                if cube.actuation_phase is not None
                else 0.0
            )

            phase = (
                2.0 * math.pi * frequency * time
                + direction_multiplier * spatial_phase
                + individual_phase
            )

            activation = amplitude * math.sin(phase)
            actions[cube.cube_id] = max(
                -1.0,
                min(1.0, activation)
            )

        return actions
