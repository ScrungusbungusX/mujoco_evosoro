from dataclasses import dataclass

@dataclass(frozen=True)
class SimulationConfig:
    # Default MuJoCo simulation and environment settings

    timestep: float = 0.01
    #timestep: float = 0.001
    integrator: str = "discrete"

    # Environment geometry
    use_slope: bool = False
    slope_angle: float = 10.0

    # Initial robot placement
    start_position: tuple[float, float, float] = (
        0.0, 0.0, 0.5
    )

DEFAULT_SIMULATION = SimulationConfig()
