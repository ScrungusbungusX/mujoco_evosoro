from dataclasses import dataclass

@dataclass(frozen=True)
class ActuationConfig:
    # Physical parameters for volumetric voxel actuation

    force_strength: float = 10.0  # kPa
    max_strain: float = 0.05

DEFAULT_ACTUATION = ActuationConfig()
