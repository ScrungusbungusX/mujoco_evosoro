from dataclasses import dataclass

@dataclass(frozen=True)
class MaterialConfig:
    # Physical and visual properties of a voxel material

    young: float
    poisson: float
    damping: float
    rgba: str

@dataclass(frozen=True)
class MorphologyConfig:
    # Shared physical and geometric morphology settings

    voxel_size: float = 0.3
    voxel_mass: float = 0.5

    mesh_count: tuple[int, int, int] = (4, 4, 4)

    collision_radius: float = 0.001
    contact_dimension: int = 3
    self_collision: str = "none"

    origin_position: tuple[float, float, float] = (
        0.0, 0.0, 0.5
    )   # Starts in the aim above the floor, gravity takes care of the rest

MATERIAL_PRESETS = {
    "structural": MaterialConfig(
        young=30000.0,
        # I cannot simulate a normal solid cube in a mesh
        # The next best thing is a flex cube with stiffness very high
        # so it's functionally identical
        poisson=0.2,
        damping=0.001,
        rgba="0.45 0.45 0.45 1",
    ),
    "soft": MaterialConfig(
        young=3500.0,
        poisson=0.2,
        damping=0.001,
        rgba="0.2 0.8 1.0 1",
    ),
    "active": MaterialConfig(
        young=3500.0,
        poisson=0.2,
        damping=0.001,
        rgba="1.0 0.35 0.15 1",
        # Only difference between active and soft is active has an actuator
    ),
}

DEFAULT_MORPHOLOGY = MorphologyConfig()
