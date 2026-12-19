from dataclasses import dataclass
from enum import Enum
from config.morphology_config import (
    DEFAULT_MORPHOLOGY,
    MATERIAL_PRESETS,
)   # Import config settings

class VoxelType(str, Enum):
    STRUCTURAL = "structural"
    SOFT = "soft"
    ACTIVE = "active"

@dataclass
class Cube:
    cube_id: int
    grid_position: tuple[int, int, int]

    voxel_type: VoxelType = VoxelType.SOFT
    voxel_size: float = DEFAULT_MORPHOLOGY.voxel_size

    origin_position: tuple[float, float, float] = (
        DEFAULT_MORPHOLOGY.origin_position)

    count: tuple[int, int, int] = (
        DEFAULT_MORPHOLOGY.mesh_count)

    mass: float = DEFAULT_MORPHOLOGY.voxel_mass
    radius: float = DEFAULT_MORPHOLOGY.collision_radius
    young: float | None = None
    poisson: float | None = None
    damping: float | None = None

    contact_dimension: int = (
        DEFAULT_MORPHOLOGY.contact_dimension)

    self_collision: str = (
        DEFAULT_MORPHOLOGY.self_collision)

    rgba: str | None = None

    actuation_amplitude: float | None = None
    actuation_frequency: float | None = None
    actuation_phase: float | None = None

    def __post_init__(self):
        self.voxel_type = VoxelType(self.voxel_type)
        preset = MATERIAL_PRESETS[self.voxel_type.value]

        if self.young is None:
            self.young = preset.young

        if self.poisson is None:
            self.poisson = preset.poisson

        if self.damping is None:
            self.damping = preset.damping

        if self.rgba is None:
            self.rgba = preset.rgba

    @property
    def actuation_enabled(self):
        return self.voxel_type == VoxelType.ACTIVE

    @property
    def position(self):
        return tuple(
            self.origin_position[i]
            + self.grid_position[i] * self.voxel_size
            for i in range(3)
        )

    @property
    def dimensions(self):
        return (self.voxel_size,) * 3

    @property
    def half_dimensions(self):
        return (self.voxel_size / 2,) * 3

    @property
    def spacing(self):
        return tuple(
            self.voxel_size / (self.count[i] - 1)
            for i in range(3)
        )

    @property
    def volume(self):
        return self.voxel_size ** 3
