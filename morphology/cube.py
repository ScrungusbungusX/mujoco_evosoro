from dataclasses import dataclass
from enum import Enum

class VoxelType(str, Enum):
    STRUCTURAL = "structural"
    SOFT = "soft"
    ACTIVE = "active"

# Its like the 20th time I'm in this file for an overhaul
# OKAYYYYY this is the new setup
# Because it requires to load the mesh in a specific way even the structure cube is flex
# So technically I can't load a solid cube but I can instead crank stiffness really high
# Essentially its just has actuator yes no, is soft yes no
MATERIAL_PRESETS = {
    "structural": {
        "young": 30000.0,
        "poisson": 0.2,
        "damping": 0.001,
        "rgba": "0.45 0.45 0.45 1",
    },
    "soft": {
        #"young": 4000.0,
        "young": 3500.0,
        "poisson": 0.2,
        "damping": 0.001,
        "rgba": "0.2 0.8 1.0 1",
    },
    "active": {
        "young": 3500.0,
        "poisson": 0.2,
        "damping": 0.001,
        "rgba": "1.0 0.35 0.15 1",
    },
}

@dataclass
class Cube:
    cube_id: int
    grid_position: tuple[int, int, int]

    #voxel_type: str = "soft"
    voxel_type: VoxelType = VoxelType.SOFT

    voxel_size: float = 0.3
    origin_position: tuple[float, float, float] = (0.0, 0.0, 0.5)

    count: tuple[int, int, int] = (4, 4, 4)

    mass: float = 0.5
    radius: float = 0.001

    young: float | None = None
    poisson: float | None = None
    damping: float | None = None

    contact_dimension: int = 3
    self_collision: str = "none"

    rgba: str | None = None

    # Actuation parameters
    actuation_amplitude: float | None = None
    actuation_frequency: float | None = None
    actuation_phase: float | None = None
    #actuation_amplitude: float = 0.05
    #actuation_frequency: float = 1.0
    #actuation_phase: float = 0.0

    def __post_init__(self):
        self.voxel_type = VoxelType(self.voxel_type)
        preset = MATERIAL_PRESETS[self.voxel_type.value]

        if self.young is None:
            self.young = preset["young"]

        if self.poisson is None:
            self.poisson = preset["poisson"]

        if self.damping is None:
            self.damping = preset["damping"]

        if self.rgba is None:
            self.rgba = preset["rgba"]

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
