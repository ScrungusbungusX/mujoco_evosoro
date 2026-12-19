from dataclasses import dataclass
from morphology.cube import VoxelType

@dataclass(frozen=True)
class GenomeConfig:
    # Constraints applied to morphology genomes

    min_voxels: int = 2
    max_voxels: int = 8

    allowed_materials: tuple[VoxelType, ...] = (
        VoxelType.STRUCTURAL,
        VoxelType.SOFT,
        VoxelType.ACTIVE,
    )

    require_active_voxel: bool = True

DIRECTIONS = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)

DEFAULT_GENOME = GenomeConfig()
