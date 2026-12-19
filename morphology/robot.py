from dataclasses import dataclass, field
from collections import Counter
from morphology.cube import Cube, VoxelType
from config.morphology_config import DEFAULT_MORPHOLOGY

@dataclass
class Robot:
    voxel_size: float = DEFAULT_MORPHOLOGY.voxel_size

    start_position: tuple[float, float, float] = (
        DEFAULT_MORPHOLOGY.origin_position)

    cubes: list[Cube] = field(default_factory=list)
    connections: list[tuple[int, int, str]] = field(default_factory=list)

    def add_cube(self, cube: Cube):
        if any(c.cube_id == cube.cube_id for c in self.cubes):
            raise ValueError(f"Duplicate voxel ID: {cube.cube_id}")

        if any(c.grid_position == cube.grid_position for c in self.cubes):
            raise ValueError(
                f"Grid position already occupied: {cube.grid_position}"
            )

        self.cubes.append(cube)

    def connect(self, cube_a: int, cube_b: int, axis: str):
        if axis not in ("x", "y", "z"):
            raise ValueError("Connection axis must be x, y or z")

        if cube_a == cube_b:
            raise ValueError("A voxel cannot connect to itself")

        self.get_cube(cube_a)
        self.get_cube(cube_b)

        connection = (cube_a, cube_b, axis)
        reverse = (cube_b, cube_a, axis)

        if connection not in self.connections and reverse not in self.connections:
            self.connections.append(connection)

    def get_cube(self, cube_id: int) -> Cube:
        for cube in self.cubes:
            if cube.cube_id == cube_id:
                return cube

        raise ValueError(f"Voxel {cube_id} does not exist")

    def get_voxel_at(self, grid_position):
        for cube in self.cubes:
            if cube.grid_position == tuple(grid_position):
                return cube

        return None

    @property
    def material_counts(self):
        return {
            voxel_type.value: sum(
                cube.voxel_type == voxel_type
                for cube in self.cubes
            )
            for voxel_type in VoxelType
        }

    @property
    def active_voxel_count(self):
        return self.material_counts["active"]

    @property
    def structural_voxel_count(self):
        return self.material_counts["structural"]

    @property
    def soft_voxel_count(self):
        return self.material_counts["soft"]

    @property
    def active_cubes(self):
        return [
            cube for cube in self.cubes
            if cube.actuation_enabled
        ]

    @property
    def structural_cubes(self):
        return [
            cube for cube in self.cubes
            if cube.voxel_type == VoxelType.STRUCTURAL
        ]

    @property
    def soft_cubes(self):
        return [
            cube for cube in self.cubes
            if cube.voxel_type == VoxelType.SOFT
        ]

    @property
    def voxel_count(self):
        return len(self.cubes)
