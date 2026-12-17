import random
from morphology.cube import Cube, MATERIAL_PRESETS
from morphology.robot import Robot
from morphology.validation import validate_robot

DIRECTIONS = [
    (1, 0, 0, "x"),
    (-1, 0, 0, "x"),
    (0, 1, 0, "y"),
    (0, -1, 0, "y"),
    (0, 0, 1, "z"),
    (0, 0, -1, "z"),
]   # You have forced my hand
    # Pray I do not alter it further

DEFAULT_MATERIAL_PROBABILITIES = {
    "structural": 0.2,
    "soft": 0.3,
    "active": 0.5,
}   # I probably shouldn't have done it this way
    # The idea was to STOP IT CREATING NOTHING BUT STRUCTURE CUBES
    # But also just to generally encourage something valid to train with

def validate_material_probabilities(probabilities):
    if set(probabilities) != set(MATERIAL_PRESETS):
        raise ValueError(
            "Material probabilities must contain exactly: "
            + ", ".join(MATERIAL_PRESETS)
        )

    if any(value < 0 for value in probabilities.values()):
        raise ValueError("Material probabilities cannot be negative.")

    total = sum(probabilities.values())

    if total <= 0:
        raise ValueError("Material probabilities must sum to more than zero.")

def generate_random_robot(
    cube_count=5,
    seed=None,
    start_position=(0.0, 0.0, 0.5),
    voxel_size=0.3,
    count=(4, 4, 4),
    mass=0.5,
    material_probabilities=None,
    max_attempts=2000,
):

    # Generate a connected voxel morphology
    # Each voxel receives a randomly selected material type
    # All voxels retain identical dimensions and mesh resolution

    if cube_count < 1:
        raise ValueError("A robot must contain at least one voxel.")

    if voxel_size <= 0:
        raise ValueError("Voxel size must be positive.")

    if any(value < 2 for value in count):
        raise ValueError("Each mesh grid dimension must be at least 2.")

    probabilities = (
        material_probabilities
        if material_probabilities is not None
        else DEFAULT_MATERIAL_PROBABILITIES
    )

    validate_material_probabilities(probabilities)

    rng = random.Random(seed)

    material_names = list(probabilities.keys())
    material_weights = list(probabilities.values())

    robot = Robot(
        voxel_size=voxel_size,
        start_position=tuple(start_position),
    )

    def create_voxel(cube_id, grid_position):
        voxel_type = rng.choices(
            material_names,
            weights=material_weights,
            k=1,
        )[0]

        return Cube(
            cube_id=cube_id,
            grid_position=tuple(grid_position),
            voxel_type=voxel_type,
            voxel_size=voxel_size,
            origin_position=tuple(start_position),
            count=count,
            mass=mass,
        )

    robot.add_cube(
        create_voxel(0, (0, 0, 0))
    )

    attempts = 0

    while robot.voxel_count < cube_count:
        attempts += 1

        if attempts > max_attempts:
            raise RuntimeError(
                f"Could only generate {robot.voxel_count} of "
                f"{cube_count} requested voxels."
            )

        parent = rng.choice(robot.cubes)
        dx, dy, dz, _ = rng.choice(DIRECTIONS)

        new_position = (
            parent.grid_position[0] + dx,
            parent.grid_position[1] + dy,
            parent.grid_position[2] + dz,
        )

        if robot.get_voxel_at(new_position) is not None:
            continue

        new_voxel = create_voxel(
            robot.voxel_count,
            new_position,
        )

        robot.add_cube(new_voxel)

        # Record all face connections to existing voxels
        for other in robot.cubes:
            if other.cube_id == new_voxel.cube_id:
                continue

            difference = tuple(
                new_voxel.grid_position[i] - other.grid_position[i]
                for i in range(3)
            )

            if sum(abs(value) for value in difference) != 1:
                continue

            connection_axis = "xyz"[
                next(
                    i for i, value in enumerate(difference)
                    if value != 0
                )
            ]

            robot.connect(
                other.cube_id,
                new_voxel.cube_id,
                connection_axis,
            )

    errors = validate_robot(robot)

    if errors:
        raise ValueError(
            "Generated invalid morphology:\n"
            + "\n".join(errors)
        )

    return robot
