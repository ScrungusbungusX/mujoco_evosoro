from morphology.cube import MATERIAL_PRESETS

def validate_robot(robot):
    errors = []

    if not robot.cubes:
        return ["Robot contains no voxels."]

    ids = [cube.cube_id for cube in robot.cubes]
    positions = [cube.grid_position for cube in robot.cubes]

    if len(ids) != len(set(ids)):
        errors.append("Duplicate voxel IDs detected.")

    if len(positions) != len(set(positions)):
        errors.append("Duplicate voxel grid positions detected.")

    valid_ids = set(ids)

    # If else if else if else if else if else if else
    # Deal with it
    for cube in robot.cubes:
        if cube.voxel_type not in MATERIAL_PRESETS:
            errors.append(
                f"Voxel {cube.cube_id} has invalid material type."
            )

        if cube.voxel_size <= 0:
            errors.append(
                f"Voxel {cube.cube_id} has invalid size."
            )

        if any(n < 2 for n in cube.count):
            errors.append(
                f"Voxel {cube.cube_id} has invalid mesh resolution."
            )

        # Normally I wouldn't separate brackets but this project
        # has so much going on in it I will have a mind melt if I don't
        if cube.voxel_size != robot.voxel_size:
            errors.append(
                f"Voxel {cube.cube_id} has inconsistent size."
            )

        if cube.mass <= 0:
            errors.append(
                f"Voxel {cube.cube_id} has invalid mass."
            )

        if cube.young <= 0:
            errors.append(
                f"Voxel {cube.cube_id} has invalid Young's modulus."
            )

        if not 0 <= cube.poisson < 0.5:
            errors.append(
                f"Voxel {cube.cube_id} has invalid Poisson's ratio."
            )

        if cube.damping < 0:
            errors.append(
                f"Voxel {cube.cube_id} has invalid damping."
            )

        if (
            cube.actuation_amplitude is not None
            and cube.actuation_amplitude < 0
        ):
            errors.append(
                f"Cube {cube.cube_id} has negative actuation amplitude."
            )

        if (
            cube.actuation_frequency is not None
            and cube.actuation_frequency <= 0
        ):
            errors.append(
                f"Cube {cube.cube_id} has invalid actuation frequency."
            )

    # Check that logical connections reference valid voxels
    for cube_a, cube_b, axis in robot.connections:
        if cube_a not in valid_ids or cube_b not in valid_ids:
            errors.append(
                f"Connection references invalid voxel: "
                f"{cube_a}, {cube_b}."
            )

        if axis not in ("x", "y", "z"):
            errors.append(
                f"Invalid connection axis: {axis}."
            )

    # Check face connectivity
    occupied = set(positions)

    if positions:
        visited = {positions[0]}
        stack = [positions[0]]

        directions = (
            (1, 0, 0), (-1, 0, 0),
            (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1),
        )

        while stack:
            current = stack.pop()

            for direction in directions:
                neighbour = tuple(
                    current[i] + direction[i]
                    for i in range(3)
                )

                if neighbour in occupied and neighbour not in visited:
                    visited.add(neighbour)
                    stack.append(neighbour)

        if len(visited) != len(occupied):
            errors.append(
                "Robot contains disconnected voxel groups."
            )

    return errors
