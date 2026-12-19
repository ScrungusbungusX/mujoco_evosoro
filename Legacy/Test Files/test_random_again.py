from morphology.generator import generate_random_robot

for seed in range(5):
    robot = generate_random_robot(
        cube_count=8,
        seed=seed,
    )

    print(f"\nSeed: {seed}")
    print(f"Voxels: {robot.voxel_count}")
    print(f"Materials: {robot.material_counts}")
    print(f"Connections: {len(robot.connections)}")

    for cube in robot.cubes:
        print(
            f"  ID {cube.cube_id}: "
            f"position={cube.grid_position}, "
            f"type={cube.voxel_type.value}, "
            f"young={cube.young}"
        )
