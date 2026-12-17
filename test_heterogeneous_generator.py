from collections import Counter
from morphology.generator import generate_random_robot
from morphology.xml_generator import generate_mesh

for seed in range(5):
    robot = generate_random_robot(
        cube_count=8,
        seed=seed,
    )

    materials = Counter(
        cube.voxel_type for cube in robot.cubes
    )

    print(f"\nSeed: {seed}")
    print(f"Voxels: {robot.voxel_count}")
    print(f"Materials: {dict(materials)}")
    print(f"Connections: {len(robot.connections)}")

    for cube in robot.cubes:
        print(
            f"  ID {cube.cube_id}: "
            f"position={cube.grid_position}, "
            f"type={cube.voxel_type}, "
            f"young={cube.young}, "
            f"active={cube.actuation_enabled}"
        )

    points, elements, vertex_map, element_map = generate_mesh(robot)

    print(robot.material_counts)
    print(robot.active_voxel_count)

    print(f"Mesh vertices: {len(points)}")
    print(f"Mesh tetrahedra: {len(elements)}")
    print("Mesh generation successful.")
