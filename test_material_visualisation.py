import time
import mujoco
import mujoco.viewer
from morphology.cube import Cube, VoxelType
from morphology.robot import Robot
from morphology.xml_generator import generate_xml
from controller.voxel_visualiser import VoxelVisualiser

def create_test_robot():
    robot = Robot(
        voxel_size=0.3,
        start_position=(0.0, 0.0, 0.5)
    )

    materials = [
        VoxelType.STRUCTURAL,
        VoxelType.SOFT,
        VoxelType.ACTIVE,
        VoxelType.STRUCTURAL,
        VoxelType.ACTIVE,
        VoxelType.SOFT,
        VoxelType.STRUCTURAL,
        VoxelType.ACTIVE,
    ]

    positions = [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    ]

    for cube_id, (position, material) in enumerate(
        zip(positions, materials)
    ):
        cube = Cube(
            cube_id=cube_id,
            grid_position=position,
            voxel_type=material,
        )
        robot.add_cube(cube)

    # Establish face connections
    for i, cube_a in enumerate(robot.cubes):
        for cube_b in robot.cubes[i + 1:]:
            dx = cube_b.grid_position[0] - cube_a.grid_position[0]
            dy = cube_b.grid_position[1] - cube_a.grid_position[1]
            dz = cube_b.grid_position[2] - cube_a.grid_position[2]

            if abs(dx) + abs(dy) + abs(dz) == 1:
                axis = (
                    "x" if dx else
                    "y" if dy else
                    "z"
                )
                robot.connect(cube_a.cube_id, cube_b.cube_id, axis)

    return robot

def main():
    robot = create_test_robot()

    print("=== MATERIAL VISUALISATION TEST ===")

    for cube in robot.cubes:
        print(
            f"Voxel {cube.cube_id}: "
            f"position={cube.grid_position}, "
            f"type={cube.voxel_type.value}, "
            f"young={cube.young}, "
            f"active={cube.actuation_enabled}"
        )

    print(f"\nVoxels: {robot.voxel_count}")
    print(f"Connections: {len(robot.connections)}")

    xml = generate_xml(robot, slope=False)

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    visualiser = VoxelVisualiser(model, robot)

    print("\nOpening viewer...")
    print("Check that all eight voxel boundaries are visible.")
    print("Press Ctrl+C to close.")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)

            visualiser.update(viewer, data)

            viewer.sync()
            time.sleep(0.001)

if __name__ == "__main__":
    main()
