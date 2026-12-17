import math
from morphology.cube import Cube, VoxelType
from morphology.robot import Robot
from controller.cpg_controller import CPGController

def create_test_robot():
    robot = Robot()

    robot.add_cube(
        Cube(
            cube_id=0,
            grid_position=(0, 0, 0),
            voxel_type=VoxelType.ACTIVE,
        )
    )

    robot.add_cube(
        Cube(
            cube_id=1,
            grid_position=(1, 0, 0),
            voxel_type=VoxelType.ACTIVE,
        )
    )

    robot.add_cube(
        Cube(
            cube_id=2,
            grid_position=(2, 0, 0),
            voxel_type=VoxelType.STRUCTURAL,
        )
    )

    robot.add_cube(
        Cube(
            cube_id=3,
            grid_position=(3, 0, 0),
            voxel_type=VoxelType.ACTIVE,
        )
    )

    return robot

def test_active_voxels_only():
    robot = create_test_robot()
    controller = CPGController()

    actions = controller.get_actions(0.5, robot)

    assert set(actions.keys()) == {0, 1, 3}
    assert 2 not in actions

    print("PASS: Only active voxels receive actions.")

def test_activation_range():
    robot = create_test_robot()
    controller = CPGController(amplitude=1.0)

    for time in (0.0, 0.25, 0.5, 0.75, 1.0):
        actions = controller.get_actions(time, robot)

        assert all(-1.0 <= value <= 1.0 for value in actions.values())

    print("PASS: Activation remains within [-1, 1].")

def test_spatial_phase_difference():
    robot = create_test_robot()

    controller = CPGController(
        amplitude=1.0,
        frequency=1.0,
        phase_offset=math.pi / 2,
        direction="x",
    )

    actions = controller.get_actions(0.0, robot)

    print("\nSpatial phase test:")
    for cube_id, activation in actions.items():
        print(f"Voxel {cube_id}: {activation:+.4f}")

    assert actions[0] != actions[1]

    print("PASS: Voxels receive different activations based on position.")

def test_reverse_direction():
    robot = create_test_robot()

    forward = CPGController(
        phase_offset=math.pi / 2,
        direction="x",
        reverse=False,
    )

    reverse = CPGController(
        phase_offset=math.pi / 2,
        direction="x",
        reverse=True,
    )

    forward_actions = forward.get_actions(0.0, robot)
    reverse_actions = reverse.get_actions(0.0, robot)

    print("\nDirection comparison:")
    for cube_id in forward_actions:
        print(
            f"Voxel {cube_id}: "
            f"forward={forward_actions[cube_id]:+.4f}, "
            f"reverse={reverse_actions[cube_id]:+.4f}"
        )

    assert forward_actions != reverse_actions

    print("PASS: Reversing the controller changes the activation pattern.")

def test_empty_robot():
    robot = Robot()
    controller = CPGController()

    assert controller.get_actions(0.0, robot) == {}

    print("PASS: Empty robot returns no actions.")

def test_global_amplitude():
    robot = create_test_robot()

    controller = CPGController(
        amplitude=0.8,
        frequency=1.0,
        phase_offset=math.pi / 2,
    )

    actions = controller.get_actions(0.25, robot)

    assert all(
        abs(value) <= 0.8 + 1e-9
        for value in actions.values()
    )

    print("PASS: Global amplitude controls activation strength.")

if __name__ == "__main__":
    test_active_voxels_only()
    test_activation_range()
    test_spatial_phase_difference()
    test_reverse_direction()
    test_empty_robot()
    test_global_amplitude()

    print("\nAll CPG controller tests passed.")
