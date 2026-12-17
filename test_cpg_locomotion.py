import argparse
import time
import mujoco
import mujoco.viewer
import numpy as np
from morphology.cube import Cube, VoxelType
from morphology.robot import Robot
from morphology.xml_generator import generate_xml
from controller.cpg_controller import CPGController
from controller.actuation import VoxelActuator

# Config
VOXEL_SIZE = 0.3
TIMESTEP = 0.001
SETTLE_TIME = 1.0
SIMULATION_DURATION = 5.0
FORCE_STRENGTH = 10.0
CPG_AMPLITUDE = 0.8
CPG_FREQUENCY = 1.0
CPG_PHASE_OFFSET = np.pi / 2
VIEWER_UPDATE_INTERVAL = 20

# Robot construction
def create_test_robot():
    robot = Robot(
        voxel_size=VOXEL_SIZE,
        start_position=(0.0, 0.0, 0.5),
    )

    # Three active voxels arranged along the X axis for now
    positions = [
        (0, 0, 0),
        (1, 0, 0),
        (2, 0, 0),
    ]

    for cube_id, position in enumerate(positions):
        cube = Cube(
            cube_id=cube_id,
            grid_position=position,
            voxel_type=VoxelType.ACTIVE,
            voxel_size=VOXEL_SIZE,
            count=(4, 4, 4),
            mass=0.5,
        )

        robot.add_cube(cube)

    # Connect adjacent voxels
    robot.connect(0, 1, "x")
    robot.connect(1, 2, "x")

    return robot

# Deformation measurements
def get_robot_body_ids(model):
    # Flex node bodies have mass distributed across them
    # Exclude world body (ID 0) and any zero-mass bodies
    return np.where(
        (model.body_mass > 0.0)
        & (np.arange(model.nbody) != 0)
    )[0]

def get_robot_com(model, data, body_ids):
    masses = model.body_mass[body_ids]
    positions = data.xipos[body_ids]

    total_mass = np.sum(masses)

    if total_mass <= 0:
        return np.zeros(3)

    return np.sum(
        positions * masses[:, None],
        axis=0,
    ) / total_mass

def get_deformations(data, body_ids, reference_positions):
    current_positions = data.xipos[body_ids]

    displacement = np.linalg.norm(
        current_positions - reference_positions,
        axis=1,
    )

    return displacement

# Simulation
def run_simulation(use_viewer=False):
    print("\nGenerating test robot...")

    robot = create_test_robot()

    print(f"Voxels: {robot.voxel_count}")
    print(f"Active voxels: {len(robot.active_cubes)}")

    # Generate the existing MuJoCo model
    xml = generate_xml(robot)

    model = mujoco.MjModel.from_xml_string(xml)
    model.opt.timestep = TIMESTEP

    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    # Initialise the shared actuator and controller
    actuator = VoxelActuator(
        model,
        robot,
        force_strength=FORCE_STRENGTH,
    )

    controller = CPGController(
        amplitude=CPG_AMPLITUDE,
        frequency=CPG_FREQUENCY,
        phase_offset=CPG_PHASE_OFFSET,
        direction="x",
    )

    body_ids = get_robot_body_ids(model)

    if len(body_ids) == 0:
        raise RuntimeError("No robot bodies with mass were found.")

    viewer = None
    try:
        if use_viewer:
            viewer = mujoco.viewer.launch_passive(
                model,
                data,
            )

        # Settling period
        print("\nSettling robot...")

        settle_steps = int(SETTLE_TIME / TIMESTEP)

        for step in range(settle_steps):
            data.xfrc_applied[:] = 0.0

            mujoco.mj_step(model, data)

            if viewer is not None:
                if not viewer.is_running():
                    break

                if step % VIEWER_UPDATE_INTERVAL == 0:
                    viewer.sync()
                    time.sleep(
                        TIMESTEP * VIEWER_UPDATE_INTERVAL
                    )

        if viewer is not None and not viewer.is_running():
            print("Viewer closed during settling.")
            return

        # Record the settled starting state
        reference_positions = data.xipos[body_ids].copy()

        initial_com = get_robot_com(
            model,
            data,
            body_ids,
        )

        print(f"Initial COM: {initial_com}")

        # Active locomotion
        print("\nStarting CPG locomotion...")

        simulation_steps = int(
            SIMULATION_DURATION / TIMESTEP
        )

        maximum_deformation = 0.0
        deformation_samples = []

        start_wall_time = time.time()

        for step in range(simulation_steps):

            if viewer is not None and not viewer.is_running():
                print("Viewer closed.")
                break

            # Generate activation values
            actions = controller.get_actions(
                data.time,
                robot,
            )

            # Clear forces from the previous timestep
            data.xfrc_applied[:] = 0.0

            # Apply active voxel forces
            actuator.apply(data, actions)

            # Advance physics
            mujoco.mj_step(model, data)

            # Measure deformation
            deformation = get_deformations(
                data,
                body_ids,
                reference_positions,
            )

            mean_deformation = float(np.mean(deformation))
            maximum_deformation = max(
                maximum_deformation,
                float(np.max(deformation)),
            )

            deformation_samples.append(mean_deformation)

            # Report progress every half-second
            if step % int(0.5 / TIMESTEP) == 0:

                current_com = get_robot_com(
                    model,
                    data,
                    body_ids,
                )

                displacement = np.linalg.norm(
                    current_com - initial_com
                )

                #displacement = np.linalg.norm(
                #    current_positions - reference_positions,
                #    axis=1,
                #)

                print(
                    f"Time: {data.time:.2f}s | "
                    f"Displacement: {displacement:.4f}m | "
                    f"Mean deformation: {mean_deformation:.4f}m"
                )

            # Update the interactive viewer
            if (
                viewer is not None
                and step % VIEWER_UPDATE_INTERVAL == 0
            ):
                viewer.sync()

                # Keep simulation approximately real-time
                time.sleep(
                    TIMESTEP * VIEWER_UPDATE_INTERVAL
                )

        # Results
        final_com = get_robot_com(
            model,
            data,
            body_ids,
        )

        displacement_vector = final_com - initial_com
        total_displacement = np.linalg.norm(
            displacement_vector
        )

        mean_deformation = (
            float(np.mean(deformation_samples))
            if deformation_samples
            else 0.0
        )

        print("\n")
        print("CPG LOCOMOTION RESULTS")
        print("\n")

        print(f"Initial COM:          {initial_com}")
        print(f"Final COM:            {final_com}")
        print(f"Displacement vector:  {displacement_vector}")
        print(f"Total displacement:   {total_displacement:.5f} m")
        print(f"Mean deformation:     {mean_deformation:.5f} m")
        print(f"Maximum deformation:  {maximum_deformation:.5f} m")
        print(f"Simulation time:      {data.time:.3f} s")
        print(f"Wall-clock time:      {time.time() - start_wall_time:.2f} s")

        print("\nActuator diagnostics:")
        actuator.print_diagnostics()

    finally:
        if viewer is not None:
            viewer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test CPG-controlled voxel locomotion in MuJoCo."
    )

    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Open the interactive MuJoCo viewer.",
    )

    args = parser.parse_args()

    run_simulation(use_viewer=args.viewer)
