import argparse
import json
import time
from pathlib import Path
import mujoco
import mujoco.viewer
import numpy as np
from evolution.genome import decode_genome
from morphology.xml_generator import generate_xml
from controller.actuation import VoxelActuator
from controller.cpg_controller import CPGController
from visualisation.voxel_visualiser import VoxelVisualiser

# Reuse config instead of manually defining everything
from config.simulation_config import DEFAULT_SIMULATION
from config.controller_config import DEFAULT_CPG
from config.actuation_config import DEFAULT_ACTUATION
from config.evaluation_config import DEFAULT_EVALUATION

TIMESTEP = DEFAULT_SIMULATION.timestep
SETTLE_TIME = DEFAULT_EVALUATION.settle_time
SIMULATION_DURATION = DEFAULT_EVALUATION.simulation_duration
FORCE_STRENGTH = DEFAULT_ACTUATION.force_strength
CPG_AMPLITUDE = DEFAULT_CPG.amplitude
CPG_FREQUENCY = DEFAULT_CPG.frequency
CPG_PHASE_OFFSET = DEFAULT_CPG.phase_offset
TARGET_DISTANCE = DEFAULT_EVALUATION.target_distance
SUCCESS_DISTANCE = DEFAULT_EVALUATION.success_distance
ACTION_REPEAT = DEFAULT_EVALUATION.trajectory_sample_interval

def get_robot_body_ids(model):
    # Return all robot bodies with mass
    return np.flatnonzero(model.body_mass > 0)

def get_robot_com(model, data, body_ids):
    # Calculate robot centre of mass

    masses = model.body_mass[body_ids]
    positions = data.xipos[body_ids]

    return np.average(
        positions,
        axis=0,
        weights=masses,
    )

def update_viewer_scene(viewer, robot_position, target_position):
    # Draw target marker and 'robot to target' connecting line
    if viewer is None or not viewer.is_running():
        return

    scene = viewer.user_scn

    mujoco.mjv_initGeom(
        scene.geoms[0],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([0.08, 0.0, 0.0]),
        target_position,
        np.eye(3).flatten(),
        np.array([0.1, 1.0, 0.2, 0.9]),
    )

    mujoco.mjv_connector(
        scene.geoms[1],
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        0.008,
        robot_position,
        target_position,
    )

    scene.geoms[1].rgba[:] = (1.0, 0.9, 0.1, 0.9)

    scene.ngeom = 2

def load_robot(genome_path):
    # Load a saved evolved genome and reconstruct its robot

    path = Path(genome_path)

    if not path.exists():
        raise FileNotFoundError(f"Genome not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        saved_data = json.load(file)

    genes = [
        {
            "position": tuple(voxel["position"]),
            "material": voxel["material"],
        }
        for voxel in saved_data["voxels"]
    ]

    robot = decode_genome(genes)

    print("\n LOADED EVOLVED MORPHOLOGY")
    print(f"Genome:       {path}")
    print(f"Fitness:      {saved_data.get('fitness', 'Unknown')}")
    print(f"Voxel count:  {robot.voxel_count}")
    print(f"Materials:    {robot.material_counts}")

    for cube in robot.cubes:
        print(
            f"Voxel {cube.cube_id}: "
            f"position={cube.grid_position}, "
            f"material={cube.voxel_type.value}"
        )

    return robot

def calculate_deformation(
    model,
    data,
    body_ids,
    initial_body_positions,
    initial_com,
):
    # Estimate internal deformation by subtracting global COM translation
    # This is an estimate, not a direct measurement of individual tetrahedral strain
    
    current_com = get_robot_com(model, data, body_ids)

    translation = current_com - initial_com

    relative_positions = (
        data.xipos[body_ids]
        - initial_body_positions
        - translation
    )

    deformation = np.linalg.norm(
        relative_positions,
        axis=1,
    )

    return deformation

def run_visualisation(
    robot,
    target_distance=TARGET_DISTANCE,
    duration=SIMULATION_DURATION,
    settle_time=SETTLE_TIME,
    force_strength=FORCE_STRENGTH,
    realtime=True,
    show_outlines=True,
):
    # Run an evolved morphology in MuJoCo with a live viewer

    print("\nGenerating MuJoCo model...")

    #xml = generate_xml(robot)
    xml = generate_xml(
        robot,
        #slope=False,
        slope = DEFAULT_SIMULATION.use_slope,
        rotation=0.0,
        heterogeneous=True,
    )

    model = mujoco.MjModel.from_xml_string(xml)
    model.opt.timestep = TIMESTEP

    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    body_ids = get_robot_body_ids(model)

    if len(body_ids) == 0:
        raise RuntimeError("No robot bodies found in MuJoCo model.")

    actuator = VoxelActuator(
        model,
        robot,
        force_strength=force_strength,
    )

    controller = CPGController(
        amplitude=CPG_AMPLITUDE,
        frequency=CPG_FREQUENCY,
        phase_offset=CPG_PHASE_OFFSET,
        direction="x",
    )

    print("MuJoCo model generated.")
    print(f"Simulation timestep: {TIMESTEP}")
    print(f"Actuator strength:   {force_strength}")
    print(f"CPG amplitude:       {CPG_AMPLITUDE}")
    print(f"CPG frequency:       {CPG_FREQUENCY}")

    viewer = None

    try:
        viewer = mujoco.viewer.launch_passive(model, data)

        visualiser = None

        if show_outlines:
            visualiser = VoxelVisualiser(
                model,
                robot,
                rotation=0.0,
            )

        # SETTLING PERIOD

        print(f"\nSettling robot for {settle_time:.2f} seconds...")

        settle_steps = int(settle_time / TIMESTEP)

        for step in range(settle_steps):

            if not viewer.is_running():
                print("Viewer closed during settling.")
                return

            data.xfrc_applied[:] = 0.0

            mujoco.mj_step(model, data)

            if step % ACTION_REPEAT == 0:

                robot_com = get_robot_com(
                    model,
                    data,
                    body_ids,
                )

                # Temporary target position for viewer
                temporary_target = (
                    robot_com
                    + np.array([target_distance, 0.0, 0.0])
                )

                update_viewer_scene(
                    viewer,
                    robot_com,
                    temporary_target,
                )

                if visualiser is not None:
                    visualiser.update(
                        viewer,
                        data,
                        start_index=2,
                    )

                viewer.sync()

                if realtime:
                    time.sleep(
                        ACTION_REPEAT * TIMESTEP
                    )

        # INITIALISE MEASUREMENTS

        start_position = get_robot_com(
            model,
            data,
            body_ids,
        ).copy()

        target_position = (
            start_position
            + np.array([target_distance, 0.0, 0.0])
        )

        initial_distance = np.linalg.norm(
            target_position - start_position
        )

        initial_body_positions = (
            data.xipos[body_ids].copy()
        )

        initial_com = start_position.copy()

        # Record the initial position for trajectory measurements
        trajectory = [
            start_position.copy()
        ]

        print("\n SIMULATION START")
        print(f"Initial COM:       {start_position}")
        print(f"Target:            {target_position}")
        print(f"Initial distance:  {initial_distance:.3f} m")
        print(f"Simulation time:   {duration:.2f} seconds")

        # ACTIVE SIMULATION

        total_steps = int(duration / TIMESTEP)

        total_activation = 0.0
        activation_samples = 0

        maximum_deformation = 0.0
        deformation_samples = []

        minimum_target_distance = float("inf")
        time_at_minimum_distance = 0.0

        start_wall_time = time.perf_counter()

        for step in range(total_steps):

            if not viewer.is_running():
                print("\nViewer closed. Ending simulation.")
                break

            step_start = time.perf_counter()

            # Clear external forces from the previous step
            data.xfrc_applied[:] = 0.0

            # Generate CPG activation for each active voxel
            actions = controller.get_actions(
                data.time,
                robot,
            )

            # Apply volumetric voxel actuation
            actuator.apply(data, actions)

            mujoco.mj_step(model, data)

            if actions:
                total_activation += np.mean(
                    np.abs(list(actions.values()))
                )
                activation_samples += 1

            # Update viewer and measurements periodically
            if step % ACTION_REPEAT == 0:

                current_com = get_robot_com(
                    model,
                    data,
                    body_ids,
                )

                current_distance = float(
                    np.linalg.norm(target_position - current_com)
                )

                if current_distance < minimum_target_distance:
                    minimum_target_distance = current_distance
                    time_at_minimum_distance = data.time

                distance = np.linalg.norm(
                    target_position - current_com
                )

                trajectory.append(
                    current_com.copy()
                )

                progress = initial_distance - distance

                deformation = calculate_deformation(
                    model,
                    data,
                    body_ids,
                    initial_body_positions,
                    initial_com,
                )

                if len(deformation) > 0:

                    maximum_deformation = max(
                        maximum_deformation,
                        float(np.max(deformation)),
                    )

                    deformation_samples.append(
                        float(np.mean(deformation))
                    )

                update_viewer_scene(
                    viewer,
                    current_com,
                    target_position,
                )

                if visualiser is not None:
                    visualiser.update(
                        viewer,
                        data,
                        start_index=2,
                    )

                viewer.sync()

                activation_text = np.array2string(
                    np.asarray(list(actions.values())),
                    precision=2,
                    suppress_small=True,
                )

                print(
                    f"\rTime: {data.time - settle_time:.2f}s | "
                    f"Distance: {distance:.3f}m | "
                    f"Progress: {progress:.3f}m | "
                    f"Activation: {activation_text}",
                    end="",
                    flush=True,
                )

                if realtime:

                    elapsed = (
                        time.perf_counter() - step_start
                    )

                    expected_duration = (
                        ACTION_REPEAT * TIMESTEP
                    )

                    time.sleep(
                        max(0.0, expected_duration - elapsed)
                    )

        # FINAL RESULTS


        # FINAL RESULTS

        final_position = get_robot_com(
            model,
            data,
            body_ids,
        )

        # Record final position
        trajectory.append(
            final_position.copy()
        )

        # Convert trajectory into a NumPy array
        trajectory = np.asarray(
            trajectory,
            dtype=float,
        )

        # Final distance and displacement
        final_distance = float(
            np.linalg.norm(
                target_position - final_position
            )
        )

        displacement_vector = (
            final_position - start_position
        )

        displacement = float(
            np.linalg.norm(displacement_vector)
        )

        target_progress = (
            initial_distance - final_distance
        )

        forward_displacement = float(
            displacement_vector[0]
        )

        lateral_displacement = float(
            displacement_vector[1]
        )

        # Movement between recorded positions
        movement = np.diff(
            trajectory,
            axis=0,
        )

        forward_changes = movement[:, 0]
        lateral_changes = movement[:, 1]

        # Forward and backward travel
        forward_travel = float(
            np.sum(np.abs(forward_changes))
        )

        forward_positive_travel = float(
            np.sum(
                np.maximum(forward_changes, 0.0)
            )
        )

        backward_travel = float(
            np.sum(
                np.maximum(-forward_changes, 0.0)
            )
        )

        # Lateral travel
        lateral_travel = float(
            np.sum(np.abs(lateral_changes))
        )

        # Total 3D path length
        path_length = float(
            np.sum(
                np.linalg.norm(
                    movement,
                    axis=1,
                )
            )
        )

        # Path efficiency
        path_efficiency = (
            displacement / path_length
            if path_length > 1e-8
            else 0.0
        )

        # Directional consistency
        direction_consistency = (
            forward_displacement / forward_travel
            if forward_travel > 1e-8
            else 0.0
        )

        # Lateral movement ratio
        lateral_ratio = (
            lateral_travel / path_length
            if path_length > 1e-8
            else 0.0
        )

        # Activation and deformation
        mean_activation = (
            total_activation / max(activation_samples, 1)
        )

        mean_deformation = (
            float(np.mean(deformation_samples))
            if deformation_samples
            else 0.0
        )

        # Success condition
        success = (
            final_distance <= SUCCESS_DISTANCE
        )

        wall_duration = (
            time.perf_counter() - start_wall_time
        )

        print("\n\n")
        print("EVOLVED MORPHOLOGY EVALUATION")

        print(f"Voxel count:          {robot.voxel_count}")
        print(f"Material counts:      {robot.material_counts}")

        print(f"\nInitial position:     {start_position}")
        print(f"Target position:      {target_position}")
        print(f"Final position:       {final_position}")

        print(f"\nInitial distance:     {initial_distance:.4f} m")
        print(f"Final distance:       {final_distance:.4f} m")
        print(f"Target progress:      {target_progress:.4f} m")
        print(f"Displacement:         {displacement:.4f} m")

        print(f"\nMean deformation:     {mean_deformation:.5f} m")
        print(f"Maximum deformation:  {maximum_deformation:.5f} m")
        print(f"Mean activation:      {mean_activation:.4f}")

        print(f"\nSimulation duration:  {data.time - settle_time:.3f} s")
        print(f"Wall-clock duration:  {wall_duration:.3f} s")

        print(f"\nForward displacement: {forward_displacement:.4f} m")
        print(f"Lateral displacement: {lateral_displacement:.4f} m")

        print(f"Forward travel:       {forward_travel:.4f} m")
        print(f"Backward travel:      {backward_travel:.4f} m")
        print(f"Lateral travel:       {lateral_travel:.4f} m")

        print(f"Path length:          {path_length:.4f} m")
        print(f"Path efficiency:      {path_efficiency:.4f}")
        print(f"Direction consistency:{direction_consistency:.4f}")
        print(f"Lateral ratio:        {lateral_ratio:.4f}")

        print(f"Closest target distance: {minimum_target_distance:.4f} m")
        print(f"Time of closest approach: {time_at_minimum_distance:.2f} s")

        print(
            f"\nRESULT: {'SUCCESS' if success else 'FAILED'}"
        )

        print("=" * 55)

        print("\nViewer will remain open until you close it.")

        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)

    finally:
        if viewer is not None:
            viewer.close()

def main():
    parser = argparse.ArgumentParser(
        description="Visualise an evolved MuJoCo voxel morphology."
    )

    parser.add_argument(
        "--genome",
        type=str,
        default="results/evolution/best_genome.json",
        help="Path to saved best_genome.json",
    )

    parser.add_argument(
        "--distance",
        type=float,
        default=TARGET_DISTANCE,
        help="Distance to target in metres.",
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=SIMULATION_DURATION,
        help="Active simulation duration in seconds.",
    )

    parser.add_argument(
        "--settle-time",
        type=float,
        default=SETTLE_TIME,
        help="Initial settling duration in seconds.",
    )

    parser.add_argument(
        "--force-strength",
        type=float,
        default=FORCE_STRENGTH,
    )

    parser.add_argument(
        "--fast",
        action="store_true",
        help="Disable real-time pacing.",
    )

    parser.add_argument(
        "--no-outlines",
        action="store_true",
        help="Disable voxel boundary rendering.",
    )

    args = parser.parse_args()

    robot = load_robot(args.genome)

    run_visualisation(
        robot,
        target_distance=args.distance,
        duration=args.duration,
        settle_time=args.settle_time,
        force_strength=args.force_strength,
        realtime=not args.fast,
        show_outlines=not args.no_outlines,
    )

if __name__ == "__main__":
    main()
