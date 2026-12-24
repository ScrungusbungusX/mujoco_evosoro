import argparse
import csv
import time
import torch
from pathlib import Path
import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from environment.locomotion_env import LocomotionEnv
from environment.morphology_sampler import MorphologySampler
from visualisation.voxel_visualiser import VoxelVisualiser
from config.actuation_config import DEFAULT_ACTUATION

SHOW_VIEWER = False

MODEL_PATH = "results/ppo/models/ppo_parallel_morphology"
OUTPUT_PATH = "results/ppo/evaluations/ppo_parallel_morphology.csv"

PAUSE_BETWEEN_EPISODES = False
EPISODES = 10
SUCCESS_DISTANCE = 0.15

# Diagnostic threshold, not a definitive definition of falling over
TIP_ANGLE_THRESHOLD = 45.0

def update_viewer_scene(viewer, env):
    if viewer is None or not viewer.is_running():
        return

    scene = viewer.user_scn

    robot_position = env.get_com()
    target_position = env.target_position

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

def print_morphology(robot):
    print("\nMORPHOLOGY STRUCTURE")

    for cube in robot.cubes:
        print(
            f"Voxel {cube.cube_id}: "
            f"position={cube.grid_position}, "
            f"material={cube.voxel_type.value}"
        )

    print("\nCONNECTIONS")

    for connection in robot.connections:
        print(connection)

def get_flex_positions(data):
    # Return a copy of all current Flex vertex positions
    return np.asarray(data.flexvert_xpos).reshape(-1, 3).copy()

def estimate_body_orientation(reference_positions, current_positions):
    
    # Estimate the overall rotation of the Flex mesh
    # Returns roll, pitch, yaw, tilt_angle
    # All angles are in degrees and measured relative to the initial pose

    reference = np.asarray(reference_positions)
    current = np.asarray(current_positions)

    if (
        reference.shape != current.shape
        or reference.ndim != 2
        or reference.shape[0] < 3
    ):
        return np.full(4, np.nan)

    # Remove translation before calculating rotation
    reference_centered = reference - np.mean(reference, axis=0)
    current_centered = current - np.mean(current, axis=0)

    # Calculate best-fit rotation
    covariance = reference_centered.T @ current_centered

    try:
        u, _, vt = np.linalg.svd(covariance)
    except np.linalg.LinAlgError:
        return np.full(4, np.nan)

    rotation = u @ vt

    # Ensure a proper rotation rather than a reflection
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt

    # Extract Euler angles using the ZYX convention
    pitch = np.arcsin(
        np.clip(-rotation[2, 0], -1.0, 1.0)
    )

    if abs(np.cos(pitch)) > 1e-6:
        roll = np.arctan2(
            rotation[2, 1],
            rotation[2, 2],
        )

        yaw = np.arctan2(
            rotation[1, 0],
            rotation[0, 0],
        )
    else:
        roll = np.arctan2(
            -rotation[1, 2],
            rotation[1, 1],
        )

        yaw = 0.0

    # Overall tilt away from the original vertical axis
    tilt = np.arccos(
        np.clip(rotation[2, 2], -1.0, 1.0)
    )

    return np.degrees([
        roll,
        pitch,
        yaw,
        tilt,
    ])

def get_target_displacement_components(
    displacement,
    start_position,
    target_position,
):
    # Resolve horizontal displacement into target-directed and lateral components

    target_vector = (
        target_position[:2] - start_position[:2]
    )

    target_length = np.linalg.norm(target_vector)

    horizontal_displacement = displacement[:2]

    if target_length < 1e-8:
        return np.nan, np.nan

    target_direction = target_vector / target_length

    lateral_direction = np.array([
        -target_direction[1],
        target_direction[0],
    ])

    target_axis_displacement = np.dot(
        horizontal_displacement,
        target_direction,
    )

    lateral_displacement = np.dot(
        horizontal_displacement,
        lateral_direction,
    )

    return (
        float(target_axis_displacement),
        float(lateral_displacement),
    )

def evaluate(
    model,
    env,
    sampler,
    episodes=10,
    show_viewer=False,
    realtime=True,
):
    results = []

    for episode in range(episodes):
        obs, info = env.reset()

        episode_locomotion_discovered = False

        robot = env.robot

        start_position = env.get_com().copy()
        target_position = env.target_position.copy()

        initial_distance = np.linalg.norm(
            target_position - start_position
        )

        # Initial Flex mesh configuration
        reference_flex_positions = get_flex_positions(env.data)

        # Orientation measurements
        max_roll = 0.0
        max_pitch = 0.0
        max_tilt = 0.0

        initial_orientation = np.zeros(4)
        final_orientation = np.zeros(4)

        # COM height measurements
        initial_com_height = float(start_position[2])
        max_com_height = initial_com_height
        min_com_height = initial_com_height

        episode_reward = 0.0
        steps = 0
        max_deformation = 0.0

        total_activation = np.zeros(
            env.active_voxel_count,
            dtype=np.float64,
        )

        activation_samples = 0
        terminated = False
        truncated = False
        viewer = None
        visualiser = None
        use_viewer = show_viewer

        material_counts = robot.material_counts.copy()

        print(f"\nEPISODE {episode + 1}/{episodes}")
        print(f"Morphology seed: {sampler.last_seed}")
        print(f"Voxels: {robot.voxel_count}")
        print(f"Active voxels: {robot.active_voxel_count}")
        print(f"Materials: {material_counts}")
        print(f"Initial distance: {initial_distance:.3f} m")

        print_morphology(robot)

        try:
            if use_viewer:
                viewer = mujoco.viewer.launch_passive(
                    env.model,
                    env.data,
                )

                visualiser = VoxelVisualiser(
                    env.model,
                    env.robot,
                    rotation=env.episode_yaw,
                )

                update_viewer_scene(viewer, env)

                visualiser.update(
                    viewer,
                    env.data,
                    start_index=2,
                )

                viewer.sync()

            while not (terminated or truncated):
                step_start = time.perf_counter()

                action, _ = model.predict(
                    obs,
                    deterministic=True,
                )

                action = np.asarray(action).flatten()

                #print("\nPPO ACTIONS")

                for cube_id, slot in zip(
                    env.active_voxel_ids,
                    env.active_voxel_slots,
                ):
                    #print(
                    #    f"Voxel {cube_id}: "
                    #    f"action={action[slot]:+.4f}"
                    #)

                obs, reward, terminated, truncated, info = env.step(
                    action
                )

                episode_locomotion_discovered = (
                    episode_locomotion_discovered
                    or info.get("locomotion_discovered", False)
                )

                #if steps % 5 == 0:
                #    print(
                #        f"\nStep {steps + 1:03d} | "
                #        f"Time: {env.data.time:.2f}s | "
                #        f"Distance: {info['distance']:.3f}m | "
                #        f"Progress: {info['progress']:+.4f}m | "
                #        f"Applied force: {info['applied_force']:.3f}N"
                #    )

                #    for cube_id, values in info[
                #        "actuator_diagnostics"
                #    ].items():
                #        print(
                #            f"  Voxel {cube_id}: "
                #            f"activation={values['activation']:+.3f} | "
                #            f"pressure={values['pressure']:+.2f}Pa | "
                #            f"strain={values['volume_strain']:+.5f} | "
                #            f"target={values['target_strain']:+.5f} | "
                #            f"force={values['force_magnitude']:.3f}N | "
                #            f"inverted={values['inverted_tetrahedra']}"
                #        )

                episode_reward += float(reward)
                steps += 1

                # Measure activation only for existing active voxels
                active_actions = action[env.active_voxel_slots]

                total_activation += np.abs(active_actions)
                activation_samples += 1

                # Deformation
                deformation = env.get_deformations()

                if len(deformation) > 0:
                    max_deformation = max(
                        max_deformation,
                        float(np.max(np.abs(deformation))),
                    )

                # COM height
                current_com = env.get_com()

                current_height = float(current_com[2])

                max_com_height = max(
                    max_com_height,
                    current_height,
                )

                min_com_height = min(
                    min_com_height,
                    current_height,
                )

                # Overall body orientation
                orientation = estimate_body_orientation(
                    reference_flex_positions,
                    get_flex_positions(env.data),
                )

                if np.all(np.isfinite(orientation)):
                    roll, pitch, yaw, tilt = orientation

                    max_roll = max(
                        max_roll,
                        abs(float(roll)),
                    )

                    max_pitch = max(
                        max_pitch,
                        abs(float(pitch)),
                    )

                    max_tilt = max(
                        max_tilt,
                        float(tilt),
                    )

                    final_orientation = orientation.copy()

                if viewer is not None:
                    if not viewer.is_running():
                        print("Viewer closed.")
                        terminated = True
                        break

                    update_viewer_scene(viewer, env)

                    visualiser.update(
                        viewer,
                        env.data,
                        start_index=2,
                    )

                    viewer.sync()

                    if realtime:
                        elapsed = time.perf_counter() - step_start

                        action_duration = (
                            env.action_repeat
                            * env.model.opt.timestep
                        )

                        time.sleep(
                            max(0.0, action_duration - elapsed)
                        )

            # Final measurements
            final_position = env.get_com().copy()

            final_distance = np.linalg.norm(
                target_position - final_position
            )

            displacement_vector = (
                final_position - start_position
            )

            displacement = np.linalg.norm(
                displacement_vector
            )

            horizontal_displacement = np.linalg.norm(
                displacement_vector[:2]
            )

            vertical_displacement = float(
                displacement_vector[2]
            )

            target_progress = (
                initial_distance - final_distance
            )

            target_axis_displacement, lateral_displacement = (
                get_target_displacement_components(
                    displacement_vector,
                    start_position,
                    target_position,
                )
            )

            mean_activation = (
                total_activation / max(activation_samples, 1)
            )

            success = final_distance <= SUCCESS_DISTANCE

            active_duration = (
                steps
                * env.action_repeat
                * env.model.opt.timestep
            )

            tilt_threshold_exceeded = (
                max_tilt >= TIP_ANGLE_THRESHOLD
            )

            actuator_results = {
                f"voxel_{cube_id}_mean_activation": float(value)
                for cube_id, value in zip(
                    env.active_voxel_ids,
                    mean_activation,
                )
            }

            result = {
                "episode": episode + 1,
                "morphology_seed": sampler.last_seed,
                "voxel_count": robot.voxel_count,
                "active_voxel_count": robot.active_voxel_count,
                "structural_voxel_count": robot.structural_voxel_count,
                "soft_voxel_count": robot.soft_voxel_count,
                "success": success,
                "locomotion_discovered": episode_locomotion_discovered,

                # Target movement
                "initial_distance": initial_distance,
                "final_distance": final_distance,
                "target_progress": target_progress,
                "net_progress": float(
                    info.get("net_progress", target_progress)
                ),

                # Overall displacement
                "displacement": displacement,
                "horizontal_displacement": horizontal_displacement,
                "vertical_displacement": vertical_displacement,

                "displacement_x": displacement_vector[0],
                "displacement_y": displacement_vector[1],
                "displacement_z": displacement_vector[2],

                # Directional movement
                "target_axis_displacement": target_axis_displacement,
                "lateral_displacement": lateral_displacement,

                # Body orientation
                "initial_roll": initial_orientation[0],
                "initial_pitch": initial_orientation[1],
                "initial_yaw": initial_orientation[2],
                "final_roll": final_orientation[0],
                "final_pitch": final_orientation[1],
                "final_yaw": final_orientation[2],
                "max_roll": max_roll,
                "max_pitch": max_pitch,
                "max_tilt": max_tilt,
                "tilt_threshold_exceeded": tilt_threshold_exceeded,

                # COM height
                "initial_com_height": initial_com_height,
                "final_com_height": float(final_position[2]),
                "max_com_height": max_com_height,
                "min_com_height": min_com_height,
                "vertical_com_range": (
                    max_com_height - min_com_height
                ),

                # Existing measurements
                "max_deformation": max_deformation,
                "mean_activation": float(np.mean(mean_activation)),
                "steps": steps,
                "duration": active_duration,
                "episode_reward": episode_reward,
            }

            result.update(actuator_results)
            results.append(result)

            print("\n EPISODE RESULTS")

            print(f"Final distance: {final_distance:.3f} m")
            print(f"Target progress: {target_progress:+.3f} m")

            print(
                f"Displacement: {displacement:.3f} m "
                f"(horizontal={horizontal_displacement:.3f} m, "
                f"vertical={vertical_displacement:+.3f} m)"
            )

            print(
                f"Target-directed displacement: "
                f"{target_axis_displacement:+.3f} m"
            )

            print(
                f"Lateral displacement: "
                f"{lateral_displacement:+.3f} m"
            )

            print(
                f"Final orientation: "
                f"Roll={final_orientation[0]:+.1f}°, "
                f"Pitch={final_orientation[1]:+.1f}°, "
                f"Yaw={final_orientation[2]:+.1f}°"
            )

            print(
                f"Maximum tilt: {max_tilt:.1f}°"
            )

            print(
                f"COM height: "
                f"{initial_com_height:.3f} m -> "
                f"{final_position[2]:.3f} m"
            )

            print(
                f"Maximum COM height: {max_com_height:.3f} m"
            )

            print(
                f"Mean activation: {np.mean(mean_activation):.3f}"
            )

            print(f"Reward: {episode_reward:.3f}")

            print(
                f"Result: {'SUCCESS' if success else 'FAILED'}"
            )

            if tilt_threshold_exceeded:
                print(
                    f"WARNING: Maximum tilt exceeded "
                    f"{TIP_ANGLE_THRESHOLD:.0f}°"
                )

            if use_viewer and episode < episodes - 1:
                if PAUSE_BETWEEN_EPISODES:
                    input(
                        "Press Enter to inspect the next morphology..."
                    )

        finally:
            if viewer is not None:
                viewer.close()

    return results

def save_results(results, path):
    if not results:
        print("No evaluation results to save.")
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(dict.fromkeys(
        key
        for result in results
        for key in result.keys()
    ))

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="raise",
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {path}")

def print_summary(results):
    if not results:
        return

    successes = sum(result["success"] for result in results)

    print("\n EVALUATION SUMMARY")

    print(f"Episodes: {len(results)}")
    print(f"Successful: {successes}")
    print(f"Success rate: {successes / len(results) * 100:.1f}%")

    metrics = [
        "target_progress",
        "target_axis_displacement",
        "lateral_displacement",
        "final_distance",
        "displacement",
        "horizontal_displacement",
        "vertical_displacement",
        "max_deformation",
        "mean_activation",
        "max_tilt",
        "max_com_height",
        "vertical_com_range",
        "episode_reward",
        "net_progress",
    ]

    for key in metrics:
        values = np.asarray(
            [result[key] for result in results],
            dtype=np.float64,
        )

        print(
            f"{key:28s} "
            f"Mean: {np.nanmean(values):8.4f} "
            f"Std: {np.nanstd(values):8.4f}"
        )

    tipped = sum(
        result["tilt_threshold_exceeded"]
        for result in results
    )

    print(
        f"\nEpisodes exceeding {TIP_ANGLE_THRESHOLD:.0f}° tilt: "
        f"{tipped}/{len(results)} "
        f"({tipped / len(results) * 100:.1f}%)"
    )

    discovered = sum(
        result["locomotion_discovered"]
        for result in results
    )

    print(
        f"Locomotion discovered: {discovered}/{len(results)} "
        f"({discovered / len(results) * 100:.1f}%)"
    )

    print("\n RESULTS BY MORPHOLOGY SIZE")

    sizes = sorted(
        set(result["voxel_count"] for result in results)
    )

    for size in sizes:
        group = [
            result
            for result in results
            if result["voxel_count"] == size
        ]

        success_rate = (
            sum(result["success"] for result in group)
            / len(group)
            * 100
        )

        mean_progress = np.mean([
            result["target_progress"]
            for result in group
        ])

        mean_displacement = np.mean([
            result["horizontal_displacement"]
            for result in group
        ])

        mean_tilt = np.mean([
            result["max_tilt"]
            for result in group
        ])

        print(
            f"{size} voxels | "
            f"Episodes: {len(group)} | "
            f"Success: {success_rate:.1f}% | "
            f"Progress: {mean_progress:+.3f} m | "
            f"Horizontal movement: {mean_displacement:.3f} m | "
            f"Max tilt: {mean_tilt:.1f}°"
        )

def select_device(requested="auto"):
    gpu_available = torch.cuda.is_available()
    # If you really wanted you could create a cpu venv
    # and a separate cuda venv then load them up manually
    # or you could just shove this in and it's easier

    if requested == "auto":
        device = "cuda" if gpu_available else "cpu"
    else:
        device = requested

    if device == "cuda" and not gpu_available:
        raise RuntimeError(
            "GPU requested, but PyTorch cannot access a CUDA/ROCm device."
        )

    print(f"\n COMPUTE DEVICE")
    print(f"PyTorch version: {torch.__version__}")

    if torch.version.hip is not None:
        print(f"Backend: ROCm (HIP {torch.version.hip})")
    elif torch.version.cuda is not None:
        print(f"Backend: CUDA ({torch.version.cuda})")
    else:
        print("Backend: CPU build")

    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU")

    return device

def load_ppo_model(model_path, device):
    # ROCm workaround: avoid the OpenBLAS QR operation during policy construction
    # Checkpoint weights replace initialised weights
    is_rocm = torch.version.hip is not None

    if is_rocm:
        original_orthogonal = torch.nn.init.orthogonal_

        try:
            torch.nn.init.orthogonal_ = (
                lambda tensor, *args, **kwargs: tensor
            )

            model = PPO.load(model_path, device=device)

        finally:
            torch.nn.init.orthogonal_ = original_orthogonal

    else:
        model = PPO.load(model_path, device=device)

    return model

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        type=int,
        default=EPISODES,
    )

    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Enable the MuJoCo viewer.",
    )

    parser.add_argument(
        "--fast",
        action="store_true",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_PATH,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Compute device for PPO inference (default: auto).",
    )

    args = parser.parse_args()

    device = select_device(args.device)

    print("\nLoading PPO model...")
    model = load_ppo_model(args.model, device)

    print("PPO model loaded successfully.")

    print("Creating morphology sampler...")
    sampler = MorphologySampler(seed=10_000)

    print("Creating locomotion environment...")

    env = LocomotionEnv(
        morphology_sampler=sampler,

        force_strength=DEFAULT_ACTUATION.force_strength,

        use_slope=False,
        randomize_slope=False,
        randomize_start=False,
        randomize_target=True,

        start_position_range=0.0,
        yaw_range=(0.0, 0.0),
        target_distance_range=(2.0, 2.0),
    )

    try:
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError(
                f"Model observation space "
                f"{model.observation_space.shape} "
                f"does not match environment "
                f"{env.observation_space.shape}."
            )

        if model.action_space.shape != env.action_space.shape:
            raise ValueError(
                f"Model action space "
                f"{model.action_space.shape} "
                f"does not match environment "
                f"{env.action_space.shape}."
            )

        results = evaluate(
            model=model,
            env=env,
            sampler=sampler,
            episodes=args.episodes,
            show_viewer=SHOW_VIEWER or args.viewer,
            realtime=not args.fast,
        )

        save_results(results, OUTPUT_PATH)
        print_summary(results)

    finally:
        env.close()

if __name__ == "__main__":
    main()
