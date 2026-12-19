import argparse
import csv
import os
import time
import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from environment.locomotion_env import LocomotionEnv
from visualisation.voxel_visualiser import VoxelVisualiser

# Normally you do want that path but Im reusing this file for other stuff
#MODEL_PATH = "models/ppo_locomotion"
MODEL_PATH = "results/ppo/models/ppo_target_direction"
OUTPUT_PATH = "results/locomotion_evaluation.csv"

EPISODES = 10
SUCCESS_DISTANCE = 0.15

def update_viewer_scene(viewer, env):
    if viewer is None or not viewer.is_running():
        return

    scene = viewer.user_scn

    robot_position = env.get_com()
    target_position = env.target_position

    # Keep the existing green target sphere
    mujoco.mjv_initGeom(
        scene.geoms[0],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([0.08, 0.0, 0.0]),
        target_position,
        np.eye(3).flatten(),
        np.array([0.1, 1.0, 0.2, 0.9]),
    )

    # Robot-to-target connecting line
    mujoco.mjv_connector(
        scene.geoms[1],
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        0.008,
        robot_position,
        target_position,
    )

    scene.geoms[1].rgba[:] = (1.0, 0.9, 0.1, 0.9)

    # Reserve the first two slots for target and connecting line
    scene.ngeom = 2

def update_overlay(viewer, episode, episodes, env, distance, progress, action):
    if viewer is None or not viewer.is_running():
        return

    activation_text = np.array2string(
        np.asarray(action),
        precision=2,
        suppress_small=True,
    )

    slope_text = (
        f"{env.episode_slope_angle:.2f} degrees"
        if env.episode_use_slope
        else "Disabled"
    )

    print(
        f"\rEpisode {episode}/{episodes} | "
        f"Distance: {distance:.3f} m | "
        f"Progress: {progress:.3f} m | "
        f"Slope: {slope_text} | "
        f"Yaw: {env.episode_yaw:.1f} | "
        f"Actions: {activation_text}",
        end="",
        flush=True,
    )

def evaluate(
    model,
    env,
    episodes=10,
    show_viewer=True,
    realtime=True,
):

    results = []

    # Only one viewer is created per process. Repeatedly opening and
    # closing viewers while rebuilding MuJoCo models can crash
    visual_episode = 0 if show_viewer else -1

    for episode in range(episodes):

        obs, info = env.reset()

        start_position = env.get_com().copy()
        target_position = env.target_position.copy()

        initial_distance = np.linalg.norm(
            target_position - start_position
        )

        episode_reward = 0.0
        steps = 0

        max_deformation = 0.0

        total_activation = np.zeros(
            env.action_space.shape[0]
        )

        activation_samples = 0

        terminated = False
        truncated = False

        viewer = None
        visualiser = None

        use_viewer = episode == visual_episode

        print(f"\n")
        print(f"EPISODE {episode + 1}/{episodes}")
        print(f"\n")

        print(f"Initial COM:       {start_position}")
        print(f"Target:            {target_position}")
        print(f"Initial distance:  {initial_distance:.3f} m")
        print(f"Slope enabled:     {info.get('slope_enabled', 'Unknown')}")
        print(f"Slope angle:       {info.get('slope_angle', 'Unknown')}")
        print(f"Starting yaw:      {info.get('starting_yaw', 'Unknown')}")

        if show_viewer and not use_viewer:
            print("Viewer disabled for this episode; running headlessly.")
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
                    deterministic=True,)

                obs, reward, terminated, truncated, info = env.step(action)

                episode_reward += reward
                steps += 1

                action = np.asarray(action).flatten()

                total_activation += np.abs(action)
                activation_samples += 1

                deformation = env.get_deformations()

                if len(deformation) > 0:
                    max_deformation = max(
                        max_deformation,
                        float(np.max(np.abs(deformation))),)

                distance = env.get_distance_to_target()
                progress = initial_distance - distance

                if viewer is not None:

                    if not viewer.is_running():
                        print("Viewer closed. Ending evaluation.")
                        terminated = True
                        break

                    update_viewer_scene(viewer, env)

                    visualiser.update(
                        viewer,
                        env.data,
                        start_index=2,
                    )

                    update_overlay(
                        viewer,
                        episode + 1,
                        episodes,
                        env,
                        distance,
                        progress,
                        action,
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

            final_position = env.get_com().copy()

            final_distance = np.linalg.norm(target_position - final_position)
            displacement_vector = (final_position - start_position)
            displacement = np.linalg.norm(displacement_vector)
            target_progress = (initial_distance - final_distance)
            mean_activation = (total_activation / max(activation_samples, 1))
            success = final_distance <= SUCCESS_DISTANCE

            active_duration = (
                steps
                * env.action_repeat
                * env.model.opt.timestep
            )

            result = {
                "episode": episode + 1,
                "success": success,

                "slope_enabled": info.get("slope_enabled"),
                "slope_angle": info.get("slope_angle"),
                "starting_yaw": info.get("starting_yaw"),

                "initial_x": start_position[0],
                "initial_y": start_position[1],
                "initial_z": start_position[2],

                "target_x": target_position[0],
                "target_y": target_position[1],
                "target_z": target_position[2],

                "final_x": final_position[0],
                "final_y": final_position[1],
                "final_z": final_position[2],

                "initial_distance": initial_distance,
                "final_distance": final_distance,
                "target_progress": target_progress,

                # Obsolete..?
                "displacement": displacement,
                "displacement_x": displacement_vector[0],
                "displacement_y": displacement_vector[1],
                "displacement_z": displacement_vector[2],

                "max_deformation": max_deformation,
                "mean_activation": np.mean(mean_activation),

                "steps": steps,
                "duration": active_duration,
                "episode_reward": episode_reward,
            }

            for i, activation in enumerate(mean_activation):
                result[f"actuator_{i}_mean"] = activation

            results.append(result)

            print(f"\nInitial distance:  {initial_distance:.3f} m")
            print(f"Final distance:    {final_distance:.3f} m")
            print(f"Target progress:   {target_progress:.3f} m")
            print(f"Displacement:      {displacement:.3f} m")
            print(f"Max deformation:   {max_deformation:.4f} m")
            print(f"Mean activation:   {np.mean(mean_activation):.3f}")
            print(f"Episode reward:    {episode_reward:.3f}")
            print(f"Steps:             {steps}")
            print(f"Duration:          {active_duration:.3f} s")
            print(f"Result:            {'SUCCESS' if success else 'FAILED'}")

        finally:
            if viewer is not None:
                viewer.close()

    return results

def save_results(results, path):
    if not results:
        print("No evaluation results to save.")
        return

    directory = os.path.dirname(path)

    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {path}")

def print_summary(results):
    if not results:
        return

    successes = sum(r["success"] for r in results)

    print("\n")
    print("EVALUATION SUMMARY")
    print("\n")

    print(f"Episodes:              {len(results)}")
    print(f"Successful episodes:   {successes}")
    print(
        f"Success rate:          "
        f"{successes / len(results) * 100:.1f}%"
    )

    metrics = [
        ("Target progress", "target_progress"),
        ("Final distance", "final_distance"),
        ("Displacement", "displacement"),
        ("Maximum deformation", "max_deformation"),
        ("Mean activation", "mean_activation"),
        ("Episode reward", "episode_reward"),
    ]

    for label, key in metrics:

        values = [r[key] for r in results]

        print(
            f"{label:24s} "
            f"Mean: {np.mean(values):8.4f} "
            f"Std: {np.std(values):8.4f}"
        )

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes",
        type=int,
        default=EPISODES,
    )

    parser.add_argument(
        "--no-viewer",
        action="store_true",
    )

    parser.add_argument(
        "--fast",
        action="store_true",
        help="Run without real-time pacing.",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_PATH,
    )

    args = parser.parse_args()

    print("Loading PPO model...")
    model = PPO.load(args.model, device="cpu")

    print("Creating locomotion environment...")
    #env = LocomotionEnv()

    env = LocomotionEnv(
        voxel_count=3,
        morphology_seed=42,
        force_strength=9.0,
        use_slope=False,
        randomize_slope=False,
        randomize_start=False,
        randomize_target=True,
        slope_angle_range=(0.0, 0.0),
        start_position_range=0.0,
        yaw_range=(0.0, 0.0),
        target_distance_range=(2.0, 2.0),
    )

    try:
        results = evaluate(
            model=model,
            env=env,
            episodes=args.episodes,
            show_viewer=not args.no_viewer,
            realtime=not args.fast,
        )

        save_results(results, OUTPUT_PATH)
        print_summary(results)

    finally:
        env.close()

if __name__ == "__main__":
    main()
