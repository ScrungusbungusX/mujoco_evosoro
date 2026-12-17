import time
import numpy as np
from stable_baselines3 import PPO
from environment.morphology_env import MorphologyEnv
import csv
from pathlib import Path

def main():
    TRIALS = 50

    print("Loading trained PPO model...")

    model = PPO.load(
        "models/ppo_morphology",
        device="cpu",
    )

    env = MorphologyEnv()

    results = []

    try:
        observation, _ = env.reset()

        print("\nPredicting morphology...")
        action, _ = model.predict(
            observation,
            deterministic=True,
        )

        print(f"Selected action: {action}")
        print(f"Running {TRIALS} evaluation trials...\n")

        for trial in range(TRIALS):
            start_time = time.perf_counter()

            observation, _ = env.reset()

            # what minecraft enchantment table nonsense is this too
            _, reward, _, _, info = env.step(action)

            robot = env.last_robot

            dimensions = robot.cubes[0].dimensions

            print(f"  Dimensions: {dimensions}")

            elapsed = time.perf_counter() - start_time

            cube = robot.cubes[0]

            results.append({
                "displacement": info["displacement"],
                "average_speed": info["average_speed"],
                "fitness": reward,
                "cube_count": info["cube_count"],
                "simulation_time": elapsed,
                "generation_seed": info["generation_seed"],
                "dimensions": cube.dimensions,
                "stiffness": cube.young,
            })

            print(
                f"Trial {trial + 1:02d}: "
                f"Displacement={info['displacement']:.6f} m | "
                f"Speed={info['average_speed']:.6f} m/s | "
                f"Fitness={reward:.6f} | "
                f"Time={elapsed:.2f}s"
            )

        displacements = [
            result["displacement"] for result in results
        ]

        speeds = [
            result["average_speed"] for result in results
        ]

        fitnesses = [
            result["fitness"] for result in results
        ]

        print("\n========== PPO EVALUATION SUMMARY ==========")

        print(f"Selected action: {action}")
        print(f"Cube count: {results[0]['cube_count']}")

        print("\nDisplacement:")
        print(f"Mean: {np.mean(displacements):.6f} m")
        print(f"Std:  {np.std(displacements):.6f} m")
        print(f"Best: {np.max(displacements):.6f} m")
        print(f"Worst: {np.min(displacements):.6f} m")

        print("\nAverage speed:")
        print(f"Mean: {np.mean(speeds):.6f} m/s")
        print(f"Std:  {np.std(speeds):.6f} m/s")

        print("\nFitness:")
        print(f"Mean: {np.mean(fitnesses):.6f}")
        print(f"Std:  {np.std(fitnesses):.6f}")

        print(
            f"\nTotal evaluation time: "
            f"{sum(r['simulation_time'] for r in results):.2f}s"
        )

    finally:
        env.close()

    results_path = Path("results/ppo_evaluations.csv")
    results_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = results_path.exists()

    with results_path.open("a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "action",
                "generation_seed",
                "cube_count",
                "x_dimension",
                "y_dimension",
                "z_dimension",
                "stiffness",
                "displacement",
                "average_speed",
                "fitness",
                "simulation_time",
            ])

        for result in results:
            writer.writerow([
                str(action),
                result["generation_seed"],
                result["cube_count"],
                *result["dimensions"],
                result["stiffness"],
                result["displacement"],
                result["average_speed"],
                result["fitness"],
                result["simulation_time"],
            ])

if __name__ == "__main__":
    main()
