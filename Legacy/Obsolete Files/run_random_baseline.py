import csv
import json
import time
from pathlib import Path
import numpy as np
from environment.morphology_env import MorphologyEnv

TRIALS = 50
BASE_SEED = 42
OUTPUT_FILE = Path("results/random_baseline.csv")

def main():
    env = MorphologyEnv()

    results = []

    # Make the experiment reproducible
    env.reset(seed=BASE_SEED)
    env.action_space.seed(BASE_SEED)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("Starting random morphology baseline...")
    print(f"Evaluations: {TRIALS}")
    print(f"Random seed: {BASE_SEED}\n")

    try:
        for trial in range(TRIALS):
            action = env.action_space.sample()

            start_time = time.perf_counter()

            try:
                _, reward, _, _, info = env.step(action)

                elapsed = time.perf_counter() - start_time
                robot = env.last_robot

                dimensions = [
                    cube.dimensions for cube in robot.cubes
                ]

                positions = [
                    cube.position for cube in robot.cubes
                ]

                connections = robot.connections

                result = {
                    "trial": trial + 1,
                    "action": action.tolist(),
                    "generation_seed": info["generation_seed"],
                    "cube_count": info["cube_count"],
                    "dimensions": dimensions,
                    "positions": positions,
                    "connections": connections,
                    "stiffness": info["stiffness"],
                    "displacement": info["displacement"],
                    "average_speed": info["average_speed"],
                    "fitness": reward,
                    "simulation_time": elapsed,
                    "status": "success",
                }

                results.append(result)

                print(
                    f"Trial {trial + 1:02d}: "
                    f"Cubes={info['cube_count']} | "
                    f"Displacement={info['displacement']:.6f} m | "
                    f"Speed={info['average_speed']:.6f} m/s | "
                    f"Fitness={reward:.6f} | "
                    f"Time={elapsed:.2f}s"
                )

                for cube in robot.cubes:
                    print(
                        f"  Cube {cube.cube_id}: "
                        f"Dimensions={cube.dimensions}"
                    )

            except (RuntimeError, ValueError) as error:
                elapsed = time.perf_counter() - start_time

                print(
                    f"Trial {trial + 1:02d}: FAILED | "
                    f"Action={action.tolist()} | "
                    f"Error={error}"
                )

                results.append({
                    "trial": trial + 1,
                    "action": action.tolist(),
                    "generation_seed": "",
                    "cube_count": "",
                    "dimensions": [],
                    "positions": [],
                    "connections": [],
                    "stiffness": "",
                    "displacement": "",
                    "average_speed": "",
                    "fitness": "",
                    "simulation_time": elapsed,
                    "status": "failed",
                })

    finally:
        env.close()

    successful = [
        result for result in results
        if result["status"] == "success"
    ]

    # Save all trials, including failed attempts
    with OUTPUT_FILE.open("w", newline="") as file:
        fieldnames = [
            "trial",
            "action",
            "generation_seed",
            "cube_count",
            "dimensions",
            "positions",
            "connections",
            "stiffness",
            "displacement",
            "average_speed",
            "fitness",
            "simulation_time",
            "status",
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for result in results:
            row = result.copy()

            for field in (
                "action",
                "dimensions",
                "positions",
                "connections",
            ):
                row[field] = json.dumps(row[field])

            writer.writerow(row)

    print("\n========== RANDOM BASELINE SUMMARY ==========")

    print(f"Total trials: {len(results)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(results) - len(successful)}")

    if successful:
        displacements = [
            result["displacement"] for result in successful
        ]

        speeds = [
            result["average_speed"] for result in successful
        ]

        fitnesses = [
            result["fitness"] for result in successful
        ]

        cube_counts = [
            result["cube_count"] for result in successful
        ]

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
        print(f"Best: {np.max(fitnesses):.6f}")

        print("\nCube count:")
        print(f"Mean: {np.mean(cube_counts):.2f}")
        print(f"Minimum: {np.min(cube_counts)}")
        print(f"Maximum: {np.max(cube_counts)}")

        print(
            "\nTotal successful simulation time: "
            f"{sum(r['simulation_time'] for r in successful):.2f}s"
        )

    print(f"\nResults saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
