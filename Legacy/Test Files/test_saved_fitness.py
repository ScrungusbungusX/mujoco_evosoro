import json
import math
from pathlib import Path
from evolution.genome import decode_genome
from evolution.fitness import calculate_evolution_fitness
from evaluation.locomotion_evaluator import evaluate_candidate

GENOME_PATH = Path("results/evolution/best_genome.json")

def load_saved_robot(genome_path):
    if not genome_path.exists():
        raise FileNotFoundError(f"Genome not found: {genome_path}")

    with genome_path.open("r", encoding="utf-8") as file:
        saved_data = json.load(file)

    genes = [
        {
            "position": tuple(voxel["position"]),
            "material": voxel["material"],
        }
        for voxel in saved_data["voxels"]
    ]

    return decode_genome(genes), saved_data

def main():
    print("\n SAVED GENOME FITNESS DIAGNOSTIC")

    robot, saved_data = load_saved_robot(GENOME_PATH)

    print(f"Genome: {GENOME_PATH}")
    print(f"Stored fitness: {saved_data.get('fitness', 'Unknown')}")
    print(f"Voxel count: {robot.voxel_count}")

    print("\nRunning normal evolutionary evaluation...")
    metrics = evaluate_candidate(robot)

    print("\n EVALUATION METRICS")

    for key, value in metrics.items():
        print(f"{key:25}: {value}")

    print("\n RECOMPUTED FITNESS")

    fitness = calculate_evolution_fitness(metrics, robot)

    print(f"Stored fitness:      {saved_data.get('fitness', 'Unknown')}")
    print(f"Recomputed fitness:  {fitness:.6f}")

    if "fitness" in saved_data:
        difference = fitness - float(saved_data["fitness"])
        print(f"Difference:          {difference:+.6f}")

    print("\n DIAGNOSTIC COMPLETE")

if __name__ == "__main__":
    main()
