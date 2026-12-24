import argparse
import os
from evolution.algorithm import run_evolution
from evaluation.locomotion_evaluator import evaluate_candidate

def main():
    parser = argparse.ArgumentParser(
        description="Train an evolved voxel robot using DEAP."
    )

    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)

    args = parser.parse_args()

    available_cpus = os.cpu_count() or 1

    if args.workers > available_cpus:
        raise ValueError(
            f"Requested {args.workers} workers, "
            f"but only {available_cpus} logical CPUs are available."
        )

    print("\n EVOLUTION CONFIGURATION")
    print(f"Available logical CPUs: {available_cpus}")
    print(f"Evaluation workers:     {args.workers}")
    print(f"Population size:        {args.population}")
    print(f"Generations:            {args.generations}")
    print(f"Random seed:            {args.seed}")
    print("Simulation backend:     MuJoCo CPU")

    results = run_evolution(
        evaluate_candidate=evaluate_candidate,
        population_size=args.population,
        generations=args.generations,
        seed=args.seed,
        workers=args.workers,
    )

    best = results["best_individual"]

    print("\nBest fitness:", best.fitness.values[0])

if __name__ == "__main__":
    main()
