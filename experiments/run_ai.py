import argparse
from experiments.run_ppo import run_ppo
from experiments.run_deap import run_deap

def main():
    parser = argparse.ArgumentParser(
        description="Run PPO or DEAP morphology optimisation."
    )

    parser.add_argument(
        "--algorithm",
        choices=["ppo", "deap", "both"],
        default="both",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=30000,
    )

    parser.add_argument(
        "--population",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--generations",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    if args.algorithm in ("ppo", "both"):
        print("\n PPO MORPHOLOGY OPTIMISATION")

        run_ppo(
            seed=args.seed,
            total_timesteps=args.timesteps,
        )

    if args.algorithm in ("deap", "both"):
        print("\n DEAP MORPHOLOGY OPTIMISATION")

        run_deap(
            seed=args.seed,
            population_size=args.population,
            generations=args.generations,
        )

if __name__ == "__main__":
    main()
