from evolution.algorithm import run_evolution
from evaluation.locomotion_evaluator import evaluate_candidate

def main():
    results = run_evolution(
        evaluate_candidate=evaluate_candidate,
        population_size=8,
        generations=30, # does take a while just fyi
        seed=42,
    )

    best = results["best_individual"]

    print("\nBest fitness:", best.fitness.values[0])

if __name__ == "__main__":
    main()
