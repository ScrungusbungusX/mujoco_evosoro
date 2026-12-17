import json
import random
import tempfile
from pathlib import Path
from evolution.genome import (
    create_individual,
    decode_genome,
)

from evolution.operators import (
    crossover_individuals,
    mutate_individual,
)

from evolution.population import (
    create_toolbox,
    create_population,
)

from evolution.algorithm import run_evolution
from evolution.persistence import (
    save_individual,
    load_individual,
    save_morphology,
    save_generation,
    save_best_individual,
)

def dummy_evaluate_candidate(robot):
    # Lightweight evaluator for testing the evolutionary pipeline
    # Produces deterministic measurements without running MuJoCo which is nice

    progress = 0.1 + (robot.voxel_count * 0.02)

    return {
        "initial_distance": 2.0,
        "final_distance": 2.0 - progress,
        "target_progress": progress,
        "mean_deformation": 0.01,
        "success": False,
    }

def test_deap_population():
    print("\n DEAP POPULATION")

    random.seed(42)

    toolbox = create_toolbox(dummy_evaluate_candidate)
    population = create_population(
        toolbox,
        population_size=8,
        seed=42,
    )

    assert len(population) == 8

    for individual in population:
        robot = decode_genome(individual)
        assert robot.voxel_count == len(individual)

    print("PASS: DEAP population generated.")


def test_fitness_evaluation():
    print("\n FITNESS EVALUATION")

    toolbox = create_toolbox(dummy_evaluate_candidate)
    individual = toolbox.individual()
    fitness = toolbox.evaluate(individual)
    assert len(fitness) == 1
    assert isinstance(fitness[0], float)
    print(f"Fitness: {fitness[0]:.4f}")
    print("PASS: Individual fitness calculated.")

def test_crossover():
    print("\n CROSSOVER")

    random.seed(42)
    toolbox = create_toolbox(dummy_evaluate_candidate)
    individual_a = toolbox.individual()
    individual_b = toolbox.individual()
    toolbox.evaluate(individual_a)
    toolbox.evaluate(individual_b)
    toolbox.mate(individual_a, individual_b)
    assert not individual_a.fitness.valid
    assert not individual_b.fitness.valid
    decode_genome(individual_a)
    decode_genome(individual_b)

    print("PASS: Crossover produced valid offspring.")

def test_mutation():
    print("\n MUTATION")

    random.seed(42)
    toolbox = create_toolbox(dummy_evaluate_candidate)
    individual = toolbox.individual()
    toolbox.evaluate(individual)
    toolbox.mutate(individual)
    assert not individual.fitness.valid
    robot = decode_genome(individual)
    assert robot.voxel_count == len(individual)
    print("PASS: Mutation produced a valid individual.")

def test_persistence():
    print("\n PERSISTENCE")

    random.seed(42)
    toolbox = create_toolbox(dummy_evaluate_candidate)
    individual = toolbox.individual()
    individual.fitness.values = toolbox.evaluate(individual)

    with tempfile.TemporaryDirectory() as temporary_directory:
        directory = Path(temporary_directory)

        genome_path = directory / "individual.json"
        morphology_path = directory / "morphology.json"
        save_individual(individual, genome_path)
        save_morphology(individual, morphology_path)
        loaded = load_individual(genome_path)
        assert loaded == individual
        assert loaded.fitness.valid
        assert loaded.fitness.values == individual.fitness.values

        original_robot = decode_genome(individual)
        loaded_robot = decode_genome(loaded)
        assert original_robot.voxel_count == loaded_robot.voxel_count
        with morphology_path.open(encoding="utf-8") as file:
            morphology = json.load(file)

        assert morphology["voxel_count"] == original_robot.voxel_count

    print("PASS: Genome and morphology saved and loaded.")

def test_generation_persistence():
    print("\n GENERATION PERSISTENCE")

    toolbox = create_toolbox(dummy_evaluate_candidate)

    population = create_population(
        toolbox,
        population_size=4,
        seed=42,
    )

    for individual in population:
        individual.fitness.values = toolbox.evaluate(individual)

    with tempfile.TemporaryDirectory() as temporary_directory:
        directory = Path(temporary_directory)

        save_generation(
            population,
            generation=1,
            output_directory=directory,
        )

        generation_directory = directory / "generation_001"

        saved_files = list(generation_directory.glob("*.json"))

        assert len(saved_files) == 4

    print("PASS: Generation saved successfully.")

def test_complete_evolution():
    print("\n COMPLETE EVOLUTION")

    with tempfile.TemporaryDirectory() as temporary_directory:
        results = run_evolution(
            evaluate_candidate=dummy_evaluate_candidate,
            population_size=4,
            generations=2,
            seed=42,
            output_directory=temporary_directory,
        )

        assert len(results["population"]) == 4
        assert len(results["hall_of_fame"]) == 1
        assert results["best_individual"].fitness.valid

        best_robot = decode_genome(
            results["best_individual"]
        )

        assert best_robot.voxel_count >= 2

        directory = Path(temporary_directory)

        assert (directory / "best_genome.json").exists()
        assert (directory / "generation_statistics.json").exists()

        with (directory / "best_genome.json").open(encoding="utf-8") as file:
            saved_genome = json.load(file)

        assert "voxels" in saved_genome
        assert "fitness" in saved_genome

    print("PASS: Complete evolutionary pipeline executed.")

if __name__ == "__main__":
    tests = [
        test_deap_population,
        test_fitness_evaluation,
        test_crossover,
        test_mutation,
        test_persistence,
        test_generation_persistence,
        test_complete_evolution,
    ]

    for test in tests:
        test()

    print("\n" + "=" * 55)
    print("ALL EVOLUTION PIPELINE TESTS PASSED")
    print("=" * 55)
