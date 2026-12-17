import json
import random
from pathlib import Path
from deap import algorithms, tools
from evolution.population import (create_toolbox,create_population,)
# Apparently I need these... okay idc anymore
from evolution.genome import decode_genome
import multiprocessing as mp    # Also I got sick of training being so slow
import pickle                   # So multiprocessing it is

def save_genome(individual, path):
    # Save a morphology genome in portable JSON format
    # XML goes brr
    robot = decode_genome(individual)
    output = {
        "voxel_size": robot.voxel_size,
        "start_position": list(robot.start_position),
        "voxels": [
            {
                "cube_id": cube.cube_id,
                "position": list(cube.grid_position),
                "material": cube.voxel_type.value,
            }
            for cube in robot.cubes
        ],
        "fitness": (
            float(individual.fitness.values[0])
            if individual.fitness.valid
            else None
        ),
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(output, indent=4),
        encoding="utf-8",
    )

def calculate_statistics(values):
    # Calculate basic population fitness statistics
    average = sum(values) / len(values)

    variance = sum(
        (value - average) ** 2
        for value in values
    ) / len(values)

    return {
        "average": average,
        "minimum": min(values),
        "maximum": max(values),
        "standard_deviation": variance ** 0.5,
    }

def run_evolution(
    evaluate_candidate,
    population_size=8,
    generations=10,
    crossover_probability=0.6,
    mutation_probability=0.3,
    seed=42,    # Ctrl C, Ctrl P
    output_directory="results/evolution",
    workers=4,  # Multiprocessing stuff
):

    # Run DEAP morphology evolution
    # evaluate_candidate(robot) must run the robot in MuJoCo and return its measurements

    random.seed(seed)
    # The irony when the seed is right above

    output_directory = Path(output_directory)
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    toolbox = create_toolbox(evaluate_candidate)

    # Cache fitness evaluations for identical genomes
    fitness_cache = {}

    # Pool is assigned later if multiprocessing is enabled
    pool_holder = {"pool": None}

    def cached_map(function, individuals):
        # Generate unique keys for the individuals
        keys = [
            #pickle.dumps(individual, protocol=5)
            pickle.dumps(list(individual), protocol=5)
            for individual in individuals
        ]

        # Only evaluate genomes that aren't already cached
        pending = {}

        for key, individual in zip(keys, individuals):
            if key not in fitness_cache:
                pending.setdefault(key, individual)

        if pending:
            pending_keys = list(pending.keys())
            pending_individuals = list(pending.values())

            if pool_holder["pool"] is not None:
                results = pool_holder["pool"].map(
                    function,
                    pending_individuals,
                )
            else:
                results = list(
                    map(function, pending_individuals)
                )

            for key, result in zip(pending_keys, results):
                fitness_cache[key] = result

        # Return results in the original individual order
        return [
            fitness_cache[key]
            for key in keys
        ]

    toolbox.register("map", cached_map)

    population = create_population(
        toolbox,
        population_size=population_size,
        seed=seed,
    )

    hall_of_fame = tools.HallOfFame(1)

    statistics = tools.Statistics(
        lambda individual: individual.fitness.values[0]
    )

    statistics.register(
        "average",
        lambda values: calculate_statistics(values)["average"],
    )
    statistics.register("minimum", min)
    statistics.register("maximum", max)
    statistics.register(
        "standard_deviation",
        lambda values: calculate_statistics(values)["standard_deviation"],
    )

    # If Im gonna be staring at this for the next 6 hours I may as well make it pretty
    # Note to self dont do 100 runs, that took so, ungodly, long
    # Also its doing the same crap as PPO and it goes for the smallest morphology possible
    # Both are quite exploitative and frankly lazy bums
    # At least this one *attempts* to reach the target every iteration
    print("EVOLUTIONARY MORPHOLOGY")
    print("Population:", population_size)
    print("Generations:", generations)
    print("Seed:", seed)

    # Run evolutionary training
    if workers > 1:
        print(f"Using {workers} parallel workers")

        context = mp.get_context("fork")

        with context.Pool(processes=workers) as pool:
            pool_holder["pool"] = pool

            print("Worker processes:")
            for process in pool._pool:
                print(f"PID: {process.pid}")

            try:
                population, logbook = algorithms.eaSimple(
                    population,
                    toolbox,
                    cxpb=crossover_probability,
                    mutpb=mutation_probability,
                    ngen=generations,
                    stats=statistics,
                    halloffame=hall_of_fame,
                    verbose=True,
                )
            finally:
                pool_holder["pool"] = None

    else:
        population, logbook = algorithms.eaSimple(
            population,
            toolbox,
            cxpb=crossover_probability,
            mutpb=mutation_probability,
            ngen=generations,
            stats=statistics,
            halloffame=hall_of_fame,
            verbose=True,
        )

    if not hall_of_fame:
        raise RuntimeError(
            "Evolution completed without producing an individual.")

    best_individual = hall_of_fame[0]
    best_robot = decode_genome(best_individual)

    save_genome(
        best_individual,    # Probably need that later
        output_directory / "best_genome.json",)

    # Save generation statistics
    statistics_output = []

    for record in logbook:
        statistics_output.append({
            "generation": record["gen"],
            "average_fitness": record["average"],
            "minimum_fitness": record["minimum"],
            "maximum_fitness": record["maximum"],
            "fitness_std": record["standard_deviation"],
        })

    with (
        output_directory / "generation_statistics.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            statistics_output,
            file,
            indent=4,
        )

    print("EVOLUTION COMPLETE")
    print("Best fitness:", best_individual.fitness.values[0])
    print("Best voxel count:", best_robot.voxel_count)
    print("Material counts:", best_robot.material_counts)
    print("Best genome:", best_individual)
    print("Saved:", output_directory / "best_genome.json")

    return {
        "population": population,
        "hall_of_fame": hall_of_fame,
        "logbook": logbook,
        "best_individual": best_individual,
    }
