import json
from pathlib import Path
from evolution.genome import (decode_genome, ensure_deap_types,)
from deap import creator

def genome_to_dict(individual):
    # Convert a DEAP individual into a JSON-compatible type
    robot = decode_genome(individual)

    return {
        "voxel_size": robot.voxel_size,
        "start_position": list(robot.start_position),
        "voxels": [
            {
                "position": list(voxel["position"]),
                "material": voxel["material"],
            }
            for voxel in individual
        ],
        "fitness": (
            list(individual.fitness.values)
            if individual.fitness.valid
            else None
        ),
    }

def save_individual(individual, filepath):
    # Save an individual genome and its fitness

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    data = genome_to_dict(individual)

    with filepath.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    print(f"Saved individual: {filepath}")

def load_individual(filepath):
    # Load a saved genome as a DEAP individual
    # Should be a LOT better than the xml storage system

    filepath = Path(filepath)

    with filepath.open("r", encoding="utf-8") as file:
        data = json.load(file)

    ensure_deap_types()

    voxels = [
        {
            "position": tuple(voxel["position"]),
            "material": voxel["material"],
        }
        for voxel in data["voxels"]
    ]

    individual = creator.EvolutionIndividual(voxels)

    fitness = data.get("fitness")

    if fitness is not None:
        individual.fitness.values = tuple(fitness)

    # Validate the loaded morphology
    decode_genome(individual)

    return individual

def save_morphology(individual, filepath):
    # Decode an individual and save its robot morphology
    robot = decode_genome(individual)

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    morphology = {
        "voxel_size": robot.voxel_size,
        "start_position": list(robot.start_position),
        "voxel_count": robot.voxel_count,
        "material_counts": robot.material_counts,
        "voxels": [
            {
                "cube_id": cube.cube_id,
                "position": list(cube.grid_position),
                "material": cube.voxel_type.value,
            }
            for cube in robot.cubes
        ],
    }

    with filepath.open("w", encoding="utf-8") as file:
        json.dump(morphology, file, indent=4)

    print(f"Saved morphology: {filepath}")

def save_generation(population, generation, output_directory):
    # Save every individual in a generation
    output_directory = Path(output_directory)

    generation_directory = (
        output_directory / f"generation_{generation:03d}"
    )

    generation_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    for index, individual in enumerate(population):
        save_individual(
            individual,
            generation_directory / f"individual_{index:03d}.json",
        )

    print(
        f"Saved generation {generation}: "
        f"{len(population)} individuals"
    )

def save_best_individual(hall_of_fame, output_directory):
    # Save the best evolved genome and its morphology
    # Spoilers again, its lazy with fitness and shape

    if len(hall_of_fame) == 0:
        return

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    best = hall_of_fame[0]

    save_individual(
        best,
        output_directory / "best_genome.json",
    )

    save_morphology(
        best,
        output_directory / "best_morphology.json",
    )
