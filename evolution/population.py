import random
from deap import base, tools
from evolution.genome import (
    create_individual,
    decode_genome,
    ensure_deap_types,
)

from evolution.operators import (
    crossover_individuals,
    mutate_individual,
)

from evolution.fitness import calculate_evolution_fitness

def evaluate_individual(
    individual,
    evaluate_candidate,
):
    # Decode and evaluate one morphology.
    # evaluate_candidate(robot) must return containing simulation measurements

    try:
        robot = decode_genome(individual)

        metrics = evaluate_candidate(robot)

        fitness = calculate_evolution_fitness(
            metrics,
            robot,
        )

        return (fitness,)

    except Exception as error:
        print(
            f"Individual evaluation failed: {error}"
        )

        return (-100.0,)

def mate_individuals(individual_a, individual_b):
    # Crossover two individuals and invalidate their fitness
    crossover_individuals(
        individual_a,
        individual_b,
    )

    if individual_a.fitness.valid:
        del individual_a.fitness.values

    if individual_b.fitness.valid:
        del individual_b.fitness.values

    return individual_a, individual_b

def mutate_one_individual(individual):
    # Mutate an individual and invalidate its fitness
    mutate_individual(individual)

    if individual.fitness.valid:
        del individual.fitness.values

    return individual,

def create_toolbox(evaluate_candidate):
    # Create a DEAP toolbox for morphology evolution
    ensure_deap_types()
    toolbox = base.Toolbox()
    toolbox.register(
        "individual",
        create_individual,
    )

    toolbox.register(
        "population",
        tools.initRepeat,
        list,
        toolbox.individual,
    )

    toolbox.register(
        "evaluate",
        evaluate_individual,
        evaluate_candidate=evaluate_candidate,
    )

    toolbox.register(
        "mate",
        mate_individuals,
    )

    toolbox.register(
        "mutate",
        mutate_one_individual,
    )

    toolbox.register(
        "select",
        tools.selTournament,
        tournsize=3,
    )

    return toolbox

def create_population(
    toolbox,
    population_size=8,
    seed=None,
):
    # Create an initial random population

    if seed is not None:
        random.seed(seed)

    return toolbox.population(
        n=population_size,
    )
