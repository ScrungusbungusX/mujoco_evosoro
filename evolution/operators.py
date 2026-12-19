import random
from config.genome_config import (DEFAULT_GENOME,DIRECTIONS,)
from evolution.genome import repair_individual

def get_frontier(individual):
    # Return unoccupied positions adjacent to the current morphology
    occupied = {
        tuple(voxel["position"])
        for voxel in individual
    }

    frontier = set()

    for voxel in individual:
        x, y, z = voxel["position"]

        for dx, dy, dz in DIRECTIONS:
            position = (x + dx, y + dy, z + dz)

            if position not in occupied:
                frontier.add(position)

    return sorted(frontier)

def crossover_individuals(individual_a, individual_b):
    # Combine two parent morphologies using their voxel positions and material types
    parent_a = [dict(voxel) for voxel in individual_a]
    parent_b = [dict(voxel) for voxel in individual_b]

    # Keep the origin voxel as the root of both offspring
    # That's a thought why didn't I think to do tree search stuff?
    root_a = next(
        (voxel for voxel in parent_a if voxel["position"] == (0, 0, 0)),
        parent_a[0],
    )
    root_b = next(
        (voxel for voxel in parent_b if voxel["position"] == (0, 0, 0)),
        parent_b[0],
    )

    genes_a = [
        voxel for voxel in parent_a
        if voxel is not root_a
    ]

    genes_b = [
        voxel for voxel in parent_b
        if voxel is not root_b
    ]

    # Randomly exchange portions of the two morphologies
    combined = []

    for voxel in genes_a + genes_b:
        if random.random() < 0.5:
            combined.append(dict(voxel))

    # Construct two offspring with complementary selections
    child_a = [dict(root_a)] + [
        dict(voxel) for voxel in combined
    ]

    child_b = [dict(root_b)] + [
        dict(voxel)
        for voxel in genes_a + genes_b
        if voxel not in combined
    ]

    # Keep offspring within the permitted size limits
    child_a = child_a[:DEFAULT_GENOME.max_voxels
]
    child_b = child_b[:DEFAULT_GENOME.max_voxels
]

    individual_a[:] = child_a
    individual_b[:] = child_b

    repair_individual(individual_a)
    repair_individual(individual_b)

    return individual_a, individual_b


def mutate_individual(individual, mutation_probability=0.15):
    # Mutate voxel positions and morphology size

    if not individual:
        repair_individual(individual)
        return individual,

    # Material mutation
    for voxel in individual:
        if random.random() < mutation_probability:
            voxel["material"] = random.choice(DEFAULT_GENOME.allowed_materials).value

    # Add voxel at face-connected position
    if (
        random.random() < mutation_probability
        and len(individual) < DEFAULT_GENOME.max_voxels

    ):
        frontier = get_frontier(individual)

        if frontier:
            position = random.choice(frontier)

            individual.append({
                "position": position,
                "material": random.choice(DEFAULT_GENOME.allowed_materials).value,
            })

    # Remove a voxel, keeping the root
    if (
        random.random() < mutation_probability
        and len(individual) > DEFAULT_GENOME.min_voxels
    ):
        removable = [
            index
            for index, voxel in enumerate(individual)
            if tuple(voxel["position"]) != (0, 0, 0)
        ]

        if removable:
            del individual[random.choice(removable)]

    # Move a non-root voxel to a new adjacent position
    if (
        random.random() < mutation_probability
        and len(individual) > 1
    ):
        movable = [
            voxel for voxel in individual
            if tuple(voxel["position"]) != (0, 0, 0)
        ]

        if movable:
            voxel = random.choice(movable)
            old_position = tuple(voxel["position"])

            occupied = {
                tuple(item["position"])
                for item in individual
                if item is not voxel
            }

            candidates = []

            for dx, dy, dz in DIRECTIONS:
                position = (
                    old_position[0] + dx,
                    old_position[1] + dy,
                    old_position[2] + dz,
                )

                if position not in occupied:
                    candidates.append(position)

            if candidates:
                voxel["position"] = random.choice(candidates)

    repair_individual(individual)

    return individual,
