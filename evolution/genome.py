import random
from deap import base, creator
from morphology.cube import Cube, VoxelType
from morphology.robot import Robot
from morphology.validation import validate_robot
from config.genome_config import (DEFAULT_GENOME,DIRECTIONS,)
from config.morphology_config import DEFAULT_MORPHOLOGY

def ensure_deap_types():
    # Create DEAP classes without duplicate-registration errors
    # Wink wink stop doing that

    if not hasattr(creator, "EvolutionFitnessMax"):
        creator.create(
            "EvolutionFitnessMax",
            base.Fitness,
            weights=(1.0,),
        )

    if not hasattr(creator, "EvolutionIndividual"):
        creator.create(
            "EvolutionIndividual",
            list,
            fitness=creator.EvolutionFitnessMax,
        )

# Genome generation
def random_material():
    # Choose a random voxel material
    return random.choice(DEFAULT_GENOME.allowed_materials).value

def get_neighbours(position):
    # Return the six face-adjacent grid positions

    return [
        tuple(
            position[axis] + direction[axis]
            for axis in range(3)
        )
        for direction in DIRECTIONS
    ]

def create_individual():
    # Generate a random connected 3D morphology
            # "position": (x, y, z),
            # "material": "active"

    ensure_deap_types()

    voxel_count = random.randint(
        DEFAULT_GENOME.min_voxels,
        DEFAULT_GENOME.max_voxels,
    )

    individual = creator.EvolutionIndividual()

    # Start with a voxel at the origin
    individual.append({
        "position": (0, 0, 0),
        "material": random_material(),
    })

    occupied = {(0, 0, 0)}

    # Grow the morphology through adjacent face
    while len(individual) < voxel_count:

        frontier = set()

        for voxel in individual:
            for position in get_neighbours(voxel["position"]):
                if position not in occupied:
                    frontier.add(position)

        if not frontier:
            break

        position = random.choice(list(frontier))

        individual.append({
            "position": position,
            "material": random_material(),
        })

        occupied.add(position)

    repair_individual(individual)

    return individual

# Genome repair
def repair_individual(individual):
    # I'm sick of it doing weird stuff so I'm enforcing some genome constraints
            # - Valid cube positions and no duplicate positions
            # - Face-connected morphology
            # - Voxel count within configured limits
            # - At least one active voxel (stop generating structure cubes like why whats the point)
            # ^ I figured it out thats my fault mb

    # Side tangent because it kept messing up the voxel count so many times
    # I had to rewrite the ENTIRE MESH STRUCTURE just for this DEAP nonsense
    # PPO didn't give a shit but this has to be sooooooo picky
    # update I had to rewrite it again... for ppo... because it didnt like the new changes...
    ensure_deap_types()

    repaired = []
    occupied = set()

    # Normalise the supplied genes
    for voxel in individual:
        try:
            position = tuple(
                int(value)
                for value in voxel["position"]
            )

            if len(position) != 3:
                continue

            material = VoxelType(voxel["material"]).value

        except (KeyError, TypeError, ValueError):
            continue

        if position in occupied:
            continue

        repaired.append({
            "position": position,
            "material": material,
        })

        occupied.add(position)

    # ALWAYS retain a root voxel at the origin
    if not repaired:
        repaired.append({
            "position": (0, 0, 0),
            "material": random_material(),
        })
    else:
        repaired[0]["position"] = (0, 0, 0)

        # Remove any duplicate created by moving the root
        unique = []
        occupied = set()

        for voxel in repaired:
            if voxel["position"] not in occupied:
                unique.append(voxel)
                occupied.add(voxel["position"])

        repaired = unique

    # Retain only voxels connected to the root
    # You can probably tell how much fun I had with this
    connected = [repaired[0]]
    connected_positions = {repaired[0]["position"]}

    remaining = repaired[1:]

    changed = True

    while changed and remaining:
        changed = False
        for voxel in remaining[:]:

            neighbours = get_neighbours(voxel["position"])

            if any(
                position in connected_positions
                for position in neighbours
            ):
                connected.append(voxel)
                connected_positions.add(voxel["position"])
                remaining.remove(voxel)
                changed = True

    repaired = connected[:DEFAULT_GENOME.max_voxels]

    # Add voxels if the morphology is too small
    # I'm not questioning it, works now whatever
    while len(repaired) < DEFAULT_GENOME.min_voxels:

        frontier = set()

        for voxel in repaired:
            for position in get_neighbours(voxel["position"]):
                if position not in {
                    item["position"] for item in repaired
                }:
                    frontier.add(position)

        position = random.choice(list(frontier))

        repaired.append({
            "position": position,
            "material": random_material(),
        })

    # Ensure at least one active voxel
    if not any(
        voxel["material"] == VoxelType.ACTIVE.value
        for voxel in repaired
    ):
        selected = random.randrange(len(repaired))
        repaired[selected]["material"] = VoxelType.ACTIVE.value

    individual[:] = repaired

    return individual

# Genome decoding
def decode_genome(individual):

    #Convert a genome into the project's Robot representation
    if not DEFAULT_GENOME.min_voxels <= len(individual) <= DEFAULT_GENOME.max_voxels:
        raise ValueError(
            f"Invalid voxel count: {len(individual)}"
        )

    # Calculate the lowest voxel in the morphology
    minimum_z = min(
        voxel["position"][2]
        for voxel in individual
    )

    # Position the lowest voxel so bottom face touches the FLAT ground plane
    # Translation I really don't want to do that for the slope
    # Position the lowest voxel so its bottom face touches the ground plane
    ground_clearance = DEFAULT_MORPHOLOGY.voxel_size / 2

    robot_origin = (
        DEFAULT_MORPHOLOGY.origin_position[0],
        DEFAULT_MORPHOLOGY.origin_position[1],
        ground_clearance - minimum_z * DEFAULT_MORPHOLOGY.voxel_size,
    )

    robot = Robot(
        voxel_size=DEFAULT_MORPHOLOGY.voxel_size,
        start_position=robot_origin,
        #origin_position=robot_origin,
    )   # Sounds better

    for cube_id, voxel in enumerate(individual):
        cube = Cube(
            cube_id=cube_id,
            grid_position=tuple(voxel["position"]),
            voxel_type=VoxelType(voxel["material"]),
            voxel_size=DEFAULT_MORPHOLOGY.voxel_size,
            origin_position=robot_origin,
            count=DEFAULT_MORPHOLOGY.mesh_count,
            mass=DEFAULT_MORPHOLOGY.voxel_mass,
        )

        robot.add_cube(cube)

    # Connect every face-adjacent voxel pair
    for cube_a in robot.cubes:
        for cube_b in robot.cubes: # ew
            if cube_a.cube_id >= cube_b.cube_id:
                continue

            difference = tuple(
                cube_b.grid_position[axis]
                - cube_a.grid_position[axis]
                for axis in range(3)
            )

            if sum(abs(value) for value in difference) != 1:
                continue

            axis = (
                "x" if difference[0] != 0
                else "y" if difference[1] != 0
                else "z"
            )

            robot.connect(
                cube_a.cube_id,
                cube_b.cube_id,
                axis,
            )

    errors = validate_robot(robot)

    if errors:
        raise ValueError(
            "Decoded morphology failed validation:\n"
            # Fail counter: 56
            + "\n".join(str(error) for error in errors)
        )

    return robot
