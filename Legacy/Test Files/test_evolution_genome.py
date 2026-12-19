import random
from collections import Counter
from evolution.genome import (
    create_individual,
    decode_genome,
    repair_individual,
    MIN_VOXELS,
    MAX_VOXELS,
    MATERIALS,
)

from morphology.validation import validate_robot

def test_random_generation():
    print("\n RANDOM GENERATION")

    for seed in range(5):
        random.seed(seed)

        individual = create_individual()

        assert MIN_VOXELS <= len(individual) <= MAX_VOXELS

        print(
            f"Seed {seed}: "
            f"{len(individual)} voxels"
        )

    print("PASS: Random individuals generated.")

def test_genome_structure():
    print("\n GENOME STRUCTURE")

    random.seed(42)

    individual = create_individual()

    for voxel in individual:
        assert len(voxel["position"]) == 3
        assert isinstance(voxel["position"], tuple)
        assert voxel["material"] in [
            material.value for material in MATERIALS
        ]

    print("PASS: Genome contains valid 3D positions and materials.")

def test_unique_positions():
    print("\n UNIQUE POSITIONS")

    random.seed(42)

    individual = create_individual()

    positions = [
        voxel["position"]
        for voxel in individual
    ]

    assert len(positions) == len(set(positions))

    print("PASS: No duplicate voxel positions.")

def test_active_voxel():
    print("\n ACTIVE VOXEL REQUIREMENT")

    random.seed(42)

    for _ in range(20):

        individual = create_individual()

        assert any(
            voxel["material"] == "active"
            for voxel in individual
        )

    print("PASS: Every individual has at least one active voxel.")

def test_decode_robot():
    print("\n GENOME DECODING")

    random.seed(42)

    individual = create_individual()

    robot = decode_genome(individual)

    assert robot.voxel_count == len(individual)
    assert len(robot.active_cubes) >= 1

    errors = validate_robot(robot)

    assert not errors, errors

    print(f"Decoded voxels: {robot.voxel_count}")
    print(f"Active: {len(robot.active_cubes)}")
    print(f"Soft: {len(robot.soft_cubes)}")
    print(f"Structural: {len(robot.structural_cubes)}")

    print("PASS: Genome decoded into a valid robot.")

def test_material_distribution():
    print("\n MATERIAL DISTRIBUTION")

    random.seed(123)

    material_counts = Counter()

    for _ in range(100):

        individual = create_individual()

        for voxel in individual:
            material_counts[voxel["material"]] += 1

    print("Generated material totals:")

    for material in MATERIALS:
        print(
            f"{material.value}: "
            f"{material_counts[material.value]}"
        )

    assert sum(material_counts.values()) > 0

    print("PASS: All material categories are supported.")


def test_repair():
    print("\n GENOME REPAIR")

    random.seed(42)

    individual = create_individual()

    # Introduce a duplicate position
    individual.append({
        "position": individual[0]["position"],
        "material": "soft",
    })

    repair_individual(individual)

    positions = [
        voxel["position"]
        for voxel in individual
    ]

    assert len(positions) == len(set(positions))
    assert MIN_VOXELS <= len(individual) <= MAX_VOXELS
    robot = decode_genome(individual)
    assert robot.voxel_count == len(individual)

    print("PASS: Invalid genome repaired successfully.")

def test_reproducibility():
    print("\n REPRODUCIBILITY")

    random.seed(42)
    first = create_individual()

    random.seed(42)
    second = create_individual()

    assert first == second

    print("PASS: Identical seeds produce identical genomes.")

if __name__ == "__main__":
    tests = [
        test_random_generation,
        test_genome_structure,
        test_unique_positions,
        test_active_voxel,
        test_decode_robot,
        test_material_distribution,
        test_repair,
        test_reproducibility,
    ]

    for test in tests:
        test()

    print("\n" + "=" * 50)
    print("ALL EVOLUTION GENOME TESTS PASSED")
    print("=" * 50)
