
"""
Examples:
    python test_material_stiffness.py
    python test_material_stiffness.py --experiment uniform_soft
    python test_material_stiffness.py --experiment mixed_structural_soft
    python test_material_stiffness.py --mode force --viewer
    python test_material_stiffness.py --experiment all --mode both
"""

import argparse
import csv
import os
import time
import mujoco
import mujoco.viewer
import numpy as np
from morphology.cube import Cube, VoxelType, MATERIAL_PRESETS
from morphology.generator import generate_random_robot
from morphology.xml_generator import generate_mesh, generate_xml
from controller.voxel_visualiser import VoxelVisualiser

VOXEL_COUNT = 3
MORPHOLOGY_SEED = 42
VOXEL_SIZE = 0.3
MESH_COUNT = (4, 4, 4)
MASS = 0.5
TIMESTEP = 0.001
SETTLE_TIME = 2.5
TEST_DURATION = 5.0
SAMPLE_INTERVAL = 0.1
EXTERNAL_FORCE = 0.5
FORCE_AXIS = 0
OUTPUT_DIRECTORY = "results/material_stiffness"
EXPERIMENTS = [
    "uniform_soft",
    "uniform_structural",
    "mixed_structural_soft",
    "three_material",
    "structural_left",
    "structural_right",
]

def set_cube_material(cube, material_name):
    # Apply a material preset to an existing cube
    # Supports both string and Enum voxel_type representations

    preset = MATERIAL_PRESETS[material_name]

    try:
        cube.voxel_type = VoxelType(material_name)
    except (TypeError, ValueError):
        cube.voxel_type = material_name

    cube.young = preset["young"]
    cube.poisson = preset["poisson"]
    cube.damping = preset["damping"]
    cube.rgba = preset["rgba"]


def assign_materials(robot, experiment):
    # Assign materials without changing the robot's geometry
    # Cubes are sorted by ID to ensure reproducibility

    cubes = sorted(robot.cubes, key=lambda c: c.cube_id)

    if experiment == "uniform_soft":
        assignments = ["soft"] * len(cubes)

    elif experiment == "uniform_structural":
        assignments = ["structural"] * len(cubes)

    elif experiment == "mixed_structural_soft":
        assignments = [
            "structural" if i == 0 else "soft"
            for i in range(len(cubes))
        ]

    elif experiment == "three_material":
        materials = ["structural", "soft", "active"]

        assignments = [
            materials[i % len(materials)]
            for i in range(len(cubes))
        ]

    elif experiment == "structural_left":
        leftmost = min(cubes, key=lambda c: c.grid_position[0])

        assignments = [
            "structural" if c.cube_id == leftmost.cube_id else "soft"
            for c in cubes
        ]

    elif experiment == "structural_right":
        rightmost = max(cubes, key=lambda c: c.grid_position[0])

        assignments = [
            "structural" if c.cube_id == rightmost.cube_id else "soft"
            for c in cubes
        ]

    else:
        raise ValueError(f"Unknown experiment: {experiment}")

    for cube, material in zip(cubes, assignments):
        set_cube_material(cube, material)

    return {
        cube.cube_id: material
        for cube, material in zip(cubes, assignments)
    }

def create_robot():
    # Generate a reproducible morphology
    return generate_random_robot(
        cube_count=VOXEL_COUNT,
        seed=MORPHOLOGY_SEED,
        voxel_size=VOXEL_SIZE,
        count=MESH_COUNT,
        mass=MASS,
    )

def get_vertex_body_ids(model, vertex_start, vertex_count):
    # Return the MuJoCo body IDs associated with Flex vertices

    return model.flex_vertbodyid[
        vertex_start:vertex_start + vertex_count
    ].copy()

def get_vertex_positions(data, body_ids):
    # Retrieve current world-space positions of Flex vertices

    return data.xpos[body_ids].copy()

def get_voxel_positions(data, body_ids, voxel_vertex_map, vertex_start):
    # Get vertex positions for every voxel

    positions = {}

    for voxel_id, local_indices in voxel_vertex_map.items():
        global_indices = vertex_start + np.asarray(
            local_indices, dtype=int
        )

        voxel_body_ids = body_ids[
            global_indices - vertex_start
        ]

        positions[voxel_id] = get_vertex_positions(
            data,
            voxel_body_ids
        )

    return positions

def calculate_deformation(rest_positions, current_positions):
    if len(rest_positions) != len(current_positions):
        raise ValueError("Vertex count changed during simulation.")

    rest_distances = (
        rest_positions[:, None, :] -
        rest_positions[None, :, :]
    )

    current_distances = (
        current_positions[:, None, :] -
        current_positions[None, :, :]
    )

    rest_distances = np.linalg.norm(rest_distances, axis=2)
    current_distances = np.linalg.norm(current_distances, axis=2)

    difference = current_distances - rest_distances

    return float(np.sqrt(np.mean(difference ** 2)))


def calculate_all_deformations(reference_positions, current_positions):
    # Calculate deformation independently for every voxel

    results = {}

    for voxel_id in reference_positions:
        results[voxel_id] = calculate_deformation(
            reference_positions[voxel_id],
            current_positions[voxel_id],
        )

    return results


def calculate_com(model, data, body_ids):
    # Calculate centre of mass using Flex vertex body masses

    masses = model.body_mass[body_ids]
    positions = data.xipos[body_ids]

    total_mass = np.sum(masses)

    if total_mass <= 0:
        return np.zeros(3)

    return np.sum(
        positions * masses[:, None],
        axis=0
    ) / total_mass

def apply_external_force(data, voxel_body_ids, force):
    # Apply distributed force to the unique vertex bodies belonging to a voxel


    unique_body_ids = np.unique(voxel_body_ids)

    if len(unique_body_ids) == 0:
        return

    distributed_force = force / len(unique_body_ids)

    np.add.at(
        data.xfrc_applied[:, :3],
        unique_body_ids,
        distributed_force,
    )

def create_csv_writer(filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    file = open(filename, "w", newline="")

    writer = csv.writer(file)

    header = [
        "experiment",
        "mode",
        "simulation_time",
        "com_x",
        "com_y",
        "com_z",
        "com_displacement",
        "contact_count",
        "external_force",
        "com_displacement_from_settled",
    ]

    for voxel_id in range(VOXEL_COUNT):
        header.extend([
            f"voxel_{voxel_id}_deformation_from_rest",
            f"voxel_{voxel_id}_deformation_from_settled",
        ])

    writer.writerow(header)

    return file, writer

def record_sample(
    writer,
    experiment,
    mode,
    simulation_time,
    com,
    initial_com,
    settled_com,
    contact_count,
    external_force,
    deformation_from_rest,
    deformation_from_settled,
):
    displacement = np.linalg.norm(com - initial_com)
    settled_displacement = np.linalg.norm(com - settled_com)

    row = [
        experiment,
        mode,
        simulation_time,
        *com,
        displacement,
        settled_displacement,
        contact_count,
        external_force,
    ]

    for voxel_id in sorted(deformation_from_rest):
        row.extend([
            deformation_from_rest[voxel_id],
            deformation_from_settled[voxel_id],
        ])

    writer.writerow(row)

def run_experiment(experiment, mode, viewer_enabled=False):
    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {experiment}")
    print(f"MODE:       {mode}")
    print("=" * 65)

    # Generate the same morphology for every experiment
    robot = create_robot()

    assignments = assign_materials(robot, experiment)

    print("\nMaterial assignments:")

    for cube in sorted(robot.cubes, key=lambda c: c.cube_id):
        print(
            f"  Voxel {cube.cube_id}: "
            f"{assignments[cube.cube_id]} "
            f"(Young's modulus: {cube.young:.1f} Pa)"
        )

    # Important: the current XML generator uses the first
    # cube's elasticity for the entire Flex object
    unique_materials = set(assignments.values())

    if len(unique_materials) > 1:
        print("\nWARNING:")
        print(
            "This experiment contains multiple material types, "
            "but the current XML generator applies the first "
            "voxel's elasticity to the entire Flex object."
        )
        print(
            "The results are not yet valid evidence of "
            "heterogeneous stiffness."
        )

    # Generate geometry and XML
    points, elements, voxel_vertex_map, voxel_element_map = (
        generate_mesh(robot)
    )

    xml_string = generate_xml(
        robot,
        slope=False,
        heterogeneous=True,
    )

    filename = (
        f"{experiment}_{mode}_seed{MORPHOLOGY_SEED}.xml"
    )

    os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)

    xml_path = os.path.join(OUTPUT_DIRECTORY, filename)

    with open(xml_path, "w") as file:
        file.write(xml_string)

    # Build MuJoCo model
    model = mujoco.MjModel.from_xml_string(xml_string)
    model.opt.timestep = TIMESTEP

    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    # Current implementation assumes one Flex object
    flex_id = 0

    vertex_start = int(model.flex_vertadr[flex_id])
    vertex_count = int(model.flex_vertnum[flex_id])

    body_ids = get_vertex_body_ids(
        model,
        vertex_start,
        vertex_count,
    )

    print(f"\nFlex vertices: {vertex_count}")
    print(f"Flex bodies:   {len(body_ids)}")

    # Ensure every voxel's vertices are represented
    voxel_body_ids = {}

    for voxel_id, local_indices in voxel_vertex_map.items():
        global_indices = vertex_start + np.asarray(
            local_indices,
            dtype=int
        )

        voxel_body_ids[voxel_id] = body_ids[
            global_indices - vertex_start
        ]

    # Optional visualisation
    viewer = None
    visualiser = None

    if viewer_enabled:
        viewer = mujoco.viewer.launch_passive(model, data)

        visualiser = VoxelVisualiser(
            model,
            robot,
        )

    # Initial geometry reference
    initial_positions = {
        voxel_id: get_vertex_positions(data, ids)
        for voxel_id, ids in voxel_body_ids.items()
    }

    initial_com = calculate_com(model, data, body_ids)

    print(f"\nSettling for {SETTLE_TIME:.2f} seconds...")

    settle_steps = int(SETTLE_TIME / TIMESTEP)

    for step in range(settle_steps):
        data.xfrc_applied[:] = 0

        mujoco.mj_step(model, data)

        if viewer is not None:
            if not viewer.is_running():
                break

            viewer.sync()

    settled_positions = {
        voxel_id: get_vertex_positions(data, ids)
        for voxel_id, ids in voxel_body_ids.items()
    }

    settled_com = calculate_com(model, data, body_ids)

    print(
        "Settled COM displacement: "
        f"{np.linalg.norm(settled_com - initial_com):.5f} m"
    )

    force_target_id = sorted(voxel_body_ids)[-1]

    force_vector = np.zeros(3)

    if mode == "force":
        force_vector[FORCE_AXIS] = EXTERNAL_FORCE

        print(
            f"Applying {EXTERNAL_FORCE:.3f} N "
            f"to voxel {force_target_id} "
            f"along axis {FORCE_AXIS}."
        )

    csv_filename = (
        f"{experiment}_{mode}_seed{MORPHOLOGY_SEED}.csv"
    )

    csv_path = os.path.join(OUTPUT_DIRECTORY, csv_filename)

    csv_file, writer = create_csv_writer(csv_path)

    print(f"\nRunning test for {TEST_DURATION:.2f} seconds...")

    test_steps = int(TEST_DURATION / TIMESTEP)
    sample_steps = max(1, int(SAMPLE_INTERVAL / TIMESTEP))

    start_wall_time = time.time()

    #maximum_deformation = {
    #    voxel_id: 0.0
    #    for voxel_id in voxel_vertex_map
    #}

    maximum_displacement = 0.0
    maximum_test_displacement = 0.0
    maximum_test_deformation = {
        voxel_id: 0.0
        for voxel_id in voxel_vertex_map
    }

    for step in range(test_steps):

        simulation_time = step * TIMESTEP

        # Always clear forces before applying the next step
        data.xfrc_applied[:] = 0

        if mode == "force":
            apply_external_force(
                data,
                voxel_body_ids[force_target_id],
                force_vector,
            )

        if step == 0 and mode == "force":
            unique_ids = np.unique(
                voxel_body_ids[force_target_id]
            )

            applied = np.sum(
                data.xfrc_applied[unique_ids, :3],
                axis=0,
            )

            print("\nFORCE DIAGNOSTICS")
            print(f"Target voxel: {force_target_id}")
            print(f"Unique target bodies: {len(unique_ids)}")
            print(f"Requested force: {force_vector}")
            print(f"Total applied force: {applied}")

        mujoco.mj_step(model, data)

        if viewer is not None:
            if not viewer.is_running():
                break

            if visualiser is not None:
                visualiser.update(viewer, data)

            viewer.sync()

        if step % sample_steps != 0:
            continue

        current_positions = {
            voxel_id: get_vertex_positions(data, ids)
            for voxel_id, ids in voxel_body_ids.items()
        }

        deformation_from_rest = calculate_all_deformations(
            initial_positions,
            current_positions,
        )

        deformation_from_settled = calculate_all_deformations(
            settled_positions,
            current_positions,
        )

        com = calculate_com(model, data, body_ids)

        displacement = np.linalg.norm(com - initial_com)
        test_displacement = np.linalg.norm(com - settled_com)

        maximum_displacement = max(
            maximum_displacement,
            displacement,
        )

        maximum_test_displacement = max(
            maximum_test_displacement,
            test_displacement,
        )

        for voxel_id, deformation in deformation_from_settled.items():
            maximum_test_deformation[voxel_id] = max(
                maximum_test_deformation[voxel_id],
                deformation,
            )

        record_sample(
            writer=writer,
            experiment=experiment,
            mode=mode,
            simulation_time=simulation_time,
            com=com,
            initial_com=initial_com,
            contact_count=data.ncon,
            external_force=(
                EXTERNAL_FORCE if mode == "force" else 0.0
            ),
            deformation_from_rest=deformation_from_rest,
            deformation_from_settled=deformation_from_settled,
            settled_com=settled_com,
        )

    csv_file.close()

    print("\nRESULTS")
    print("-" * 45)

    print(f"Maximum COM displacement: {maximum_displacement:.6f} m")
    print(
        f"Maximum displacement after settling: "
        f"{maximum_test_displacement:.6f} m"
    )

    print("\nMaximum deformation after settling:")

    for voxel_id, deformation in maximum_test_deformation.items():
        print(f"Voxel {voxel_id}: {deformation:.6f} m")


    for voxel_id, deformation in maximum_deformation.items():
        print(
            f"Voxel {voxel_id} maximum deformation: "
            f"{deformation:.6f} m"
        )

    print(f"\nCSV: {csv_path}")
    print(f"XML: {xml_path}")

    print(
        f"Wall-clock runtime: "
        f"{time.time() - start_wall_time:.2f} seconds"
    )

    if viewer is not None:
        viewer.close()

    return {
        "experiment": experiment,
        "mode": mode,
        "maximum_displacement": maximum_displacement,
        "maximum_deformation": maximum_deformation,
        "csv": csv_path,
        "xml": xml_path,
    }

def main():
    # anything with -- is an argument you can shove into the terminal when running script
    parser = argparse.ArgumentParser(
        description="MuJoCo voxel material stiffness experiments."
    )

    parser.add_argument(
        "--experiment",
        choices=EXPERIMENTS + ["all"],
        default="all",
    )

    parser.add_argument(
        "--mode",
        choices=["gravity", "force", "both"],
        default="both",
    )

    parser.add_argument(
        "--viewer",
        action="store_true",
    )

    args = parser.parse_args()

    experiments = (
        EXPERIMENTS
        if args.experiment == "all"
        else [args.experiment]
    )

    modes = (
        ["gravity", "force"]
        if args.mode == "both"
        else [args.mode]
    )

    results = []

    for experiment in experiments:
        for mode in modes:

            result = run_experiment(
                experiment=experiment,
                mode=mode,
                viewer_enabled=args.viewer,
            )

            results.append(result)

    print("\n" + "=" * 65)
    print("ALL EXPERIMENTS COMPLETED")
    print("=" * 65)

    for result in results:
        print(
            f"{result['experiment']:25s} "
            f"{result['mode']:10s} "
            f"displacement="
            f"{result['maximum_displacement']:.5f} m"
        )

if __name__ == "__main__":
    main()
