import argparse
import csv
import time
from pathlib import Path
from datetime import datetime
import mujoco
import mujoco.viewer
import numpy as np
from morphology.generator import generate_random_robot
from morphology.xml_generator import generate_xml, generate_mesh
from controller.cpg_controller import CPGController
from controller.actuation import VoxelActuator
from controller.voxel_visualiser import VoxelVisualiser

# Arguments
parser = argparse.ArgumentParser(
    description="Test soft robot actuation"
)

parser.add_argument(
    "--mode",
    choices=["none", "synchronous", "wave"],
    default="wave",
)

parser.add_argument("--force", type=float, default=2.0)
parser.add_argument("--viewer", action="store_true")
parser.add_argument("--slope", action="store_true")

args = parser.parse_args()

# Configuration
ACTUATION_MODE = args.mode
FORCE_STRENGTH = args.force
SHOW_VIEWER = args.viewer
USE_SLOPE = args.slope

VOXEL_COUNT = 3

SETTLE_TIME = 2.5
ACTIVE_DURATION = 5.0
SIMULATION_DURATION = SETTLE_TIME + ACTIVE_DURATION

SAMPLE_INTERVAL = 0.1
REPORT_INTERVAL = 0.5

# Generate morphology and model
robot = generate_random_robot(
    cube_count=VOXEL_COUNT,
    seed=42,
    voxel_size=0.3,
    count=(4, 4, 4),
)

xml = generate_xml(robot, slope=USE_SLOPE)

model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

print("\n MORPHOLOGY GRID POSITIONS")

for cube in robot.cubes:
    print(
        f"Voxel ID: {cube.cube_id} | "
        f"Grid position: {cube.grid_position}"
    )

# Export simulation XML
export_path = Path(__file__).resolve().parent / "active_actuation_export.xml"

mujoco.mj_saveLastXML(
    str(export_path),
    model,
)

print(f"\nSimulation XML exported to: {export_path}")
mujoco.mj_forward(model, data)

# Controller and actuator
controller = CPGController(
    amplitude=1.0,
    frequency=1.0,
    phase_offset=1.57,
)

actuator = VoxelActuator(
    model,
    robot,
    force_strength=FORCE_STRENGTH,
)

visualiser = VoxelVisualiser(
    model,
    robot,
    line_width=0.004,
)

print("\n ACTUATOR CONFIGURATION CHECK")
print(f"CLI force argument: {args.force}")
print(f"Actuator bulk modulus: {actuator.bulk_modulus}")
print(f"Expected bulk modulus: {args.force * 1000.0}")

_, _, voxel_vertex_map, _ = generate_mesh(robot)
# Still looks awful to stare at

voxel_vertex_ids = {
    cube.cube_id: np.asarray(
        sorted(voxel_vertex_map[cube.cube_id]),
        dtype=int,
    )
    for cube in robot.cubes
}

# Measurement functions
def get_com():
    body_ids = np.unique(
        model.flex_vertbodyid[:model.nflexvert]
    )

    body_ids = body_ids[body_ids >= 0]

    masses = model.body_mass[body_ids]
    total_mass = np.sum(masses)

    if total_mass <= 0:
        return np.mean(data.flexvert_xpos, axis=0)

    positions = data.xipos[body_ids]

    return np.average(
        positions,
        axis=0,
        weights=masses,
    )

def get_deformations(reference_positions):
    current_positions = data.flexvert_xpos

    results = []

    for cube in robot.cubes:

        ids = voxel_vertex_ids[cube.cube_id]

        reference = reference_positions[ids]
        current = current_positions[ids]

        reference_distances = np.linalg.norm(
            reference[:, None, :] - reference[None, :, :],
            axis=2,
        )

        current_distances = np.linalg.norm(
            current[:, None, :] - current[None, :, :],
            axis=2,
        )

        upper = np.triu_indices(len(ids), k=1)

        differences = (
            current_distances[upper]
            - reference_distances[upper]
        )

        deformation = np.sqrt(
            np.mean(differences ** 2)
        )

        results.append(float(deformation))

    return results

def get_actions(simulation_time):
    active_time = simulation_time - SETTLE_TIME

    if ACTUATION_MODE == "none":

        return {
            cube.cube_id: 0.0
            for cube in robot.cubes
        }

    if ACTUATION_MODE == "synchronous":

        activation = controller.amplitude * np.sin(
            2.0 * np.pi
            * controller.frequency
            * active_time
        )

        return {
            cube.cube_id: activation
            for cube in robot.cubes
        }

    if ACTUATION_MODE == "wave":

        return controller.get_actions(
            active_time,
            robot,
        )

    raise ValueError(ACTUATION_MODE)

# CSV measurement storage
samples = []

def record_sample(
    elapsed,
    com,
    velocity,
    initial_com,
    reference_positions,
    actions,
):

    displacement = com - initial_com

    deformations = get_deformations(
        reference_positions
    )

    row = {
        "time": elapsed,
        "com_x": com[0],
        "com_y": com[1],
        "com_z": com[2],
        "velocity_x": velocity[0],
        "velocity_y": velocity[1],
        "velocity_z": velocity[2],
        "speed": np.linalg.norm(velocity),
        "displacement_x": displacement[0],
        "displacement_y": displacement[1],
        "displacement_z": displacement[2],
        "total_displacement": np.linalg.norm(displacement),
        "contacts": data.ncon,
        "max_activation": max(
            abs(value) for value in actions.values()
        ),
        "mean_deformation": np.mean(deformations),
        "max_deformation": np.max(deformations),
    }

    for cube, deformation in zip(robot.cubes, deformations):

        row[f"voxel_{cube.cube_id}_deformation"] = deformation

    samples.append(row)

# Simulation
print("\n ACTIVE LOCOMOTION TEST")
print("Voxels:", robot.voxel_count)
print("Flex vertices:", model.nflexvert)
print("Actuation mode:", ACTUATION_MODE)
print("Force strength:", FORCE_STRENGTH)
print("Slope enabled:", USE_SLOPE)
print("Viewer enabled:", SHOW_VIEWER)
print("Sampling interval:", SAMPLE_INTERVAL)
print("Simulation duration:", SIMULATION_DURATION)

viewer = None
initial_com = None
reference_positions = None
previous_com = None
previous_sample_time = None
next_sample_time = None
latest_sample_speed = 0.0
last_reported = -1
# Timing accumulators
actuator_time_total = 0.0
physics_time_total = 0.0
timing_steps = 0

start_time = time.perf_counter()

try:
    if SHOW_VIEWER:
        viewer = mujoco.viewer.launch_passive(
            model,
            data,
        )

    while data.time < SIMULATION_DURATION:
        if viewer is not None and not viewer.is_running():
            break

        data.xfrc_applied[:] = 0.0
        # Active phase
        if data.time >= SETTLE_TIME:

            if initial_com is None:

                initial_com = get_com()

                reference_positions = (
                    data.flexvert_xpos.copy()
                )

                previous_com = initial_com.copy()
                previous_sample_time = data.time

                next_sample_time = (
                    data.time + SAMPLE_INTERVAL
                )

                print("\n=== ACTUATION STARTED ===")
                print("Simulation time:", data.time)
                print("Starting COM:", initial_com)

                initial_actions = get_actions(data.time)

                record_sample(
                    0.0,
                    initial_com,
                    np.zeros(3),
                    initial_com,
                    reference_positions,
                    initial_actions,
                )

            actions = get_actions(data.time)

            # Measure actuator execution time
            timing_start = time.perf_counter()

            actuator.apply(data, actions)

            actuator_ms = (
                time.perf_counter() - timing_start
            ) * 1000.0

            actuator_time_total += actuator_ms

        else:
            actions = {
                cube.cube_id: 0.0
                for cube in robot.cubes
            }

            actuator_ms = 0.0

        # Advance physics

        timing_start = time.perf_counter()

        mujoco.mj_step(model, data)

        physics_ms = (
            time.perf_counter() - timing_start
        ) * 1000.0

        physics_time_total += physics_ms

        if initial_com is not None:
            timing_steps += 1

        if viewer is not None:
            visualiser.update(viewer, data)
            viewer.sync()

        # Record measurements

        if (
            initial_com is not None
            and data.time >= next_sample_time
        ):

            current_com = get_com()

            sample_delta = (
                data.time - previous_sample_time
            )

            velocity = (
                current_com - previous_com
            ) / sample_delta

            elapsed = data.time - SETTLE_TIME

            record_sample(
                elapsed,
                current_com,
                velocity,
                initial_com,
                reference_positions,
                actions,
            )

            latest_sample_speed = float(
                np.linalg.norm(velocity)
            )

            previous_com = current_com.copy()
            previous_sample_time = data.time

            next_sample_time += SAMPLE_INTERVAL

        # Progress reporting and performance
        interval = int(data.time / REPORT_INTERVAL)

        if interval > last_reported:

            last_reported = interval

            phase = (
                "Settling"
                if data.time < SETTLE_TIME
                else "Active"
            )

            print(
                f"Time: {data.time:.2f} | "
                f"Phase: {phase} | "
                f"Contacts: {data.ncon} | "
                f"COM speed: {latest_sample_speed:.5f}"
            )

            if timing_steps > 0:

                average_actuator_ms = (
                    actuator_time_total / timing_steps
                )

                average_physics_ms = (
                    physics_time_total / timing_steps
                )

                print(
                    f"  Average actuator: "
                    f"{average_actuator_ms:.3f} ms/step | "
                    f"Average MuJoCo: "
                    f"{average_physics_ms:.3f} ms/step",
                    flush=True,
                )

                actuator_time_total = 0.0
                physics_time_total = 0.0
                timing_steps = 0

finally:
    if viewer is not None:
        viewer.close()

    actuator.print_diagnostics()

# Final results

if initial_com is not None:

    final_com = get_com()

    displacement = final_com - initial_com

    total_displacement = np.linalg.norm(displacement)

    horizontal_displacement = np.linalg.norm(
        displacement[:2]
    )

    max_speed = max(
        (sample["speed"] for sample in samples),
        default=0.0,
    )

    max_deformation = max(
        (sample["max_deformation"] for sample in samples),
        default=0.0,
    )

    mean_deformation = np.mean([
        sample["mean_deformation"]
        for sample in samples
    ])

    print("\n RESULTS")
    print("Actuation mode:", ACTUATION_MODE)
    print("Force strength:", FORCE_STRENGTH)
    print("Slope enabled:", USE_SLOPE)

    print(
        f"Horizontal displacement: "
        f"{horizontal_displacement:.5f} m"
    )

    print(
        f"Vertical displacement: "
        f"{displacement[2]:.5f} m"
    )

    print(
        f"Total displacement: "
        f"{total_displacement:.5f} m"
    )

    print(f"Peak sampled COM speed: {max_speed:.5f} m/s")
    print(f"Maximum voxel deformation: {max_deformation:.6f} m")
    print(f"Mean voxel deformation: {mean_deformation:.6f} m")

    # Save CSV
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")    
    # I must be linux brained cause actually makes sense

    ground = "slope" if USE_SLOPE else "flat"

    filename = (
        f"actuation_{ACTUATION_MODE}_"
        f"force_{FORCE_STRENGTH:.2f}_"
        f"{ground}_{timestamp}.csv"
    )

    csv_path = results_dir / filename

    if samples:

        with open(csv_path, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=samples[0].keys(),
            )

            writer.writeheader()
            writer.writerows(samples)

        print("\nMeasurements saved to:", csv_path)

else:
    print("\nSimulation ended before the active phase.")

print(
    f"\nWall-clock simulation time: "
    f"{time.perf_counter() - start_time:.2f}s"
)
