import csv
from pathlib import Path
import mujoco
import numpy as np
from morphology.xml_generator import generate_xml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SIMULATION_STEPS = 5000
START_STEP = 1999   # Same as before, gravity and settle time
SAMPLE_INTERVAL = 10

# Should probably comment a bit more, been rather lazy with that
def get_cube_states(model, data, robot, initial_vertices=None):
    # Extract position and deformation information for each cube
    # Each flexcomp corresponds to one cube in the same order as robot.cubes

    vertices = data.flexvert_xpos.reshape(-1, 3)

    cube_states = []

    for index, cube in enumerate(robot.cubes):
        start = int(model.flex_vertadr[index])
        count = int(model.flex_vertnum[index])

        cube_vertices = vertices[start:start + count]

        position = cube_vertices.mean(axis=0)

        # Measure deformation independently of overall translation
        if initial_vertices is not None:
            initial = initial_vertices[index]
            initial_center = initial.mean(axis=0)

            current_centered = cube_vertices - position
            initial_centered = initial - initial_center

            deformation = float(
                np.sqrt(
                    np.mean(
                        np.sum(
                            (current_centered - initial_centered) ** 2,
                            axis=1
                        )
                    )
                )
            )
        else:
            deformation = 0.0

        cube_states.append({
            "cube_id": cube.cube_id,
            "position": position.copy(),
            "deformation": deformation,
        })

    return cube_states

def get_total_contact_force(model, data):
    # Calculate the sum of active contact force magnitudes
    total_force = 0.0

    for contact_index in range(data.ncon):
        force = np.zeros(6)

        mujoco.mj_contactForce(
            model,
            data,
            contact_index,
            force
        )

        total_force += np.linalg.norm(force[:3])

    return float(total_force)

def evaluate_robot_detailed(
    robot,
    sample_interval=SAMPLE_INTERVAL
):

    # Run one detailed simulation
    # Returns performance metrics and trajectory

    if sample_interval < 1:
        raise ValueError("sample_interval must be at least 1")

    xml = generate_xml(robot)

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    timestep = model.opt.timestep

    initial_states = get_cube_states(model, data, robot)

    initial_vertices = []

    vertices = data.flexvert_xpos.reshape(-1, 3)

    for index in range(len(robot.cubes)):
        start = int(model.flex_vertadr[index])
        count = int(model.flex_vertnum[index])

        initial_vertices.append(
            vertices[start:start + count].copy()
        )

    previous_position = vertices.mean(axis=0).copy()
    previous_velocity = np.zeros(3)

    previous_cube_positions = [
        state["position"].copy()
        for state in initial_states
    ]

    previous_cube_velocities = [
        np.zeros(3)
        for _ in robot.cubes
    ]

    start_position = None
    trajectory = []

    velocities = []
    accelerations = []

    final_position = None

    for step in range(SIMULATION_STEPS):
        mujoco.mj_step(model, data)

        current_states = get_cube_states(
            model,
            data,
            robot,
            initial_vertices
        )

        current_vertices = data.flexvert_xpos.reshape(-1, 3)
        current_position = current_vertices.mean(axis=0).copy()

        # Global centre of mass velocity and acceleration
        # I think it works now
        velocity = (
            current_position - previous_position
        ) / timestep

        acceleration = (
            velocity - previous_velocity
        ) / timestep

        # Individual cube velocity and acceleration
        cube_records = []

        for index, state in enumerate(current_states):
            cube_position = state["position"]

            cube_velocity = (
                cube_position - previous_cube_positions[index]
            ) / timestep

            cube_acceleration = (
                cube_velocity - previous_cube_velocities[index]
            ) / timestep

            cube_records.append({
                "cube_id": state["cube_id"],
                "position": cube_position.copy(),
                "velocity": cube_velocity.copy(),
                "acceleration": cube_acceleration.copy(),
                "deformation": state["deformation"],
            })

            previous_cube_positions[index] = cube_position.copy()
            previous_cube_velocities[index] = cube_velocity.copy()

        previous_position = current_position.copy()
        previous_velocity = velocity.copy()

        final_position = current_position.copy()

        # Record the position after the initial settling period
        if step == START_STEP:
            start_position = current_position.copy()
        
        in_contact = data.ncon > 0

        # Only calculate performance metrics after the start point
        if step >= START_STEP:
            velocities.append(float(np.linalg.norm(velocity)))
            accelerations.append(float(np.linalg.norm(acceleration)))

        # Store sampled trajectory data
        if (
            step >= START_STEP
            and (step - START_STEP) % sample_interval == 0
        ):
            trajectory.append({
                "time": (step - START_STEP) * timestep,
                "position": current_position.copy(),
                "velocity": velocity.copy(),
                "acceleration": acceleration.copy(),
                "speed": float(np.linalg.norm(velocity)),
                "acceleration_magnitude": float(
                    np.linalg.norm(acceleration)),
                "total_contact_force": get_total_contact_force(model,data),
                "cubes": cube_records,
                "in_contact": in_contact,
            })

    if start_position is None or final_position is None:
        raise RuntimeError("Simulation did not produce valid positions")

    slope_angle = np.radians(10)
    # Oh I actually did do downhill
    downhill = np.array([
        np.cos(slope_angle),
        0,
        -np.sin(slope_angle)
    ])

    displacement = float(
        np.dot(final_position - start_position, downhill)
    )

    duration = (
        SIMULATION_STEPS - 1 - START_STEP
    ) * timestep

    average_velocity = displacement / duration

    metrics = {
        "displacement": displacement,
        "duration": duration,
        "average_velocity": float(average_velocity),
        "maximum_velocity": float(max(velocities)),
        "average_acceleration": float(np.mean(accelerations)),
        "maximum_acceleration": float(max(accelerations)),
    }

    return {
        "metrics": metrics,
        "trajectory": trajectory,
    }

def evaluate_robot(robot, trials=3):
    # Run multiple trials and return the mean displacement
    # I'm too lazy to check on it so I'd rather leave it for a couple hours
    # Retains the original interface for compatibility 
    # ^ MorphologyEnv and the experiment runner

    scores = []

    for _ in range(trials):
        result = evaluate_robot_detailed(robot)
        scores.append(result["metrics"]["displacement"])

    return float(np.mean(scores))

def run_experiments(experiments, trials=3):
    # Evaluate multiple robot configurations
    results = []

    for name, robot in experiments.items():
        print(f"\nEvaluating: {name}")

        scores = []

        for trial in range(trials):
            result = evaluate_robot_detailed(robot)
            displacement = result["metrics"]["displacement"]

            scores.append(displacement)

            print(
                f"  Trial {trial + 1}: "
                f"{displacement:.9f} m"
            )

        mean = float(np.mean(scores))
        std = float(np.std(scores))

        print(f"  Mean: {mean:.9f} m")
        print(f"  Std:  {std:.9f} m")

        results.append({
            "name": name,
            "scores": scores,
            "mean": mean,
            "std": std,
        })

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPARISON")
    print("=" * 65)

    print(f"{'Configuration':<35} {'Mean (m)':>12} {'Std (m)':>12}")
    print("-" * 65)

    for result in results:
        print(
            f"{result['name']:<35} "
            f"{result['mean']:>12.9f} "
            f"{result['std']:>12.9f}"
        )

    return results

def save_results(results, filename=None):
    # Save experiment displacement results to CSV
    if filename is None:
        path = PROJECT_ROOT / "results" / "experiments.csv"
    else:
        path = Path(filename)

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "configuration",
            "trial",
            "displacement",
            "mean",
            "std"
        ])

        for result in results:
            for trial_number, score in enumerate(
                result["scores"],
                start=1
            ):
                writer.writerow([
                    result["name"],
                    trial_number,
                    score,
                    result["mean"],
                    result["std"]
                ])

    print(f"\nResults saved to {path}")

def save_trajectory(result, filename):
    # Save a detailed trajectory as JSON.
    # NumPy arrays are converted into ordinary lists so that
    # the resulting file can be inspected or loaded elsewhere

    import json

    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()

        if isinstance(value, (np.float32, np.float64)):
            return float(value)

        if isinstance(value, dict):
            return {
                key: convert(item)
                for key, item in value.items()
            }

        if isinstance(value, list):
            return [convert(item) for item in value]

        return value

    path = Path(filename)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    path.parent.mkdir(parents=True, exist_ok=True)

    output = convert(result)

    with path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print(f"Trajectory saved to {path}")
