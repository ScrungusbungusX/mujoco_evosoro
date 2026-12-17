import mujoco
import numpy as np
from environment.mujoco_loader import load_robot_model

def get_structural_edges(robot):
    # Extract unique mesh edges from the continuous tetrahedral mesh

    _, elements, _, _ = generate_mesh(robot)
    # Wtf is this enchanted table nonsense?
    edges = set()

    for tetra in elements:
        for a, b in combinations(tetra, 2):
            edges.add(tuple(sorted((a, b))))

    return np.asarray(sorted(edges), dtype=int)

def evaluate_passive_movement(
    robot,
    simulation_steps=5000,
    start_step=1999,
    slope_angle=10.0,
):
    # Evaluate passive movement in MuJoCo
    # No actuators or external control forces are applied
    # Measures displacement and structural deformation

    if simulation_steps <= start_step:
        raise ValueError(
            "simulation_steps must be greater than start_step."
        )

    model = load_robot_model(robot)
    data = mujoco.MjData(model)

    downhill_angle = np.radians(slope_angle)
    downhill = np.array([
        np.cos(downhill_angle),
        0.0,
        -np.sin(downhill_angle),
    ])

    mujoco.mj_forward(model, data)

    initial_positions = data.flexvert_xpos.reshape(-1, 3).copy()

    edges = get_structural_edges(robot)
    edge_a = edges[:, 0]
    edge_b = edges[:, 1]

    rest_lengths = np.linalg.norm(
        initial_positions[edge_a] - initial_positions[edge_b],
        axis=1
    )

    if np.any(rest_lengths <= 0):
        raise ValueError("Invalid structural edge length detected.")

    start_position = None
    strain_samples = []

    for step in range(simulation_steps):
        mujoco.mj_step(model, data)

        positions = data.flexvert_xpos.reshape(-1, 3)

        if step == start_step:
            start_position = positions.mean(axis=0).copy()

        if step >= start_step:
            current_lengths = np.linalg.norm(
                positions[edge_a] - positions[edge_b],
                axis=1
            )

            absolute_strain = np.abs(
                (current_lengths - rest_lengths) / rest_lengths
            )

            strain_samples.append(absolute_strain)

    final_position = (
        data.flexvert_xpos.reshape(-1, 3).mean(axis=0).copy()
    )

    if start_position is None:
        raise RuntimeError("Simulation did not reach start_step.")

    displacement = float(
        np.dot(final_position - start_position, downhill)
    )

    evaluation_duration = (
        simulation_steps - start_step
    ) * model.opt.timestep

    average_speed = displacement / evaluation_duration

    strain_samples = np.concatenate(strain_samples)

    return {
        "displacement": displacement,
        "average_speed": float(average_speed),
        "duration": float(evaluation_duration),
        "cube_count": len(robot.cubes),
        "start_position": start_position.tolist(),
        "final_position": final_position.tolist(),

        "mean_abs_strain": float(np.mean(strain_samples)),
        "max_abs_strain": float(np.max(strain_samples)),
        "p95_abs_strain": float(np.percentile(strain_samples, 95)),
        "extreme_strain_fraction": float(
            np.mean(strain_samples > 0.25)
        ),
    }
