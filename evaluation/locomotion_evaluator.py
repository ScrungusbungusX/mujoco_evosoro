import time
import mujoco
import numpy as np
from morphology.xml_generator import generate_xml
from controller.cpg_controller import CPGController
from controller.actuation import VoxelActuator
from config.simulation_config import DEFAULT_SIMULATION
from config.controller_config import DEFAULT_CPG
from config.actuation_config import DEFAULT_ACTUATION
from config.evaluation_config import DEFAULT_EVALUATION

TIMESTEP = DEFAULT_SIMULATION.timestep
SETTLE_TIME = DEFAULT_EVALUATION.settle_time
SIMULATION_DURATION = DEFAULT_EVALUATION.simulation_duration
TARGET_DISTANCE = DEFAULT_EVALUATION.target_distance
SUCCESS_DISTANCE = DEFAULT_EVALUATION.success_distance
FORCE_STRENGTH = DEFAULT_ACTUATION.force_strength
CPG_AMPLITUDE = DEFAULT_CPG.amplitude
CPG_FREQUENCY = DEFAULT_CPG.frequency
CPG_PHASE_OFFSET = DEFAULT_CPG.phase_offset
CPG_DIRECTION = DEFAULT_CPG.direction
DEFORMATION_SAMPLE_INTERVAL = (DEFAULT_EVALUATION.deformation_sample_interval)
TRAJECTORY_SAMPLE_INTERVAL = (DEFAULT_EVALUATION.trajectory_sample_interval)

slope = DEFAULT_SIMULATION.use_slope

# Robot measurements

def get_robot_body_ids(model):
    # Find robot bodies with non-zero mass

    return np.where(
        (model.body_mass > 0.0)
        & (np.arange(model.nbody) != 0)
    )[0]

def get_robot_com(model, data, body_ids):
    # Calculate the mass-weighted robot centre of mass
    masses = model.body_mass[body_ids]
    positions = data.xipos[body_ids]

    total_mass = np.sum(masses)

    if total_mass <= 0:
        raise RuntimeError(
            "Robot has no measurable mass."
        )

    return np.sum(
        positions * masses[:, None],
        axis=0,
    ) / total_mass

def get_deformations(
    model,
    data,
    body_ids,
    reference_positions,
    initial_com,
):

    # Estimate deformation relative to the initial robot shape
    # Note: rotation is currently included in this estimate

    current_positions = data.xipos[body_ids]
    current_com = get_robot_com(
        model,
        data,
        body_ids,
    )

    translation = current_com - initial_com

    relative_displacement = (
        current_positions
        - reference_positions
        - translation
    )

    return np.linalg.norm(
        relative_displacement,
        axis=1,
    )

# Candidate evaluation

def evaluate_candidate(robot):
    # Evaluate one evolved morphology in MuJoCo
    # Every candidate uses the same baseline CPG controller and actuator settings
    # Returns locomotion and deformation measurements

    start_time = time.perf_counter()

    # Build a fresh MuJoCo model for this candidate
    xml = generate_xml(
        robot,
        slope=False,
        rotation=0.0,
        heterogeneous=True,
    )

    model = mujoco.MjModel.from_xml_string(xml)
    model.opt.timestep = TIMESTEP
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE

    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    # Shared actuator and baseline controller
    actuator = VoxelActuator(
        model,
        robot,
        force_strength=FORCE_STRENGTH,
    )
   
    controller = CPGController(
        amplitude=CPG_AMPLITUDE,
        frequency=CPG_FREQUENCY,
        phase_offset=CPG_PHASE_OFFSET,
        direction=CPG_DIRECTION,
        reverse=DEFAULT_CPG.reverse,
    )

    body_ids = get_robot_body_ids(model)

    if len(body_ids) == 0:
        raise RuntimeError(
            "No robot bodies with mass were found."
        )

    # Settling period
    settle_steps = int(
        SETTLE_TIME / TIMESTEP
    )

    for _ in range(settle_steps):
        data.xfrc_applied[:] = 0.0
        mujoco.mj_step(model, data)

    # Record the settled starting shape
    reference_positions = data.xipos[body_ids].copy()

    initial_com = get_robot_com(
        model,
        data,
        body_ids,
    )

    # Target is positioned along positive X
    target_position = (
        initial_com
        + np.array([TARGET_DISTANCE, 0.0, 0.0])
    )

    initial_distance = float(
        np.linalg.norm(
            target_position - initial_com
        )
    )

    # Keep trajectory as a list during simulation
    trajectory = [
        initial_com.copy()
    ]

    # Active simulation
    simulation_steps = int(
        SIMULATION_DURATION / TIMESTEP
    )

    deformation_samples = []
    maximum_deformation = 0.0

    minimum_target_distance = float("inf")
    time_at_minimum_distance = 0.0

    for step in range(simulation_steps):
        actions = controller.get_actions(
            data.time,
            robot,
        )

        data.xfrc_applied[:] = 0.0

        actuator.apply(
            data,
            actions,
        )

        mujoco.mj_step(model, data)

        # Duplicate code wooooo
        current_com = get_robot_com(
            model,
            data,
            body_ids,
        )

        current_distance = float(
            np.linalg.norm(target_position - current_com)
        )

        if current_distance < minimum_target_distance:
            minimum_target_distance = current_distance
            time_at_minimum_distance = data.time

        # Record position every 20 simulation steps
        if step % TRAJECTORY_SAMPLE_INTERVAL == 0:
            trajectory.append(
                get_robot_com(
                    model,
                    data,
                    body_ids,
                ).copy()
            )

        # Measure deformation periodically instead of every timestep
        if (
            step % DEFORMATION_SAMPLE_INTERVAL == 0
            or step == total_steps - 1
        ):
            deformation = calculate_deformation(
                model,
                data,
                body_ids,
                initial_body_positions,
                initial_com,
            )

            if len(deformation) > 0:
                maximum_deformation = max(
                    maximum_deformation,
                    float(np.max(deformation)),
                )

                deformation_samples.append(
                    float(np.mean(deformation))
                )

    # Final robot position
    final_com = get_robot_com(
        model,
        data,
        body_ids,
    )

    trajectory.append(
        final_com.copy()
    )

    # Convert trajectory once all positions are collected
    trajectory = np.asarray(
        trajectory,
        dtype=float,
    )

    # Final distance from target
    final_distance = float(
        np.linalg.norm(
            target_position - final_com
        )
    )

    # Distance moved towards the target
    # Positive means progress, negative means moving away
    target_progress = (
        initial_distance - final_distance
    )

    # Calculate movement between recorded positions
    movement = np.diff(
        trajectory,
        axis=0,
    )

    forward_changes = movement[:, 0]
    lateral_changes = movement[:, 1]

    # Final displacement vector
    displacement_vector = (
        final_com - initial_com
    )

    displacement = float(
        np.linalg.norm(displacement_vector)
    )

    forward_displacement = float(
        displacement_vector[0]
    )

    lateral_displacement = float(
        displacement_vector[1]
    )

    # Total forward and backward travel
    forward_travel = float(
        np.sum(np.abs(forward_changes))
    )

    forward_positive_travel = float(
        np.sum(
            np.maximum(forward_changes, 0.0)
        )
    )

    backward_travel = float(
        np.sum(
            np.maximum(-forward_changes, 0.0)
        )
    )

    # Total lateral travel
    lateral_travel = float(
        np.sum(np.abs(lateral_changes))
    )

    # Total 3D path length
    path_length = float(
        np.sum(
            np.linalg.norm(
                movement,
                axis=1,
            )
        )
    )

    # How directly the robot travelled
    path_efficiency = (
        displacement / path_length
        if path_length > 1e-8
        else 0.0
    )

    # How consistently the robot travelled forwards
    direction_consistency = (
        forward_displacement / forward_travel
        if forward_travel > 1e-8
        else 0.0
    )

    # Proportion of movement spent travelling sideways
    lateral_ratio = (
        lateral_travel / path_length
        if path_length > 1e-8
        else 0.0
    )

    # Average deformation across the simulation
    mean_deformation = (
        float(np.mean(deformation_samples))
        if deformation_samples
        else 0.0
    )

    # Determine whether the candidate reached the target
    success = (
        final_distance <= SUCCESS_DISTANCE
    )

    evaluation_time = (
        time.perf_counter() - start_time
    )

    # Collect evaluation results
    metrics = {
        "initial_distance": initial_distance,
        "final_distance": final_distance,
        "target_progress": float(target_progress),

        "displacement": displacement,
        "forward_displacement": forward_displacement,
        "lateral_displacement": lateral_displacement,

        "mean_deformation": mean_deformation,
        "max_deformation": maximum_deformation,

        "success": success,
        "evaluation_time": evaluation_time,

        "forward_travel": forward_travel,
        "forward_positive_travel": forward_positive_travel,
        "backward_travel": backward_travel,
        "lateral_travel": lateral_travel,

        "path_length": path_length,
        "path_efficiency": path_efficiency,
        "direction_consistency": direction_consistency,
        "lateral_ratio": lateral_ratio,

        "minimum_target_distance": minimum_target_distance,
        "time_at_minimum_distance": time_at_minimum_distance,
    }

    # Reject invalid simulation results
    for name, value in metrics.items():
        if isinstance(value, (int, float, np.number)):
            if not np.isfinite(value):
                raise RuntimeError(
                    f"Non-finite evaluation metric: {name}={value}"
                )

    return metrics
