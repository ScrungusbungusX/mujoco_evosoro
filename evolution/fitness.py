import math
# I dont think I can squeeze both into the same fitness file unfortunately
# Well I could but different code
# Anyway DONT MIX UP THE FITNESS FILES

def calculate_evolution_fitness(
    metrics,
    robot,
    cube_penalty=0.25,
    success_bonus=25.0,
    deformation_weight=2.0,
    failure_fitness=-100.0,
    path_efficiency_weight=15.0,
    backward_travel_weight=10.0,
    lateral_travel_weight=20.0,
    lateral_displacement_weight=3.0,
):

    # Calculate evolutionary fitness for a simulated robot morphology
    # This is exclusively the DEAP evolutionary fitness function.

    if metrics.get("failed", False):
        return float(failure_fitness)

    # TARGET PROGRESS

    if "target_progress" in metrics:
        initial_distance = float(
            metrics.get("initial_distance", 1.0)
        )

        progress = (
            float(metrics["target_progress"])
            / max(initial_distance, 1e-8)
        )

    elif (
        "initial_distance" in metrics
        and "final_distance" in metrics
    ):
        initial_distance = float(metrics["initial_distance"])
        final_distance = float(metrics["final_distance"])

        progress = (
            initial_distance - final_distance
        ) / max(initial_distance, 1e-8)

    else:
        raise ValueError(
            "Evaluator must provide target_progress or "
            "initial_distance and final_distance."
        )

    # DEFORMATION

    mean_deformation = float(
        metrics.get("mean_deformation", 0.0)
    )

    normalised_deformation = (
        mean_deformation / max(robot.voxel_size, 1e-8)
    )

    excessive_deformation = max(
        0.0,
        normalised_deformation - 0.25
    )

    # PATH EFFICIENCY

    path_efficiency = float(
        metrics.get("path_efficiency", 0.0)
    )

    path_efficiency = max(
        0.0,
        min(1.0, path_efficiency)
    )

    # BACKWARD MOVEMENT

    forward_travel = float(
        metrics.get("forward_travel", 0.0)
    )

    backward_travel = float(
        metrics.get("backward_travel", 0.0)
    )

    backward_ratio = (
        backward_travel / max(forward_travel, 1e-8)
    )

    backward_ratio = max(
        0.0,
        min(1.0, backward_ratio)
    )

    # LATERAL MOVEMENT

    lateral_ratio = float(
        metrics.get("lateral_ratio", 0.0)
    )

    lateral_ratio = max(
        0.0,
        min(1.0, lateral_ratio)
    )

    lateral_displacement = abs(
        float(metrics.get("lateral_displacement", 0.0))
    )

    # VALIDATION

    values = (
        progress,
        mean_deformation,
        path_efficiency,
        forward_travel,
        backward_travel,
        backward_ratio,
        lateral_ratio,
        lateral_displacement,
    )

    if not all(math.isfinite(value) for value in values):
        return float(failure_fitness)

    if mean_deformation < 0.0:
        return float(failure_fitness)

    # FITNESS CALCULATION

    success = bool(metrics.get("success", False))
    cube_count = len(robot.cubes)

    fitness = (
        100.0 * progress
        + success_bonus * float(success)
        + path_efficiency_weight * path_efficiency
        - backward_travel_weight * backward_ratio
        - lateral_travel_weight * lateral_ratio
        - lateral_displacement_weight * lateral_displacement
        - cube_penalty * max(0, cube_count - 1)
        - deformation_weight * excessive_deformation
    )

    print("\n EVOLUTION FITNESS BREAKDOWN")
    print(f"Progress contribution:    {100.0 * progress:.4f}")
    print(f"Path efficiency reward:   {path_efficiency_weight * path_efficiency:.4f}")
    print(f"Backward movement penalty:{-backward_travel_weight * backward_ratio:.4f}")
    print(f"Lateral travel penalty:   {-lateral_travel_weight * lateral_ratio:.4f}")
    print(f"Lateral displacement:     {-lateral_displacement_weight * lateral_displacement:.4f}")
    print(f"Deformation penalty:      {-deformation_weight * excessive_deformation:.4f}")
    print(f"Voxel penalty:            {-cube_penalty * max(0, cube_count - 1):.4f}")
    print(f"Success bonus:            {success_bonus * float(success):.4f}")
    print(f"Final fitness:            {fitness:.4f}")

    if not math.isfinite(fitness):
        return float(failure_fitness)

    return float(fitness)
