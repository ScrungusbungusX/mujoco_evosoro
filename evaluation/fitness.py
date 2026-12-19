import math

def calculate_fitness(
    displacement,
    cube_count,
    mean_abs_strain=0.0,
    p95_abs_strain=0.0,
    extreme_strain_fraction=0.0,
    cube_penalty=0.25,
    displacement_scale=100.0,
    mean_strain_weight=5.0,
    p95_strain_weight=2.0,
    extreme_strain_weight=10.0,
):
    # Calculate fitness for passive morphology evaluation
    values = (
        displacement,
        cube_count,
        mean_abs_strain,
        p95_abs_strain,
        extreme_strain_fraction,
    )

    if not all(math.isfinite(float(value)) for value in values):
        return -100.0

    if (
        mean_abs_strain < 0.0
        or p95_abs_strain < 0.0
        or not 0.0 <= extreme_strain_fraction <= 1.0
        or cube_count < 1
    ):
        return -100.0

    reward = float(displacement) * displacement_scale
    reward -= cube_penalty * max(0, cube_count - 1)
    reward -= mean_strain_weight * mean_abs_strain
    reward -= p95_strain_weight * p95_abs_strain
    reward -= extreme_strain_weight * extreme_strain_fraction

    return float(reward)
