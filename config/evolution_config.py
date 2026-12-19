from dataclasses import dataclass

@dataclass(frozen=True)
class EvolutionFitnessConfig:
    # Scoring parameters used exclusively by DEAP evolution

    cube_penalty: float = 0.25
    success_bonus: float = 25.0
    deformation_weight: float = 2.0
    failure_fitness: float = -100.0
    path_efficiency_weight: float = 15.0
    backward_travel_weight: float = 10.0
    lateral_travel_weight: float = 20.0
    lateral_displacement_weight: float = 3.0

DEFAULT_EVOLUTION_FITNESS = EvolutionFitnessConfig()
