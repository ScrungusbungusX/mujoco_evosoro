from dataclasses import dataclass

@dataclass(frozen=True)
class EvaluationConfig:
    # Settings controlling candidate locomotion evaluation

    settle_time: float = 1.0
    simulation_duration: float = 10.0
    #force_strength: float = 10.0
    target_distance: float = 2.0
    success_distance: float = 0.15
    deformation_sample_interval: int = 10
    trajectory_sample_interval: int = 20

DEFAULT_EVALUATION = EvaluationConfig()
