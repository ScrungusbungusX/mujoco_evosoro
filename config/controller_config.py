from dataclasses import dataclass

@dataclass(frozen=True)
class CPGConfig:
    # Baseline parameters for the central pattern generator

    amplitude: float = 0.8
    frequency: float = 1.0
    phase_offset: float = 1.5707963267948966
    # I don't recall how I got this number

    direction: str = "x"
    reverse: bool = False

DEFAULT_CPG = CPGConfig()
