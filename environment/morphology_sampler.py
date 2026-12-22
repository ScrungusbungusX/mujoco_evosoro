import random
from evolution.genome import create_individual, decode_genome

class MorphologySampler:
    # Generate reproducible random robot morphologies
    def __init__(self, seed=42):
        self.seed = seed
        self.sample_count = 0
        self.last_seed = None
        self.last_genome = None

    def sample(self, seed=None):
        sample_seed = (
            self.seed + self.sample_count
            if seed is None
            else seed
        )

        # Preserve the application's global random state
        previous_state = random.getstate()

        try:
            random.seed(sample_seed)
            genome = create_individual()
            robot = decode_genome(genome)
        finally:
            random.setstate(previous_state)

        self.last_seed = sample_seed
        self.last_genome = genome
        self.sample_count += 1

        return robot
