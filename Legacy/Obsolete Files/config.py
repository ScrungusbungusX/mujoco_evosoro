from pathlib import Path
import torch

# Explicit CPU configuration: CUDA is not available on this machine
# Fuck you Nvidia
DEVICE = torch.device("cpu")

SEED = 7
HIDDEN_SIZE = 128

# Keeping this first run small, software/pipeline test
FRAMES_PER_BATCH = 256
TOTAL_FRAMES = 20_000
MINI_BATCH_SIZE = 64
PPO_EPOCHS = 4

LEARNING_RATE = 3e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPSILON = 0.2
ENTROPY_COEFF = 0.01
MAX_GRAD_NORM = 1.0

OUTPUT_DIR = Path("results")
CHECKPOINT_DIR = Path("models")
