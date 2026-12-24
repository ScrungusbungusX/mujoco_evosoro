#!/bin/bash
python - <<'PY'
import torch
import numpy
import mujoco
import gymnasium
import stable_baselines3

print("PyTorch:", torch.__version__)
print("HIP:", torch.version.hip)
print("GPU:", torch.cuda.get_device_name(0))
print("NumPy:", numpy.__version__)
print("MuJoCo:", mujoco.__version__)
print("Gymnasium:", gymnasium.__version__)
print("Stable-Baselines3:", stable_baselines3.__version__)
PY
