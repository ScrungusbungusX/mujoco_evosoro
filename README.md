# MuJoCo morphology RL starter

THIS IS OLD I HAVEN'T UPDATED IT YET I'M DOING THIS RATHER LATE

This is a CPU-first TorchRL/PPO starter project. The included `ToyMorphologyEnv`
is only a placeholder used to test the PPO pipeline. It does **not** simulate
MuJoCo, soft bodies, locomotion, or the eventual A-to-B reward.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

If the installed TorchRL version reports an API incompatibility, record the
complete traceback and the versions printed by:

```bash
python -c "import torch, torchrl, tensordict, gymnasium; print(torch.__version__, torchrl.__version__, tensordict.__version__, gymnasium.__version__)"
```

## What the placeholder task does

The agent starts with a cube in the centre of a 3x3x3 grid. It chooses cells
to add, with face-adjacency required. Action 27 finishes construction. A fixed
target pattern provides a synthetic terminal reward, and extra cubes have a
small cost. This tests discrete PPO action selection and training mechanics.

## Next integration steps

1. Replace the synthetic terminal score with a MuJoCo evaluation result.
2. Add a morphology data structure containing cube positions, dimensions,
   Young's modulus, damping, and connection pairs.
3. Generate the MuJoCo XML from that data structure.
4. Evaluate each completed morphology under identical A/B start and target
   conditions, and return the measured reward to the environment.

The final reward should be based on measured progress toward B, with an explicit
cube-count penalty and a controlled penalty for invalid/failed simulations.
