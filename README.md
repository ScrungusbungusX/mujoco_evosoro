# MuJoCo EvoSoro

A software development project investigating evolutionary algorithms and reinforcement learning for the generation and locomotion of deformable voxel-based robots in MuJoCo.

The project takes inspiration from EvoSoro and investigates the evolutionary design of soft robots using voxel-based morphologies and automated optimisation. This implementation explores a related approach using MuJoCo's simulation capabilities, with an emphasis on morphology generation, deformable-body simulation, actuation and locomotion.

The primary research focus is investigating how robot morphology influences locomotion performance, and how evolutionary algorithms and reinforcement learning can be used to search for effective morphologies.

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The project uses Python, MuJoCo and associated scientific computing and machine learning libraries. Refer to `requirements.txt` for the current dependency versions.

The main scripts provide entry points for the current experiments:

| Script | Purpose |
|---|---|
| `train_evolution.py` | Run the DEAP evolutionary morphology optimisation. |
| `train_locomotion.py` | Train the PPO locomotion controller. |
| `visualise_evolved_morphology.py` | Load and visualise an evolved morphology in MuJoCo. |
| `evaluate_locomotion.py` | Evaluate a trained locomotion model. |

Run scripts from the project root so that package imports resolve correctly. For example:

```bash
python train_evolution.py
```

```bash
python train_locomotion.py
```

```bash
python visualise_evolved_morphology.py
```

```bash
python evaluate_locomotion.py
```

The simulation is entirely virtual, the results are evaluated within the capabilities and limitations of MuJoCo rather than being presented as direct evidence of real-world soft-robot performance. MuJoCo is used to simulate voxel-based robots, including deformable structures represented using continuous tetrahedral meshes.

The morphology system tries to replicate features of Evosoro and supports different voxel types with varying properties, allowing different structural connections to be assigned within the same robot. The implementation uses MuJoCo Flex functionality. Simulation parameters and material properties are important experimental variables and should be recorded for reproducibility.

Robots are constructed from connected voxel-based structures, each voxel has a position and material type. Morphologies are validated to ensure that their voxel arrangements satisfy the project's structural constraints before being converted into MuJoCo models. The current implementation uses a direct voxel-based genome representation, allowing individual voxel properties and arrangements to be modified by evolutionary operators.

The project uses DEAP (Distributed Evolutionary Algorithms in Python) as its evolutionary computation framework with the evolutionary implementation using a generational Genetic Algorithm (GA). DEAP provides the framework and algorithmic components - the genetic algorithm and its operators are implemented within this project.

For the Reinforcement Learning (RL) algorithm, PPO (Proximal policy optimization) has been selected for investigating the neural network approach. The project contains separate PPO work relating to morphology selection and locomotion control.

The objective is to evolve morphologies that perform effectively under a consistent locomotion evaluation. The primary tasks have been split into two clear goals:

- Morphology optimisation: selecting voxel arrangements and material properties that produce effective robots.
- Locomotion control: learning or selecting control behaviour that moves a given robot towards a target.

The PPO morphology implementation is being developed towards the same morphology representation and evaluation pipeline used by the evolutionary algorithm. A controlled comparison will require both approaches to use equivalent search spaces, evaluation conditions and fitness calculations.

The controller system provides mechanisms for activating deformable robot structures. The Central Pattern Generator (CPG) controller is implemented to produce periodic actuation signals for active voxels. Its parameters include amplitude, frequency, phase offset and direction. The controller is intended to provide a reusable movement mechanism for morphology evaluation, independently of the optimisation algorithm generating the robot.

Candidate morphologies are evaluated through a shared locomotion evaluation process. The evaluator generates a MuJoCo model, applies the configured controller, simulates the robot and records performance metrics. A shared fitness function converts evaluation metrics into a score. Its components include target progress, path efficiency, movement penalties, deformation penalties and morphology complexity.

Metrics include:

- Progress towards the target.
- Final and minimum target distance.
- Total displacement.
- Forward and lateral movement.
- Path efficiency.
- Direction consistency.
- Deformation measurements.
- Target success.
- Simulation and evaluation duration.

The same evaluator and fitness function are intended to be used by both evolutionary and reinforcement learning morphology optimisation. Thus, a meaningful comparison between DEAP and PPO requires controlled conditions.

Independent optimisation runs will be performed using different random seeds to investigate variability between runs. Results will be recorded for subsequent statistical analysis, including fitness, locomotion performance, evaluation counts and runtime.

Experiments should record their configuration, random seed, algorithm settings, candidate evaluations, fitness results and relevant simulation metrics.

The project draws on research into evolutionary soft robotics, voxel-based morphology generation, evolutionary computation and reinforcement learning.

Sources:
- [PPO RL Algorithm](https://github.com/nikhilbarhate99/PPO-PyTorch) - Reinforcement Learning implementation via PyTorch
- [DEAP Framewrok](https://github.com/DEAP/deap) - evolutionary framework for the Genetic Algorithm
- [EvoSoro](https://github.com/skriegman/evosoro) — evolutionary design of soft robots
- [Evolution Gym](https://evolutiongym.github.io/) — benchmark for evolving soft robots
- Cheney et al. (2013), *Unshackling Evolution: Evolving Soft Robots with Multiple Materials and a Powerful Generative Encoding*
- Zhao et al. (2020), *RoboGrammar: Graph Grammar for Terrain-Optimized Robot Design*

Further references and full bibliographic details will be maintained in the project documentation and dissertation.
