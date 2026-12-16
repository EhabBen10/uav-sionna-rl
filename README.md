# UAV Positioning with Deep Reinforcement Learning

## Project overview
This repository contains the implementation developed for the master's thesis "RL-Based UAV Positioning under Realistic Wireless Channel Conditions" at Aarhus University.

The project investigates the use of RL to dynamically position a UAV acting as a base station. The objective is to improve wireless communication for mobile ground users by adapting the UAV's three-dimensional position to changing user location and communication requirements. 

The system is motivated by emergency SAR scenarios, where terrestrial communication infrastructure may be unavailable or damaged. 

The project combines: 
- Realistic wireless channel simulation: NIVDIA Sionna RT is used to model radio propagation in 3D environments, accounting for the effects of buildings, terrain and signal propagation. 

Ground-user mobility: Users move along predefined routes derived from geographical road and pedestrian network, with support for individual and group movement. 

RL: A DQN learns a UAV positioning policy that aims to maximize the average satisfaction of users' communication demands. 

Baseline comparisons: The learned policy is evaluated against greedy positioning and stationary baseline strategies. 

Experimental evaluation: The framework supports training, validation and testing across different environments and user mobility scenarios. 

All experiments are conducted in simulation; the project does not implement flight control on a physical UAV.
## Repository structure
- `src/uav_rl/`: Core implementation, including the UAV environment, wireless channel model, mobility and scenario handling, DQN agent, replay memory, training, and experiment management.

- `config/`: YAML configuration files defining scenes, simulation parameters, user demands, and training settings.

- `tools/`: Scripts for preparing scenes, generating mobility scenarios and demands, training policies, evaluating methods, and visualizing results.

- `scenes/`: Scene assets, mobility routes, building bounds, and scenario datasets.

- `notebooks/`: Analysis and visualization notebooks used to inspect experiments and produce figures.

- `tests/`: Automated tests for selected components and behaviors.

- `outputs/`: Generated experiment outputs, including saved configurations checkpoints, and metrics. This directory is excluded from Git.

- `requirements.txt`: Categorized project dependencies with pinned versions.
- `requirements-sionna22-legolas.txt`: Full Python package snapshot from the Legolas experiment environment.

### Experiment software
The experiment environment on Legolas used the following hardware and software:

| Component | Version or model |
|-----------|------------------|
| Operating system | Linux x86-64 |
| Python | 3.11.15 |
| Available GPUs | 4 × NVIDIA GeForce RTX 2080 Ti |
| NVIDIA driver | 595.99.02 |
| Sionna / Sionna RT | 2.2.0 |
| Mitsuba | 3.9.1 |
| Dr.Jit | 1.5.0 |
| PyTorch | 2.14.1 |

The GPU count describes the machine's available hardware; it does not indicate that each experiment used all four GPUs.

The complete Python package snapshot is provided in
`requirements-sionna22-legolas.txt`. NVIDIA driver and OptiX runtime setup are documented separately below.

## Training
Run all commands from the repository root, with the Python environment
activated and the runtime configured as described above.

The required scene assets, mobility routes, scenario files, and demand
files must be available.

To retrain using the saved configuration of the selected six-user urban
model, copy its configuration:

```bash
cp outputs/demand_300s_seed41/dqn/500ep_2layers_masked_lr0001_rm50k/config.yaml \
  config/rerun.yaml
```

In `config/rerun.yaml`, change the experiment ID to avoid writing to the original run directory:

```yaml
experiment:
  name: demand_300s_seed41
  output_root: outputs
  seed: 41
  id: 500ep_2layers_masked_lr0001_rm50k_rerun
```

Keep `seed: 41` to repeat the original seed, or choose another value to evaluate variability across training seeds. Keep the saved datasets unchanged when comparing training seeds.

Start training:

```bash
python tools/run_environment.py \
  --config config/rerun.yaml
```

Results are saved to:

```text
outputs/demand_300s_seed41/dqn/500ep_2layers_masked_lr0001_rm50k_rerun/
```

This repeats training using the saved hyperparameters and the current code. The evaluation runs as well with the command every 100 episodes. 

The same process can be done for the other configurations. 

## Tests

After activating the Python environment and configuring OptiX, run the following command from the repository root to evaluate the original trained model on the test set:

```bash
python tools/run_static_greedybaseline.py \
  --method dqn \
  --checkpoint outputs/demand_300s_seed41/dqn/500ep_2layers_masked_lr0001_rm50k/best_checkpoint.pt \
  --split test
```

The evaluator loads the checkpoint and the `config.yaml` file stored alongside it. No additional training is performed.

## Data and scene sources

### Scene files

The two simulation environments are stored in:

- `scenes/aarhustrojborg/`: Urban environment in Aarhus.
- `scenes/RisskovForest/`: Forest environment in Risskov.

The scene directories contain XML scene descriptions, mesh assets,
mobility routes, building bounds, and generated scenario datasets.
The configuration file selects the scene used by each experiment.

### Mobility routes and scenarios

Each environment contains a `mobility_routes.csv` file defining the
routes available to ground users. The Blender utility
`tools/export_mobility_routes.py` exports road and pedestrian-path
geometry into this format.

`tools/generate_mobility_scenarios.py` generates user movement
scenarios from the route network, using the configured movement
speeds, path lengths, and group sizes.

For the 300-step experiments, the scenario datasets are stored in:

- `scenes/aarhustrojborg/mobility_scenarios/300steps/`
- `scenes/RisskovForest/mobility_scenarios/300steps/`

Each directory contains separate `train.csv`, `validation.csv`,
and `test.csv` files.

These are generated simulation scenarios, rather than recorded
trajectories of real people.

### Communication demands

`tools/generate_demands.py` generates the users' communication
demands. These are stored alongside the scenario files as
`train_demands.csv`, `validation_demands.csv`, and `test_demands.csv`.
The corresponding YAML files record generation metadata.

Use the saved scenario and demand files when reproducing experiments
or comparing training seeds.