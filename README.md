# UAV Positioning with Deep Reinforcement Learning

## Project overview
This repository contains the implementation developed for the master's thesis "Dynamic UAV Positioning Using RL and Site-Specific Channel Modelling" at Aarhus University.

The project investigates the use of RL to dynamically position a UAV acting as a base station. The objective is to improve wireless communication for mobile ground users by adapting the UAV's three-dimensional position to changing user location and communication requirements. 

The system is motivated by emergency SAR scenarios, where terrestrial communication infrastructure may be unavailable or damaged. 

The project combines: 
- Realistic wireless channel simulation: NVIDIA Sionna RT is used to model radio propagation in 3D environments, accounting for the effects of buildings, terrain and signal propagation. 

- Ground-user mobility: Users move along predefined routes derived from geographical road and pedestrian network, with support for individual and group movement. 

- RL: A DQN learns a UAV positioning policy that aims to maximize the average satisfaction of users' communication demands. 

- Baseline comparisons: The learned policy is evaluated against greedy positioning and stationary baseline strategies. 

- Experimental evaluation: The framework supports training, validation and testing across different environments and user mobility scenarios. 

All experiments are conducted in simulation; the project does not implement flight control on a physical UAV.
## Repository structure
- `src/uav_rl/`: Core implementation, including the UAV environment, wireless channel model, mobility and scenario handling, DQN agent, replay memory, training, and experiment management.

- `config/`: YAML configuration files defining scenes, simulation parameters, user demands, and training settings.

- `tools/`: Scripts for preparing scenes, generating mobility scenarios and demands, training policies, evaluating methods, and visualizing results.

- `scenes/`: Scene assets, mobility routes, building bounds, and scenario datasets.

- `notebooks/`: Analysis and visualization notebooks used to inspect experiments and produce figures.

- `tests/`: Automated tests for selected components and behaviors.

- `outputs/`: Generated experiment outputs, including saved configurations, checkpoints, and metrics. This directory is excluded from Git.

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

These dependency files do not install the NVIDIA driver or configure the OptiX runtime.

## Submission package and reproduction

This project is provided as a Git repository and a submission ZIP.

The Git repository contains the source code, configuration files, scene assets, mobility scenarios, and communication-demand datasets. Generated experiment outputs and trained checkpoints are excluded
from Git.

The submission ZIP additionally includes:

- Trained model checkpoints and their saved experiment configurations.
- Training, validation, and test-result CSV files.
- Experiment outputs required by the analysis notebooks.

There are two ways to use the project:

1. Use the submission ZIP to inspect the submitted results, run the analysis notebooks, or evaluate the supplied trained models.
2. Use the Git repository to train new models and generate new evaluation results using the committed configurations and datasets.

Keep the directory structure unchanged after extracting the ZIP. Run all commands from the project root with the Python environment activated and the simulation runtime configured.

## Generate new outputs from a Git checkout

This workflow does not require existing files in `outputs/`. It uses the scene assets, mobility scenarios, and demand datasets already included in the repository.

Copy the committed urban configuration:

```bash
cp config/baseline.yaml config/reproduce_urban.yaml
```

In `config/reproduce_urban.yaml`, replace the entire `experiment` section with:

```yaml
experiment:
  name: reproduce_urban
  output_root: outputs
  seed: 41
  id: dqn_run
```

Train the model:

```bash
python tools/run_environment.py --config config/reproduce_urban.yaml
```

Training saves its configuration, metrics, and checkpoints to:

```text
outputs/reproduce_urban/dqn/dqn_run/
```

Validation runs every 100 episodes and at the final episode. The checkpoint with the highest mean validation satisfaction is saved as `best_checkpoint.pt`. Training does not automatically evaluate the model on the test set.

After training finishes, evaluate the selected checkpoint:

```bash
python tools/run_static_greedybaseline.py \
  --method dqn \
  --checkpoint outputs/reproduce_urban/dqn/dqn_run/best_checkpoint.pt \
  --split test
```

Evaluate the greedy and stationary baselines using the same configuration and test datasets:

```bash
python tools/run_static_greedybaseline.py \
  --method greedy \
  --config config/reproduce_urban.yaml \
  --split test

python tools/run_static_greedybaseline.py \
  --method stationary \
  --config config/reproduce_urban.yaml \
  --split test
```

The evaluation results, including scenario summaries and UAV/user trajectories, are saved to:

```text
outputs/reproduce_urban/test_set/dqn_run/
outputs/reproduce_urban/test_set/baselines/greedy/
outputs/reproduce_urban/test_set/baselines/stationary/
```

To analyse the new results, update the input-directory settings in the relevant analysis notebook to these locations.

The scripts refuse to overwrite existing run directories. To repeat the complete workflow, choose a new `experiment.name` and update the checkpoint path accordingly.

These commands generate one new urban experiment and its baseline comparisons. They do not regenerate every experiment used in the thesis. Repeating a particular submitted experiment requires its corresponding configuration and datasets.

## Retrain a submitted model
The following instructions retrain the selected six-user urban model
using its saved experiment configuration from the submission ZIP.

Copy the saved configuration:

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

To evaluate the retrained model, use the evaluation command below
with the checkpoint path changed to:

`outputs/demand_300s_seed41/dqn/500ep_2layers_masked_lr0001_rm50k_rerun/best_checkpoint.pt`

The same procedure can be applied to other submitted models using
their corresponding saved configurations.

## Evaluate a submitted trained model

Evaluate the selected six-user urban model from the submission ZIP on the test set:

```bash
python tools/run_static_greedybaseline.py \
  --method dqn \
  --checkpoint outputs/demand_300s_seed41/dqn/500ep_2layers_masked_lr0001_rm50k/best_checkpoint.pt \
  --split test
```

The evaluator loads the checkpoint and the `config.yaml` file stored alongside it. No additional training is performed.

Saved validation and test summary CSVs use steps 1–300. The thesis’s reported test-service metrics are calculated by the analysis notebooks from trajectory CSVs over steps 0–300, including the initial measurement. Action frequencies, rewards, and decision times exclude timestep 0.

Evaluation results are saved to:

`outputs/demand_300s_seed41/test_set/500ep_2layers_masked_lr0001_rm50k/`

The evaluator refuses to overwrite an existing result directory.
If this directory is already included in the submission ZIP, move
it to a backup location before rerunning this evaluation.

## Data and scene sources

### Scene files

The two simulation environments are stored in:

- `scenes/aarhustrojborg/`: Urban environment in Aarhus.
- `scenes/RisskovForest/`: Open environment in Aarhus.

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


## Analysis notebooks

The following notebooks analyse the submitted evaluation results:

- `notebooks/uav_test_set_analysis_urban.ipynb`: Urban results.
- `notebooks/uav_test_set_analysis_forest.ipynb`: Open-environment results.
- `notebooks/uav_cross_environment_generalization.ipynb`:  Cross-environment policy evaluation.