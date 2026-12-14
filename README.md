# Parking RL: Observation Comparison

How does what an agent can observe affect how well it learns to park? This project trains PPO agents in two custom parking lots and compares three observation types: kinematic, LiDAR, and both combined.

It is built on [highway-env](https://github.com/Farama-Foundation/HighwayEnv) and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

**Main result:** no agent learned to park reliably within 200,000 timesteps. Mean success rates ranged from 0% to 5%, and most episodes ended in a collision.

## Experiment

There are 6 conditions (2 layouts x 3 observation types), each trained with 3 random seeds, giving 18 runs.

### Parking lots

| Layout | Description | Spots | Parked cars |
| --- | --- | --- | --- |
| `simple` | Two facing rows with a wide central aisle | 20 | 4 |
| `complex` | A top row and a right-hand column around an obstacle island | 17 | 10 |

The goal spot and the parked cars are placed at random each episode. An episode ends when the car parks, crashes, or reaches the time limit of 100 simulated seconds (500 steps).

### Observation types

| Type | What the agent receives |
| --- | --- |
| `kinematic` | Its own position, velocity and heading, plus those of the goal |
| `lidar` | Distance and relative velocity readings from 128 LiDAR cells, with a range of 60 m |
| `combined` | The kinematic and goal values plus 16 LiDAR cells, as one flat vector |

### Training

The PPO settings are the same for every run:

| Setting | Value |
| --- | --- |
| Timesteps | 200,000 |
| Network | 2 hidden layers of 128 units |
| Learning rate | 3e-4 |
| Batch size | 64 |
| Steps per update | 2,048 |
| Discount factor (gamma) | 0.95 |

The agent is tested every 10,000 steps during training, and the best checkpoint is kept. That checkpoint is then evaluated over 100 episodes.

## Results

Values are the mean ± standard deviation across 3 seeds, with 100 evaluation episodes per seed.

| Layout | Observation | Success rate (%) | Collisions per 100 episodes | Episode length (steps) |
| --- | --- | --- | --- | --- |
| Simple | Kinematic | 2.0 ± 2.8 | 73.7 ± 20.2 | 143.9 ± 96.4 |
| Simple | LiDAR | 0.0 ± 0.0 | 100.0 ± 0.0 | 12.9 ± 1.8 |
| Simple | Combined | 0.0 ± 0.0 | 86.3 ± 17.9 | 89.2 ± 81.6 |
| Complex | Kinematic | 3.3 ± 3.4 | 96.7 ± 3.4 | 11.0 ± 0.7 |
| Complex | LiDAR | 0.0 ± 0.0 | 100.0 ± 0.0 | 9.6 ± 0.3 |
| Complex | Combined | 5.0 ± 2.4 | 94.0 ± 1.4 | 16.2 ± 7.1 |

![Success rate by condition](analysis/results/comparison_success_rate.png)

| Simple lot | Complex lot |
| --- | --- |
| ![Learning curves in the simple lot](analysis/results/learning_curves_simple.png) | ![Learning curves in the complex lot](analysis/results/learning_curves_complex.png) |

### Reading the results

- **LiDAR alone never succeeded.** The goal is not a solid object, so LiDAR cannot detect it. These agents had no information about where to park.
- **Differences between the other conditions are small.** With 3 seeds and this much variation, they do not show that one observation type is better than another.
- **A higher reward does not mean better parking.** Every step away from the goal adds a penalty, while a crash costs 5 once and ends the episode. Crashing early can therefore score better than surviving. This probably explains why LiDAR has the highest reward curve in the simple lot despite crashing in every evaluation episode.

### Limitations

- The LiDAR resolution differs between conditions: 128 cells for `lidar` and 16 for `combined`. The comparison between those two is not only about adding kinematic data.
- Training was limited to 200,000 timesteps and 3 seeds per condition.

Useful next steps would be to give the LiDAR agent the goal position, match the LiDAR resolution, rebalance the collision penalty, and train for longer.

## Setup

The project was run with Python 3.11.

```bash
git clone https://github.com/niyif24/Parking-rl-observation-comparison.git
cd Parking-rl-observation-comparison
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux. Then install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run every command from the project root.

```bash
# Train one condition
python -m experiments.train --env simple --obs kinematic --seed 1

# Evaluate the trained model
python -m experiments.evaluate --env simple --obs kinematic --seed 1

# Train and evaluate all 18 runs
python -m experiments.run_all

# Same, but skip runs that already have a model and results
python -m experiments.run_all --skip-existing

# Pilot: train all 6 conditions once, for 100,000 timesteps each
python -m experiments.test_run

# Recreate the plots and summary table
python analysis/plot_results.py

# Watch training progress
tensorboard --logdir logs
```

`--env` accepts `simple` or `complex`. `--obs` accepts `kinematic`, `lidar` or `combined`.

Trained models, training logs and per-episode results are not included in this repository. The commands above create them in `models/`, `logs/` and `results/`. The plotting script needs `logs/` and `results/`, so run the experiments first.

## Project structure

```
envs/
  custom_parking.py        Simple and complex parking lots
  observation_wrapper.py   Combined kinematic and LiDAR observation
experiments/
  train.py                 Trains one condition
  evaluate.py              Evaluates one trained model
  run_all.py               Runs the full experiment
  test_run.py              Runs the pilot
analysis/
  plot_results.py          Creates the plots and summary table
  results/                 Plots and summary statistics
```
