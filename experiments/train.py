"""
train.py

Trains a PPO parking agent for one (environment, observation, seed) combination.

The hyperparameters are kept the same across every run, since the whole
point of the experiment is a fair comparison between observation types.

Usage:
    python -m experiments.train --env simple  --obs kinematic --seed 1
    python -m experiments.train --env complex --obs lidar     --seed 3
"""

import os
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

# Our custom environments and wrapper from phase 3
from envs.custom_parking import SimpleParkingEnv, ComplexParkingEnv
from envs.observation_wrapper import CombinedObservationWrapper

# Hyperparameters that must stay the same across every run
POLICY_KWARGS = dict(net_arch=[128, 128])
LEARNING_RATE = 3e-4
BATCH_SIZE = 64
N_STEPS = 2048
GAMMA = 0.95
DEFAULT_TIMESTEPS = 200_000


# Builds one of the 6 environment + observation combinations
def makeEnvironment(environmentType, observationType, seed):
    # Picking the environment class
    if environmentType == "simple":
        environmentClass = SimpleParkingEnv
    else:
        environmentClass = ComplexParkingEnv

    # Picking the observation config.
    # For "combined" we still build the env with kinematic observations,
    # because the wrapper takes those and tacks the LiDAR readings on top.
    if observationType == "lidar":
        observationConfig = {
            "type": "LidarObservation",
            "cells": 128,
            "maximum_range": 60,
            "normalize": True,
        }
    else:
        observationConfig = {
            "type": "KinematicsGoal",
            "features": ["x", "y", "vx", "vy", "cos_h", "sin_h"],
            "scales": [100, 100, 5, 5, 1, 1],
            "normalize": False,
        }

    # Building the environment
    environment = environmentClass(config={"observation": observationConfig})

    # Wrapping with the combined observation wrapper if needed
    if observationType == "combined":
        environment = CombinedObservationWrapper(environment)

    # Monitor writes per-episode reward and length into the info dict, so
    # tensorboard picks them up automatically. Free learning curves later.
    environment = Monitor(environment)

    # Seeding everything we can. Forgot to seed action_space the first
    # time and was very confused why two different seeds gave identical runs.
    environment.reset(seed=seed)
    environment.action_space.seed(seed)

    return environment


def main():
    # Argument parsing.
    # Using dest= so the internal attribute names are long form even though
    # the CLI flags are short (which is conventional for CLIs).
    parser = argparse.ArgumentParser(description="Train a PPO parking agent")
    parser.add_argument("--env", dest="environmentType", type=str, required=True,
                        choices=["simple", "complex"],
                        help="which parking layout to use")
    parser.add_argument("--obs", dest="observationType", type=str, required=True,
                        choices=["kinematic", "lidar", "combined"],
                        help="which observation type to use")
    parser.add_argument("--seed", type=int, required=True,
                        help="random seed for this run")
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS,
                        help="total training timesteps (default 200k)")
    parser.add_argument("--logDir", type=str, default="./logs/",
                        help="where tensorboard logs go")
    parser.add_argument("--modelDir", type=str, default="./models/",
                        help="where the trained model gets saved")
    arguments = parser.parse_args()

    # Making sure the output folders exist
    os.makedirs(arguments.logDir, exist_ok=True)
    os.makedirs(arguments.modelDir, exist_ok=True)

    # set_random_seed seeds python, numpy and pytorch in one call.
    # The env gets seeded separately inside makeEnvironment.
    set_random_seed(arguments.seed)

    # Descriptive run name. Used as both the tensorboard subfolder and the
    # saved model filename so the two can be paired up later on.
    runName = f"{arguments.environmentType}_{arguments.observationType}_seed{arguments.seed}"

    print(f"Starting run: {runName}")
    print(f"Timesteps: {arguments.timesteps}")

    # Building the environment
    environment = makeEnvironment(
        arguments.environmentType,
        arguments.observationType,
        arguments.seed,
    )

    # Choosing the SB3 policy class.
    # KinematicsGoal gives a Dict observation, so SB3 needs MultiInputPolicy
    # to handle it. The LiDAR and combined vectors are flat arrays, so
    # the standard MlpPolicy is what we want for those.
    if arguments.observationType == "kinematic":
        policyType = "MultiInputPolicy"
    else:
        policyType = "MlpPolicy"

    # Creating the PPO model with the shared hyperparameters
    model = PPO(
        policy=policyType,
        env=environment,
        learning_rate=LEARNING_RATE,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        gamma=GAMMA,
        policy_kwargs=POLICY_KWARGS,
        verbose=1,
        seed=arguments.seed,
        tensorboard_log=arguments.logDir,
    )

    # Running the actual training
    model.learn(
        total_timesteps=arguments.timesteps,
        tb_log_name=runName,
        progress_bar=True,
    )

    # Saving the trained model so it can be evaluated later
    modelPath = os.path.join(arguments.modelDir, runName)
    model.save(modelPath)

    print(f"Done. Model saved to {modelPath}.zip")
    environment.close()


if __name__ == "__main__":
    main()