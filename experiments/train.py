"""
train.py

Trains a PPO parking agent for one (environment, observation, seed) combination.

The hyperparameters are kept the same across every run since the whole
point of the experiment is a fair comparison between observation types.

An EvalCallback runs alongside training to periodically evaluate the agent
and save the best-performing checkpoint, rather than just the final-step
model. We need this because the pilot revealed that some conditions peak
mid-training and decline afterwards (simple_kinematic was the worst case,
going from a peak of -13 down to -65 by the end of training).

Usage:
    python -m experiments.train --env simple  --obs kinematic --seed 1
    python -m experiments.train --env complex --obs lidar     --seed 3
"""

import os
import shutil
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.utils import set_random_seed

# Our custom environments and wrapper from phase 3
from envs.custom_parking import SimpleParkingEnv, ComplexParkingEnv
from envs.observation_wrapper import CombinedObservationWrapper


# Hyperparameters that must stay the same across every run
POLICY_NETWORK_ARCHITECTURE = dict(net_arch=[128, 128])
LEARNING_RATE = 3e-4
BATCH_SIZE = 64
NUMBER_OF_STEPS_PER_UPDATE = 2048
GAMMA = 0.95
DEFAULT_TIMESTEPS = 200_000

# Eval callback settings. Save the best checkpoint rather than the
# final one, (for report/documentation) which matters because the pilot showed some conditions peak
# mid-training and degrade after that.
EVALUATION_FREQUENCY_DURING_TRAINING = 10_000
NUMBER_OF_EVALUATION_EPISODES = 5
EVALUATION_SEED_OFFSET_DURING_TRAINING = 500


# Builds one of the 6 environment + observation combinations
def makeEnvironment(environmentType, observationType, seed):
    # Picking the environment class
    if environmentType == "simple":
        environmentClass = SimpleParkingEnv
    else:
        environmentClass = ComplexParkingEnv

    # Picking the observation config.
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
    # tensorboard picks them up automatically.
    environment = Monitor(environment)

    # Seeding everything we can. (For report/documentation) Forgot to seed action_space the first
    # time and was very confused why two different seeds gave identical runs.
    environment.reset(seed=seed)
    environment.action_space.seed(seed)

    return environment


def main():
    # Argument parsing.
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


    set_random_seed(arguments.seed)

    runName = f"{arguments.environmentType}_{arguments.observationType}_seed{arguments.seed}"

    print(f"Starting run: {runName}")
    print(f"Timesteps: {arguments.timesteps}")

    # Building the training environment
    trainingEnvironment = makeEnvironment(
        arguments.environmentType,
        arguments.observationType,
        arguments.seed,
    )

    # Building a separate environment for the eval callback. Different seed
    # so it gives the agent different scenarios than training, same config
    # so the test is still fair.
    evaluationEnvironment = makeEnvironment(
        arguments.environmentType,
        arguments.observationType,
        arguments.seed + EVALUATION_SEED_OFFSET_DURING_TRAINING,
    )

    # Setting up the eval callback. Every EVALUATION_FREQUENCY_DURING_TRAINING
    # timesteps, training pauses, the current policy runs on the eval env
    # for NUMBER_OF_EVALUATION_EPISODES episodes, and the model gets saved
    # if the mean reward is the best so far. The artifacts go in a subfolder
    # inside modelDir so they stay grouped with the run they belong to.
    evaluationLogsDirectory = os.path.join(arguments.modelDir, runName + "_eval")
    evaluationCallback = EvalCallback(
        evaluationEnvironment,
        best_model_save_path=evaluationLogsDirectory,
        log_path=evaluationLogsDirectory,
        eval_freq=EVALUATION_FREQUENCY_DURING_TRAINING,
        n_eval_episodes=NUMBER_OF_EVALUATION_EPISODES,
        deterministic=True,
        render=False,
        verbose=1,
    )

    # Choosing the SB3 policy class.
    # KinematicsGoal gives a Dict observation, so SB3 needs MultiInputPolicy
    # to handle it. The LiDAR and combined vectors are flat arrays, so the
    # standard MlpPolicy is what we want for those.
    if arguments.observationType == "kinematic":
        policyType = "MultiInputPolicy"
    else:
        policyType = "MlpPolicy"

    # Creating the PPO model with the shared hyperparameters
    model = PPO(
        policy=policyType,
        env=trainingEnvironment,
        learning_rate=LEARNING_RATE,
        n_steps=NUMBER_OF_STEPS_PER_UPDATE,
        batch_size=BATCH_SIZE,
        gamma=GAMMA,
        policy_kwargs=POLICY_NETWORK_ARCHITECTURE,
        verbose=1,
        seed=arguments.seed,
        tensorboard_log=arguments.logDir,
    )

    # Running the actual training with the eval callback attached
    model.learn(
        total_timesteps=arguments.timesteps,
        tb_log_name=runName,
        callback=evaluationCallback,
        progress_bar=True,
    )

    # Moving the best checkpoint to where evaluate.py expects to find it.
    # EvalCallback saves it as "best_model.zip" inside evaluationLogsDirectory,
    # so we move it over to the standard ./models/{runName}.zip location.
    finalModelPath = os.path.join(arguments.modelDir, runName + ".zip")
    bestModelSourcePath = os.path.join(evaluationLogsDirectory, "best_model.zip")

    if os.path.exists(bestModelSourcePath):
        # The best checkpoint is what we want to evaluate against
        shutil.move(bestModelSourcePath, finalModelPath)
        print(f"Done. Best checkpoint moved to {finalModelPath}")
    else:
        # Falling back to the final-step model if no best was ever saved. (Just in case)
        model.save(os.path.join(arguments.modelDir, runName))
        print(f"Done. Final-step model saved to {finalModelPath} (no best checkpoint was found)")

    print(f"Evaluation logs left at {evaluationLogsDirectory}/evaluations.npz")

    trainingEnvironment.close()
    evaluationEnvironment.close()


if __name__ == "__main__":
    main()