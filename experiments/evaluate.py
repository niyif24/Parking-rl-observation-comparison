"""
evaluate.py

Loads a trained PPO parking agent and evaluates it for a fixed number of
episodes, recording success rate, average episode length, total collisions,
and cumulative reward per episode.

The run name is reconstructed from --env / --obs / --seed so it matches
exactly what train.py used when saving the model.

Usage:
    python -m experiments.evaluate --env simple  --obs kinematic --seed 1
    python -m experiments.evaluate --env complex --obs lidar     --seed 3
"""

import os
import argparse

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from envs.custom_parking import SimpleParkingEnv, ComplexParkingEnv
from envs.observation_wrapper import CombinedObservationWrapper

DEFAULT_EPISODES = 100


def makeEnvironment(environmentType, observationType, seed):
    if environmentType == "simple":
        environmentClass = SimpleParkingEnv
    else:
        environmentClass = ComplexParkingEnv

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

    environment = environmentClass(config={"observation": observationConfig})

    if observationType == "combined":
        environment = CombinedObservationWrapper(environment)

    environment.reset(seed=seed)
    environment.action_space.seed(seed)

    return environment


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO parking agent")
    parser.add_argument("--env", dest="environmentType", type=str, required=True,
                        choices=["simple", "complex"],
                        help="which parking layout was used during training")
    parser.add_argument("--obs", dest="observationType", type=str, required=True,
                        choices=["kinematic", "lidar", "combined"],
                        help="which observation type was used during training")
    parser.add_argument("--seed", type=int, required=True,
                        help="seed that identifies the trained model to load")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES,
                        help="number of evaluation episodes (default 100)")
    parser.add_argument("--modelDir", type=str, default="./models/",
                        help="folder containing the saved model")
    parser.add_argument("--resultsDir", type=str, default="./results/",
                        help="where to save the per-episode CSV")
    arguments = parser.parse_args()

    os.makedirs(arguments.resultsDir, exist_ok=True)

    # Seeding so that evaluation episodes are reproducible across runs
    set_random_seed(arguments.seed)

    # Reconstructing the same run name train.py used, so the model path lines up
    runName = f"{arguments.environmentType}_{arguments.observationType}_seed{arguments.seed}"
    modelPath = os.path.join(arguments.modelDir, runName)

    print(f"Evaluating: {runName}")
    print(f"Loading model from {modelPath}.zip")
    print(f"Episodes: {arguments.episodes}")

    environment = makeEnvironment(
        arguments.environmentType,
        arguments.observationType,
        arguments.seed,
    )

    model = PPO.load(modelPath, env=environment)

    episodeRewards = []
    episodeLengths = []
    episodeSuccesses = []
    episodeCollisions = []

    observation, _ = environment.reset()

    for episode in range(1, arguments.episodes + 1):
        cumulativeReward = 0.0
        stepCount = 0
        episodeDone = False

        while not episodeDone:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = environment.step(action)
            cumulativeReward += reward
            stepCount += 1
            episodeDone = terminated or truncated

        isSuccess = info.get("is_success", False)
        # highway_env sets "crashed" in info; fall back to False if the key
        # is absent (e.g. truncated timeout episodes that are neither)
        isCrash = info.get("crashed", False)

        episodeRewards.append(cumulativeReward)
        episodeLengths.append(stepCount)
        episodeSuccesses.append(int(isSuccess))
        episodeCollisions.append(int(isCrash))

        print(f"Episode {episode:>4} | steps: {stepCount:>4} | reward: {cumulativeReward:>8.2f} | "
              f"success: {str(isSuccess):<5} | crash: {isCrash}")

        observation, _ = environment.reset()

    successRate = np.mean(episodeSuccesses) * 100
    avgLength = np.mean(episodeLengths)
    totalCollisions = sum(episodeCollisions)
    avgReward = np.mean(episodeRewards)

    print()
    print(f"=== Results over {arguments.episodes} episodes ===")
    print(f"Success rate:          {successRate:.1f}%")
    print(f"Avg episode length:    {avgLength:.1f} steps")
    print(f"Total collisions:      {totalCollisions}")
    print(f"Avg cumulative reward: {avgReward:.2f}")

    # Saving per-episode rows so results can be compared across runs later
    csvPath = os.path.join(arguments.resultsDir, f"{runName}.csv")
    with open(csvPath, "w") as csvFile:
        csvFile.write("episode,reward,length,success,collision\n")
        for i in range(arguments.episodes):
            csvFile.write(
                f"{i + 1},{episodeRewards[i]:.4f},{episodeLengths[i]},"
                f"{episodeSuccesses[i]},{episodeCollisions[i]}\n"
            )

    print(f"Per-episode data saved to {csvPath}")
    environment.close()


if __name__ == "__main__":
    main()