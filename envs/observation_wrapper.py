"""
observation_wrapper.py
Combines KinematicsGoal and LiDAR into one flat vector so we can
use SB3's MlpPolicy without messing around with dict obs spaces.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from highway_env.envs.common.observation import LidarObservation


class CombinedObservationWrapper(gym.ObservationWrapper):
    """
    Wraps a parking env that uses KinematicsGoal and bolts LiDAR on top.
    Flattens everything into a single array — ego state, goal state, and
    distance readings all in one vector.
    """

    def __init__(self, env, lidarCells=16):
        super().__init__(env)
        self.lidarCells = lidarCells

        # Create a LiDAR observer we can call each step — gives us
        # distance readings in evenly spaced angles around the car
        self.lidarObserver = LidarObservation(env.unwrapped, cells=lidarCells)

        # Quick reset to measure sizes — KinematicsGoal gives a dict
        # with "observation" (vehicle state) and "desired_goal" (target spot)
        sampleObs, _ = env.reset()
        kinematicFlat = np.concatenate([
            sampleObs["observation"],
            sampleObs["desired_goal"],
        ])

        # LiDAR can sometimes come back 2D so flatten it just in case
        lidarSample = self.lidarObserver.observe()
        if lidarSample.ndim > 1:
            lidarSample = lidarSample.flatten()

        totalSize = len(kinematicFlat) + len(lidarSample)

        # Swap out the dict space for a flat box
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(totalSize,),
            dtype=np.float64,
        )

    def observation(self, obs):
        """Squash kinematic + goal + lidar into one vector."""
        kinematic = np.concatenate([obs["observation"], obs["desired_goal"]])

        lidar = self.lidarObserver.observe()
        if lidar.ndim > 1:
            lidar = lidar.flatten()

        return np.concatenate([kinematic, lidar])


# Quick test to check the wrapper actually works
if __name__ == "__main__":
    import highway_env

    baseEnv = gym.make("parking-v0")
    env = CombinedObservationWrapper(baseEnv, lidarCells=16)

    obs, info = env.reset()
    print(f"Combined obs shape: {obs.shape}")
    print(f"Values: {obs}")

    for step in range(50):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        if step % 10 == 0:
            print(f"Step {step} | shape: {obs.shape} | reward: {reward:.2f}")

        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    print("Wrapper works fine.")