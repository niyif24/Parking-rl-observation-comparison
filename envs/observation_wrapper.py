"""
observation_wrapper.py
Combines KinematicsGoal and LiDAR observations into a single flat vector so we
can use SB3's MlpPolicy without needing to deal with dict observation spaces.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from highway_env.envs.common.observation import LidarObservation


class CombinedObservationWrapper(gym.ObservationWrapper):
    """
    Wraps a parking env that uses KinematicsGoal and bolts LiDAR on top.
    Flattens the agent state, goal state, and distance readings into one array.
    """

    def __init__(self, env, lidarCells=16):
        super().__init__(env)
        self.lidarCells = lidarCells

        # Creating a LiDAR observer that we call manually each step.
        # Gives back distance readings in evenly spaced angles around the car.
        self.lidarObserver = LidarObservation(env.unwrapped, cells=lidarCells)

        # Doing a quick reset so we can measure the actual observation sizes.
        # KinematicsGoal returns a dict with "observation" (agent state) and
        # "desired_goal" (target spot state).
        sampleObservation, info = env.reset()
        kinematicObservation = sampleObservation["observation"]
        goalObservation = sampleObservation["desired_goal"]

        kinematicFlattened = np.concatenate([kinematicObservation, goalObservation])

        # LiDAR can sometimes return a 2D array, so flattening it just to be safe
        lidarSample = self.lidarObserver.observe()
        if lidarSample.ndim > 1:
            lidarSample = lidarSample.flatten()

        totalSize = len(kinematicFlattened) + len(lidarSample)

        # Replacing the original dict observation space with a single flat Box
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(totalSize,),
            dtype=np.float64,
        )

    def observation(self, observation):
        """Combines kinematic state, goal state, and lidar readings into one vector."""
        kinematicObservation = observation["observation"]
        goalObservation = observation["desired_goal"]
        kinematicFlattened = np.concatenate([kinematicObservation, goalObservation])

        # Getting a fresh lidar reading and flattening if needed
        lidarReading = self.lidarObserver.observe()
        if lidarReading.ndim > 1:
            lidarReading = lidarReading.flatten()

        combinedObservation = np.concatenate([kinematicFlattened, lidarReading])
        return combinedObservation


# Testing the wrapper works correctly
if __name__ == "__main__":
    import highway_env

    baseEnvironment = gym.make("parking-v0")
    env = CombinedObservationWrapper(baseEnvironment, lidarCells=16)

    observation, info = env.reset()
    print(f"Combined observation shape: {observation.shape}")
    print(f"Sample values: {observation}")

    # Running a few random steps to make sure nothing breaks mid-episode
    for step in range(50):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)

        if step % 10 == 0:
            print(f"Step {step} | shape: {observation.shape} | reward: {reward:.2f}")

        if terminated or truncated:
            observation, info = env.reset()

    env.close()
    print("Wrapper works fine.")