import gymnasium as gym
import highway_env
from stable_baselines3 import PPO

env = gym.make("parking-v0")

# MultiInputPolicy handles dictionary observations
# parking-v0 returns {"achieved_goal": [...], "desired_goal": [...], "observation": [...]}
# MultiInputPolicy processes each part through its own network branch then combines them
model = PPO("MultiInputPolicy", env, verbose=1, tensorboard_log="./logs/")

# Train the model for 50,000 timesteps
model.learn(total_timesteps=50000)
model.save("test_parking_model")