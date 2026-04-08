import gymnasium as gym
import highway_env
from stable_baselines3 import PPO

# Load the trained model
model = PPO.load("test_parking_model")
env = gym.make("parking-v0", render_mode="human")
obs, info = env.reset()

# Run the trained model from test_training.py to see how it performs
for _ in range(1000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()