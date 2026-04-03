import gymnasium as gym
import highway_env
from stable_baselines3 import PPO

env = gym.make("parking-v0")

# MultiInputPolicy handles dictionary observations
# parking-v0 returns {"achieved_goal": [...], "desired_goal": [...], "observation": [...]}
# MultiInputPolicy processes each part through its own network branch then combines them
model = PPO("MultiInputPolicy", env, verbose=1, tensorboard_log="./logs/")

model.learn(total_timesteps=50000)
model.save("test_parking_model")

model = PPO.load("test_parking_model")
env = gym.make("parking-v0", render_mode="human")
obs, info = env.reset()

for _ in range(1000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()