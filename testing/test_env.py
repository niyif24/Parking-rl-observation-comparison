import gymnasium as gym
import highway_env

# Create the parking environment
# "parking-v0" tells gymnasium which environment to load
# render_mode="human" opens a visual window so you can watch the car
env = gym.make("parking-v0", render_mode="human")

# Reset the environment to its starting state
# This places the car at a random starting position and picks a goal parking spot
# obs = the agent's first observation (what it can currently see)
# info = extra metadata like whether the goal has been reached
obs, info = env.reset()

# Run 100 steps of the simulation
for _ in range(1000):
    action = env.action_space.sample()  # random actions

    # Execute that action in the environment and get back:
    # obs = new observation after the action
    # reward = how good/bad that action was (positive for moving toward goal, negative for collisions)
    # terminated = True if the episode ended (car parked successfully or crashed)
    # truncated = True if the episode ran out of time (max steps reached)
    # info = extra metadata including "is_success" for parking tasks
    obs, reward, terminated, truncated, info = env.step(action)

    # If the episode ended for any reason, restart from a fresh random position
    if terminated or truncated:
        obs, info = env.reset()

env.close()