import gymnasium as gym
from stable_baselines3 import PPO
from lidar import LidarWrapper
from gymnasium.wrappers import FrameStackObservation

env = gym.make("CarRacing-v3", render_mode="human")
env = LidarWrapper(env)
env = FrameStackObservation(env, stack_size=4)

model = PPO.load("ppo_car_lidar_v4_sde_1.5M")
N_EPISODES = 3  # watch a few laps on different random tracks

for episode in range(N_EPISODES):
    obs, info = env.reset()
    total_reward = 0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    print(f"Episode {episode + 1}: reward = {total_reward:.2f}")

env.close()