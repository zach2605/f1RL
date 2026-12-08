import gymnasium as gym
from stable_baselines3 import PPO
from gymnasium.wrappers import FrameStackObservation
from lidar import LidarWrapper

env = gym.make("CarRacing-v3", render_mode="human")
env = LidarWrapper(env)
env = FrameStackObservation(env, stack_size=4)

model = PPO.load("ppo_car_lidar_v4_sde_1.5M")


obs, info = env.reset()
for step in range(600):
    action, _ = model.predict(obs, deterministic=True)
    print(f"Step {step}: action (steer, gas, brake) = {action}")
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

env.close()