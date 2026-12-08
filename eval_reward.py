import gymnasium as gym
from stable_baselines3 import PPO
from gymnasium.wrappers import FrameStackObservation
from lidar import LidarWrapper

env = gym.make("CarRacing-v3", render_mode="human")
env = LidarWrapper(env)
env = FrameStackObservation(env, stack_size=4)

model = PPO.load("ppo_car_lidar_v4_sde_1.5M")


N_EPISODES = 5
episode_rewards = []
for episode in range(N_EPISODES):
    obs, info = env.reset()
    total_reward = 0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    episode_rewards.append(total_reward)
    print(f"Episode {episode + 1}: reward = {total_reward:.2f}")

env.close()
print(f"\nAverage trained-agent reward: {sum(episode_rewards) / N_EPISODES:.2f}")