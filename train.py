import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from gymnasium.wrappers import FrameStackObservation
from lidar import LidarWrapper


def make_env():
    def _init():
        env = gym.make("CarRacing-v3")
        env = LidarWrapper(env)
        env = FrameStackObservation(env, stack_size=4)
        return env
    return _init


if __name__ == "__main__":
    env = SubprocVecEnv([make_env() for _ in range(8)])

    # --- resume instead of creating fresh ---
    model = PPO.load("ppo_car_lidar_v4_sde", env=env)
    model.learn(total_timesteps=500_000)
    model.save("ppo_car_lidar_v4_sde_1.5M")