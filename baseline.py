import gymnasium as gym

# human render mode = opens a window so you can watch the car
env = gym.make("CarRacing-v3", render_mode="human")

N_EPISODES = 5
episode_rewards = []

for episode in range(N_EPISODES):
    obs, info = env.reset()
    total_reward = 0
    done = False

    while not done:
        # random action: [steering (-1 to 1), gas (0 to 1), brake (0 to 1)]
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated

    episode_rewards.append(total_reward)
    print(f"Episode {episode + 1}: reward = {total_reward:.2f}")

env.close()
print(f"\nAverage random-agent reward: {sum(episode_rewards) / N_EPISODES:.2f}")