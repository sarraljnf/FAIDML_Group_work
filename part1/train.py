"""Sample script for training a control policy on the Hopper environment

    Here you will implement the training loop for REINFORCE and Actor-Critic
"""
import gymnasium as gym
import torch
from agent import Agent, Policy
import numpy as np
import matplotlib.pyplot as plt
import time

def get_moving_average_baseline(episode_rewards, window=50):
    """
    Calculates the baseline as the average of recent episodes.
    """
    if len(episode_rewards) == 0:
        return 0.0
    return np.mean(episode_rewards[-window:])

def train(baseline_mode='none', constant_value=0.0, num_episodes=1000, gamma=0.99, use_actor_critic=False):
    """
    General training function.
    baseline_mode: 'none', 'constant', or 'moving_avg'
    use_actor_critic: True to use Actor-Critic, False for REINFORCE
    """
    env = gym.make('Hopper-v4')
    state_space = env.observation_space.shape[0]
    action_space = env.action_space.shape[0]

    policy = Policy(state_space, action_space)
    agent = Agent(policy)
    agent.gamma = gamma

    episode_rewards = []
    start_time = time.time()

    for episode in range(num_episodes):
        state, _ = env.reset()
        done = False
        truncated = False
        total_reward = 0

        while not (done or truncated):
            action, action_log_prob = agent.get_action(state)
            action_np = action.detach().cpu().numpy()
            next_state, reward, done, truncated, _ = env.step(action_np)
            agent.store_outcome(state, next_state, action_log_prob, reward, done)
            state = next_state
            total_reward += reward

        # --- Baseline Logic ---
        if baseline_mode == 'none':
            current_baseline = 0.0
        elif baseline_mode == 'constant':
            current_baseline = constant_value
        elif baseline_mode == 'moving_avg':
            current_baseline = get_moving_average_baseline(episode_rewards)
        
        agent.update_policy(baseline=current_baseline, use_actor_critic=use_actor_critic)
        episode_rewards.append(total_reward)

        if episode % 100 == 0:
            avg_100 = np.mean(episode_rewards[-100:])
            mode_name = "Actor-Critic" if use_actor_critic else f"REINFORCE({baseline_mode})"
            print(f"[{mode_name}] Ep {episode}, Reward: {total_reward:.1f}, Avg100: {avg_100:.1f}")

    duration = time.time() - start_time
    env.close()
    return episode_rewards, duration

def main():
    # Lab parameters
    num_episodes = 1500 
    
    print("--- 1. REINFORCE without baseline ---")
    rewards_none, _ = train(baseline_mode='none', num_episodes=num_episodes)

    print("\n--- 2. REINFORCE with constant baseline (20.0) ---")
    rewards_constant, _ = train(baseline_mode='constant', constant_value=20.0, num_episodes=num_episodes)

    print("\n--- 3. REINFORCE with Moving Average Baseline (Bonus) ---")
    rewards_moving, _ = train(baseline_mode='moving_avg', num_episodes=num_episodes)

    print("\n--- 4. Actor-Critic ---")
    rewards_ac, _ = train(use_actor_critic=True, num_episodes=num_episodes)

    # Plotting results for comparison
    plt.figure(figsize=(12, 8))
    
    def smooth(y, box_pts=20):
        box = np.ones(box_pts)/box_pts
        return np.convolve(y, box, mode='same')

    plt.plot(smooth(rewards_none), label='REINFORCE (No Baseline)', alpha=0.7)
    plt.plot(smooth(rewards_constant), label='REINFORCE (Constant 20.0)', alpha=0.7)
    plt.plot(smooth(rewards_moving), label='REINFORCE (Moving Avg Bonus)', linewidth=2, color='orange')
    plt.plot(smooth(rewards_ac), label='Actor-Critic', linewidth=2.5, color='green')
    
    plt.xlabel('Episode')
    plt.ylabel('Reward (Smoothed)')
    plt.title('Task 3: Final Comparison of all RL Strategies')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('task3_comparison.png')
    print("\nFinal comparison results saved to 'task3_comparison.png'")

if __name__ == '__main__':
    main()