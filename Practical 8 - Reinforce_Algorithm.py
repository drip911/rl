import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# ==============================
# Policy Network
# ==============================
class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(PolicyNetwork, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.net(x)


# ==============================
# Compute Returns
# ==============================
def compute_returns(rewards, gamma):
    returns = []
    G = 0

    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)

    returns = torch.tensor(returns)
    
    # Normalize for stability
    returns = (returns - returns.mean()) / (returns.std() + 1e-9)

    return returns


# ==============================
# REINFORCE Algorithm
# ==============================
def reinforce(env, policy, optimizer, episodes=500, gamma=0.99):

    all_rewards = []

    for ep in range(episodes):

        state, _ = env.reset()

        log_probs = []
        rewards = []

        done = False

        while not done:

            state_tensor = torch.tensor(state, dtype=torch.float32)
            probs = policy(state_tensor)

            dist = torch.distributions.Categorical(probs)
            action = dist.sample()

            log_probs.append(dist.log_prob(action))

            next_state, reward, terminated, truncated, _ = env.step(action.item())

            rewards.append(reward)

            done = terminated or truncated
            state = next_state

        # Compute returns
        returns = compute_returns(rewards, gamma)

        # Compute loss
        loss = 0
        for log_prob, G in zip(log_probs, returns):
            loss += -log_prob * G

        # Update policy
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_reward = sum(rewards)
        all_rewards.append(total_reward)

        # Print progress
        if (ep + 1) % 50 == 0:
            print(f"Episode {ep+1}, Reward: {total_reward}")

    return all_rewards


# ==============================
# MAIN
# ==============================
if __name__ == "__main__":

    env = gym.make("CartPole-v1")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    policy = PolicyNetwork(state_dim, action_dim)
    optimizer = optim.Adam(policy.parameters(), lr=0.01)

    rewards = reinforce(env, policy, optimizer, episodes=500)

    print("\nTraining Completed!")

    # Plot learning curve
    import matplotlib.pyplot as plt
    plt.plot(rewards)
    plt.xlabel("Episodes")
    plt.ylabel("Total Reward")
    plt.title("REINFORCE on CartPole")
    plt.show()