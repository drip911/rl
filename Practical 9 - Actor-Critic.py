import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# ==============================
# Actor-Critic Network
# ==============================
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU()
        )

        self.actor = nn.Sequential(
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )

        self.critic = nn.Linear(128, 1)

    def forward(self, x):
        x = self.shared(x)
        return self.actor(x), self.critic(x)


# ==============================
# TRAIN FUNCTION
# ==============================
def train(env, model, optimizer, episodes=500, gamma=0.99):

    rewards_history = []

    for ep in range(episodes):

        state, _ = env.reset()

        log_probs = []
        values = []
        rewards = []
        entropies = []

        done = False

        while not done:

            state = torch.tensor(state, dtype=torch.float32)

            probs, value = model(state)

            dist = torch.distributions.Categorical(probs)
            action = dist.sample()

            log_probs.append(dist.log_prob(action))
            entropies.append(dist.entropy())
            values.append(value)

            next_state, reward, terminated, truncated, _ = env.step(action.item())

            rewards.append(reward)

            state = next_state
            done = terminated or truncated

        # ==============================
        # Compute RETURNS (NO NORMALIZATION)
        # ==============================
        returns = []
        G = 0

        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns, dtype=torch.float32)
        values = torch.cat(values).squeeze()

        # Advantage
        advantage = returns - values.detach()

        log_probs = torch.stack(log_probs)
        entropies = torch.stack(entropies)

        # ==============================
        # LOSS
        # ==============================
        actor_loss = -(log_probs * advantage).mean() - 0.001 * entropies.mean()
        critic_loss = advantage.pow(2).mean()

        loss = actor_loss + 0.5 * critic_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_reward = sum(rewards)
        rewards_history.append(total_reward)

        if (ep + 1) % 50 == 0:
            print(f"Episode {ep+1}, Reward: {total_reward}")

    return rewards_history


# ==============================
# MAIN
# ==============================
if __name__ == "__main__":

    env = gym.make("CartPole-v1")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    model = ActorCritic(state_dim, action_dim)

    optimizer = optim.Adam(model.parameters(), lr=0.001)

    rewards = train(env, model, optimizer, episodes=1000)

    print("\nTraining Completed!")

    plt.plot(rewards)
    plt.xlabel("Episodes")
    plt.ylabel("Reward")
    plt.title("Actor-Critic on CartPole")
    plt.show()