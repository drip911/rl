import numpy as np
import gymnasium as gym
from collections import defaultdict

# Create Blackjack environment
env = gym.make("Blackjack-v1")

gamma = 1.0
num_episodes = 50000

# State value storage
returns_sum = defaultdict(float)
returns_count = defaultdict(float)
V = defaultdict(float)


# ------------------------------------------------------------
# Policy: stick if player sum >= 20
# ------------------------------------------------------------
def policy(state):
    player_sum, dealer_card, usable_ace = state
    if player_sum >= 20:
        return 0   # stick
    else:
        return 1   # hit


# ------------------------------------------------------------
# Monte Carlo Prediction
# ------------------------------------------------------------
for episode in range(num_episodes):

    episode_data = []
    state, _ = env.reset()

    done = False

    while not done:

        action = policy(state)
        next_state, reward, terminated, truncated, _ = env.step(action)

        episode_data.append((state, reward))

        done = terminated or truncated
        state = next_state

    # Compute returns
    G = 0
    visited_states = set()

    for t in reversed(range(len(episode_data))):

        state_t, reward_t = episode_data[t]
        G = gamma * G + reward_t

        # First-visit MC
        if state_t not in visited_states:
            returns_sum[state_t] += G
            returns_count[state_t] += 1
            V[state_t] = returns_sum[state_t] / returns_count[state_t]
            visited_states.add(state_t)


# ------------------------------------------------------------
# Display some state values
# ------------------------------------------------------------
print("\nEstimated Value Function V(s):\n")

for state, value in list(V.items())[:20]:
    print(state, ":", round(value,3))