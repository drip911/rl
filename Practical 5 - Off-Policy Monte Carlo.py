import numpy as np
import gymnasium as gym
from collections import defaultdict
import random

# ------------------------------------------------------------
# Create Blackjack environment
# ------------------------------------------------------------
env = gym.make("Blackjack-v1")

gamma = 1.0
num_episodes = 50000


# ------------------------------------------------------------
# Behavior policy (random)
# ------------------------------------------------------------
def behavior_policy(state):
    return random.choice([0,1])   # 0=stick, 1=hit


# ------------------------------------------------------------
# Off-Policy Monte Carlo Control
# ------------------------------------------------------------
def off_policy_mc_control():

    Q = defaultdict(lambda: np.zeros(2))
    C = defaultdict(lambda: np.zeros(2))

    target_policy = {}

    for episode_num in range(num_episodes):

        episode = []

        state, _ = env.reset()

        done = False

        # Generate episode using behavior policy
        while not done:

            action = behavior_policy(state)

            next_state, reward, terminated, truncated, _ = env.step(action)

            episode.append((state, action, reward))

            done = terminated or truncated
            state = next_state


        # Importance sampling update
        G = 0
        W = 1

        for t in reversed(range(len(episode))):

            state, action, reward = episode[t]

            G = gamma * G + reward

            C[state][action] += W

            Q[state][action] += (W / C[state][action]) * (G - Q[state][action])

            # Greedy target policy
            best_action = np.argmax(Q[state])
            target_policy[state] = best_action

            if action != best_action:
                break

            # behavior policy probability = 0.5
            W = W * (1 / 0.5)

    return Q, target_policy


# ------------------------------------------------------------
# Run algorithm
# ------------------------------------------------------------
Q, policy = off_policy_mc_control()


# ------------------------------------------------------------
# Print some learned values
# ------------------------------------------------------------
print("\nSample Q values:\n")

for state in list(Q.keys())[:15]:
    print(state, ":", Q[state])

print("\nSample learned policy:\n")

for state in list(policy.keys())[:15]:
    print(state, "->", "Stick" if policy[state]==0 else "Hit")