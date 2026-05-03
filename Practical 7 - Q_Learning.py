import numpy as np
import matplotlib.pyplot as plt

# ==============================
# Windy Gridworld Environment (STOCHASTIC WIND)
# ==============================
class WindyGridworld:
    def __init__(self):
        self.rows = 7
        self.cols = 10
        self.start = (3, 0)
        self.goal = (3, 7)

        self.wind = [0, 0, 0, 1, 1, 1, 2, 2, 1, 0]

        self.actions = {
            0: (-1, 0),  # Up
            1: (1, 0),   # Down
            2: (0, -1),  # Left
            3: (0, 1)    # Right
        }

        self.reset()

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        r, c = self.state
        dr, dc = self.actions[action]

        # Move
        r += dr
        c += dc

        # Keep column valid before wind
        c = max(0, min(self.cols - 1, c))

        # 🔹 STOCHASTIC WIND (Option 2)
        stochastic_push = np.random.choice([0, 1])
        r -= (self.wind[c] + stochastic_push)

        # Boundaries
        r = max(0, min(self.rows - 1, r))
        c = max(0, min(self.cols - 1, c))

        self.state = (r, c)

        reward = -1
        done = self.state == self.goal

        return self.state, reward, done


# ==============================
# Epsilon-Greedy Policy
# ==============================
def epsilon_greedy(Q, state, epsilon):
    if np.random.rand() < epsilon:
        return np.random.choice(4)
    else:
        return np.argmax(Q[state[0], state[1]])


# ==============================
# Q-Learning Algorithm
# ==============================
def q_learning(env, episodes=500, alpha=0.5, gamma=1.0, epsilon=0.3):  # 🔹 Option 1

    Q = np.zeros((env.rows, env.cols, 4))
    steps_per_episode = []

    print()

    for ep in range(episodes):

        state = env.reset()
        steps = 0

        while True:

            action = epsilon_greedy(Q, state, epsilon)
            next_state, reward, done = env.step(action)

            # Q-Learning update
            best_next = np.max(Q[next_state[0], next_state[1]])

            Q[state[0], state[1], action] += alpha * (
                reward + gamma * best_next - Q[state[0], state[1], action]
            )

            state = next_state
            steps += 1

            if done:
                break

        steps_per_episode.append(steps)

        # Print progress
        if (ep + 1) % 50 == 0:
            print(f"Episode {ep+1}: Steps = {steps}, Q(start) = {np.round(Q[3,0],2)}")

    return Q, steps_per_episode


# ==============================
# Extract Policy
# ==============================
def get_policy(Q):
    return np.argmax(Q, axis=2)


# ==============================
# Print Policy
# ==============================
def print_policy(policy, goal):
    action_map = {
        0: 'U',
        1: 'D',
        2: 'L',
        3: 'R'
    }

    print("\nOptimal Policy:\n")
    for i in range(policy.shape[0]):
        for j in range(policy.shape[1]):
            if (i, j) == goal:
                print(" G ", end=" ")
            else:
                print(f" {action_map[policy[i,j]]} ", end=" ")
        print()


# ==============================
# MAIN
# ==============================
if __name__ == "__main__":

    env = WindyGridworld()

    Q, steps = q_learning(env, episodes=500)

    policy = get_policy(Q)

    print("\nTraining Completed!")
    print_policy(policy, env.goal)

    # Learning curve
    plt.plot(steps, label="Q-Learning (stochastic)")
    plt.xlabel("Episodes")
    plt.ylabel("Steps per Episode")
    plt.title("Q-Learning with Exploration + Stochastic Wind")
    plt.legend()
    plt.show()