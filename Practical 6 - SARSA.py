import numpy as np
import matplotlib.pyplot as plt

# ==============================
# Windy Gridworld Environment
# ==============================
class WindyGridworld:
    def __init__(self):
        self.rows = 7
        self.cols = 10
        self.start = (3, 0)
        self.goal = (3, 7)
        
        self.wind = [0, 0, 0, 1, 1, 1, 2, 2, 1, 0]
        
        self.actions = {
            0: (-1, 0),
            1: (1, 0),
            2: (0, -1),
            3: (0, 1)
        }
        
        self.reset()

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        r, c = self.state
        dr, dc = self.actions[action]
        
        r += dr
        c += dc
        
        c = max(0, min(self.cols - 1, c))
        r -= self.wind[c]
        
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
# SARSA Algorithm (WITH PRINTS)
# ==============================
def sarsa(env, episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1):
    Q = np.zeros((env.rows, env.cols, 4))
    steps_per_episode = []

    print()

    for ep in range(episodes):
        state = env.reset()
        action = epsilon_greedy(Q, state, epsilon)
        
        steps = 0
        
        while True:
            next_state, reward, done = env.step(action)
            next_action = epsilon_greedy(Q, next_state, epsilon)
            
            # SARSA Update
            Q[state[0], state[1], action] += alpha * (
                reward + gamma * Q[next_state[0], next_state[1], next_action]
                - Q[state[0], state[1], action]
            )
            
            state = next_state
            action = next_action
            steps += 1
            
            if done:
                break
        
        steps_per_episode.append(steps)

        # 🔹 PRINT PROGRESS EVERY 50 EPISODES
        if (ep + 1) % 50 == 0:
            sample_q = Q[3, 0]  # start state Q-values
            print(f"Episode {ep+1}: Steps = {steps}, Q(start) = {np.round(sample_q,2)}")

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
# Main
# ==============================
if __name__ == "__main__":
    env = WindyGridworld()
    
    Q, steps = sarsa(env, episodes=500)
    
    policy = get_policy(Q)
    
    print("\nTraining Completed!")
    print_policy(policy, env.goal)
    
    plt.plot(steps)
    plt.xlabel("Episodes")
    plt.ylabel("Steps per Episode")
    plt.title("SARSA Learning Curve (Windy Gridworld)")
    plt.show()