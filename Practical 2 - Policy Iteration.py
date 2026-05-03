import numpy as np

# Gridworld 3x3
GRID_SIZE = 3
NUM_STATES = GRID_SIZE * GRID_SIZE
ACTIONS = ['U', 'D', 'L', 'R']
NUM_ACTIONS = len(ACTIONS)

gamma = 1
theta = 1e-4  # convergence threshold

# Terminal states
terminal_states = [0, NUM_STATES - 1]

# Helper: convert state to row, col
def state_to_pos(state):
    return divmod(state, GRID_SIZE)

# Helper: convert row, col to state
def pos_to_state(row, col):
    return row * GRID_SIZE + col

# Transition function
def step(state, action):
    if state in terminal_states:
        return state, 0  # no reward from terminal

    row, col = state_to_pos(state)

    if action == 0:  # Up
        row = max(row - 1, 0)
    elif action == 1:  # Down
        row = min(row + 1, GRID_SIZE - 1)
    elif action == 2:  # Left
        col = max(col - 1, 0)
    elif action == 3:  # Right
        col = min(col + 1, GRID_SIZE - 1)

    next_state = pos_to_state(row, col)
    reward = -1
    return next_state, reward


def policy_iteration():
    # Initialize random policy
    policy = np.ones([NUM_STATES, NUM_ACTIONS]) / NUM_ACTIONS
    V = np.zeros(NUM_STATES)

    while True:
        # -----------------
        # Policy Evaluation
        # -----------------
        while True:
            delta = 0
            for s in range(NUM_STATES):
                if s in terminal_states:
                    continue

                v = 0
                for a in range(NUM_ACTIONS):
                    next_state, reward = step(s, a)
                    v += policy[s, a] * (reward + gamma * V[next_state])

                delta = max(delta, abs(V[s] - v))
                V[s] = v

            if delta < theta:
                break

        # -----------------
        # Policy Improvement
        # -----------------
        policy_stable = True

        for s in range(NUM_STATES):
            if s in terminal_states:
                continue

            old_action = np.argmax(policy[s])

            action_values = np.zeros(NUM_ACTIONS)

            for a in range(NUM_ACTIONS):
                next_state, reward = step(s, a)
                action_values[a] = reward + gamma * V[next_state]

            best_action = np.argmax(action_values)

            # Update policy (deterministic)
            new_policy = np.zeros(NUM_ACTIONS)
            new_policy[best_action] = 1.0
            policy[s] = new_policy

            if old_action != best_action:
                policy_stable = False

        if policy_stable:
            break

    return policy, V


if __name__ == "__main__":
    optimal_policy, optimal_value = policy_iteration()

    print("\nOptimal Value Function:")
    print(optimal_value.reshape((GRID_SIZE, GRID_SIZE)))

    print("\nOptimal Policy (0=U, 1=D, 2=L, 3=R):")
    print(np.argmax(optimal_policy, axis=1).reshape((GRID_SIZE, GRID_SIZE)))
