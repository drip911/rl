import numpy as np

# ------------------------------------------------------------
# Environment Parameters
# ------------------------------------------------------------
GRID_SIZE = 5
NUM_STATES = GRID_SIZE * GRID_SIZE

# Actions
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTIONS = [UP, DOWN, LEFT, RIGHT]

# Terminal states
TERMINAL_STATES = [0, 15]

gamma = 0.9        # Discount factor
theta = 1e-6       # Convergence threshold


# ------------------------------------------------------------
# Helper Functions
# ------------------------------------------------------------

def is_terminal(state):
    return state in TERMINAL_STATES


def next_state(state, action):
    row, col = divmod(state, GRID_SIZE)

    if action == UP:
        row = max(row - 1, 0)
    elif action == DOWN:
        row = min(row + 1, GRID_SIZE - 1)
    elif action == LEFT:
        col = max(col - 1, 0)
    elif action == RIGHT:
        col = min(col + 1, GRID_SIZE - 1)

    return row * GRID_SIZE + col


# ------------------------------------------------------------
# VALUE ITERATION ALGORITHM
# ------------------------------------------------------------

def value_iteration():
    V = np.zeros(NUM_STATES)
    iterations = 0

    while True:
        delta = 0
        iterations += 1

        for s in range(NUM_STATES):

            if is_terminal(s):
                continue

            old_value = V[s]

            action_values = []

            for a in ACTIONS:
                s_next = next_state(s, a)
                reward = -1

                value = reward + gamma * V[s_next]
                action_values.append(value)

            V[s] = max(action_values)

            delta = max(delta, abs(old_value - V[s]))

        if delta < theta:
            print("\nConverged in", iterations, "iterations")
            break

    return V


# ------------------------------------------------------------
# Extract Optimal Policy
# ------------------------------------------------------------

def extract_policy(V):

    policy = [''] * NUM_STATES
    symbols = ['U','D','L','R']

    for s in range(NUM_STATES):

        if is_terminal(s):
            policy[s] = 'T'
            continue

        best_action = None
        best_value = float('-inf')

        for a in ACTIONS:
            s_next = next_state(s, a)
            value = -1 + gamma * V[s_next]

            if value > best_value:
                best_value = value
                best_action = a

        policy[s] = symbols[best_action]

    return policy


# ------------------------------------------------------------
# Run Algorithm
# ------------------------------------------------------------

V = value_iteration()
policy = extract_policy(V)

# ------------------------------------------------------------
# Display Results
# ------------------------------------------------------------

print("\nOptimal Value Function:\n")

for i in range(NUM_STATES):
    print(f"{V[i]:6.2f}", end=" ")
    if (i+1) % GRID_SIZE == 0:
        print()

print("\nOptimal Policy:\n")

for i in range(NUM_STATES):
    print(f"{policy[i]:>3}", end=" ")
    if (i+1) % GRID_SIZE == 0:
        print()