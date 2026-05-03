import numpy as np

# ============================================================
# GRIDWORLD PARAMETERS (REDUCED)
# ============================================================

GRID_SIZE = 3
NUM_STATES = 9

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTIONS = [UP, DOWN, LEFT, RIGHT]

TERMINAL_STATES = [0, 8]

gamma = 0.9        # lower gamma → fewer iterations
theta = 1e-6


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def is_terminal(s):
    return s in TERMINAL_STATES


def next_state(s, a):
    row, col = divmod(s, GRID_SIZE)

    if a == UP:
        row = max(row - 1, 0)
    elif a == DOWN:
        row = min(row + 1, GRID_SIZE - 1)
    elif a == LEFT:
        col = max(col - 1, 0)
    elif a == RIGHT:
        col = min(col + 1, GRID_SIZE - 1)

    return row * GRID_SIZE + col


# ============================================================
# POLICY EVALUATION (DP)
# ============================================================

def policy_evaluation():
    V = np.zeros(NUM_STATES)
    iterations = 0

    while True:
        delta = 0
        iterations += 1

        for s in range(NUM_STATES):
            if is_terminal(s):
                continue

            old_v = V[s]
            new_v = 0

            for a in ACTIONS:
                s_next = next_state(s, a)
                reward = -1
                new_v += 0.25 * (reward + gamma * V[s_next])

            V[s] = new_v
            delta = max(delta, abs(old_v - new_v))

        if delta < theta:
            print(f"Converged in {iterations} iterations\n")
            break

    return V


# ============================================================
# RUN AND DISPLAY
# ============================================================

V = policy_evaluation()

print("State Value Function (3×3 GridWorld):\n")
for i in range(NUM_STATES):
    print(f"{V[i]:6.2f}", end=" ")
    if (i + 1) % GRID_SIZE == 0:
        print()
