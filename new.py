"""
=====================================================================
        RL PRACTICAL — ALL 5 EXPERIMENTS (each one standalone)
=====================================================================
Every experiment below is COMPLETE on its own (own imports, own data).
You can copy any ONE block into a fresh notebook and it will run.

THE ONE IDEA BEHIND EVERYTHING:
    value of where I am = reward now + gamma * value of where I go next

Memory hook:  1 = Drift | 2 = Coin | 3 = Best | 4 = Replay | 5 = Live
=====================================================================
"""

# #####################################################################
# EXPERIMENT 1 : Student MRP  (Level "DRIFT")
# ---------------------------------------------------------------------
# No actions. The student is pushed from state to state by fixed
# probabilities. We find v(s) = how good it is to be in each state.
#   Formula:  v = R + gamma * P * v
#   Solve 2 ways:
#     (a) Analytical : v = (I - gamma*P)^-1 * R
#     (b) Iterative  : repeat v = R + gamma*P*v until it stops changing
# #####################################################################
import numpy as np

states = ["C1", "C2", "C3", "Pass", "Pub", "FB", "Sleep"]

# P[i][j] = probability of going from state i to state j
# (read each row straight from the arrows in the diagram; each row sums to 1)
#              C1   C2   C3  Pass  Pub   FB  Sleep
P = np.array(
    [
        [0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0],  # C1   -> C2 / FB
        [0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.2],  # C2   -> C3 / Sleep
        [0.0, 0.0, 0.0, 0.6, 0.4, 0.0, 0.0],  # C3   -> Pass / Pub
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # Pass -> Sleep
        [0.2, 0.4, 0.4, 0.0, 0.0, 0.0, 0.0],  # Pub  -> C1 / C2 / C3
        [0.1, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0],  # FB   -> C1 / FB
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ]
)  # Sleep -> Sleep (terminal)

# R[i] = reward received for being in state i
R = np.array([-2.0, -2.0, -2.0, 10.0, 1.0, -1.0, 0.0])


def solve_analytical(P, R, gamma):
    """v = (I - gamma*P)^-1 * R  -> solved with np.linalg.solve."""
    if gamma == 1.0:
        # At gamma=1 the Sleep row of (I - P) is all zeros -> matrix is
        # singular (can't invert). So drop the terminal state, solve the
        # rest, and set v(Sleep) = 0 at the end.
        I = np.identity(6)
        v = np.linalg.solve(I - P[:-1, :-1], R[:-1])
        return np.append(v, 0.0)
    I = np.identity(7)
    return np.linalg.solve(I - gamma * P, R)


def solve_iterative(P, R, gamma, tol=1e-6):
    """Start with all zeros, keep applying the Bellman equation."""
    v = np.zeros(7)
    while True:
        v_new = R + gamma * P.dot(v)  # Bellman expectation equation
        v_new[-1] = 0.0  # terminal state always 0
        if np.max(np.abs(v_new - v)) < tol:  # stopped changing -> done
            return v_new
        v = v_new


for gamma in [1.0, 0.9]:
    v_exact = solve_analytical(P, R, gamma)
    v_iter = solve_iterative(P, R, gamma)
    print(f"\nEXP 1 | gamma = {gamma}")
    print(f"{'State':<6} | {'Analytical':>10} | {'Iterative':>10}")
    for s, a, b in zip(states, v_exact, v_iter):
        print(f"{s:<6} | {a:10.2f} | {b:10.2f}")
# Expected (gamma=1): C1=-12.5 C2=1.5 C3=4.3 Pass=10 Pub=0.8 FB=-22.5
# Check by hand:  C3 = -2 + 0.6*10 + 0.4*0.8 = 4.3


# #####################################################################
# EXPERIMENT 2 : Policy Evaluation in Student MDP  (Level "COIN")
# ---------------------------------------------------------------------
# Now states have ACTIONS. The policy is random: every action has
# equal probability (coin flip). We find v_pi(s) for this policy.
#   q(s,a)  = sum over outcomes of  p * (r + gamma * V[next])
#   v_pi(s) = sum over actions of   pi(a|s) * q(s,a)     <- AVERAGE
# #####################################################################
import numpy as np

states = ["C1", "C2", "C3", "Facebook", "Sleep"]
gamma = 1.0  # diagram values are for gamma = 1
theta = 1e-6  # stop when change is smaller than this

# mdp[state][action] = list of (probability, next_state, reward)
# (one arrow in the diagram = one action)
mdp = {
    "C1": {"Study": [(1.0, "C2", -2)], "Facebook": [(1.0, "Facebook", -1)]},
    "C2": {"Study": [(1.0, "C3", -2)], "Sleep": [(1.0, "Sleep", 0)]},
    "C3": {
        "Study": [(1.0, "Sleep", 10)],
        "Pub": [(0.2, "C1", 1), (0.4, "C2", 1), (0.4, "C3", 1)],
    },
    "Facebook": {"Facebook": [(1.0, "Facebook", -1)], "Quit": [(1.0, "C1", 0)]},
    "Sleep": {},  # terminal: no actions, value stays 0
}

V = np.zeros(len(states))

for iteration in range(1000):
    V_new = np.copy(V)
    for i, s in enumerate(states):
        if s == "Sleep":
            continue  # terminal
        pi = 1.0 / len(mdp[s])  # equal prob per action
        v = 0
        for action, outcomes in mdp[s].items():
            # q(s,a): expected reward + discounted value of next state
            q = sum(p * (r + gamma * V[states.index(nxt)]) for p, nxt, r in outcomes)
            v += pi * q  # weighted AVERAGE
        V_new[i] = v
    delta = np.max(np.abs(V_new - V))  # biggest change
    V = V_new
    if delta < theta:
        print(f"\nEXP 2 | Policy Evaluation converged in {iteration + 1} iterations")
        break

for s, v in zip(states, V):
    print(f"  {s:<9}: {v:6.2f}")
# Expected: C1=-1.3  C2=2.7  C3=7.4  Facebook=-2.3  Sleep=0
# Check by hand: C3 = 0.5*(1 + 0.2*-1.3 + 0.4*2.7 + 0.4*7.4) + 0.5*10 = 7.4


# #####################################################################
# EXPERIMENT 3 : Value Iteration (Bellman Optimality) (Level "BEST")
# ---------------------------------------------------------------------
# Same MDP as Exp 2, but now we want the BEST possible value.
#   v*(s) = max over actions of q(s,a)                   <- MAX
# Only change from Exp 2: "average" becomes "max".
# Then optimal policy = action with highest q in each state.
# #####################################################################
import numpy as np

states = ["C1", "C2", "C3", "Facebook", "Sleep"]
gamma = 1.0
theta = 1e-6

mdp = {
    "C1": {"Study": [(1.0, "C2", -2)], "Facebook": [(1.0, "Facebook", -1)]},
    "C2": {"Study": [(1.0, "C3", -2)], "Sleep": [(1.0, "Sleep", 0)]},
    "C3": {
        "Study": [(1.0, "Sleep", 10)],
        "Pub": [(0.2, "C1", 1), (0.4, "C2", 1), (0.4, "C3", 1)],
    },
    "Facebook": {"Facebook": [(1.0, "Facebook", -1)], "Quit": [(1.0, "C1", 0)]},
    "Sleep": {},
}


def q_value(V, s, action):
    """Expected return of taking `action` in state s."""
    return sum(p * (r + gamma * V[states.index(nxt)]) for p, nxt, r in mdp[s][action])


V = np.zeros(len(states))

for iteration in range(1000):
    V_new = np.copy(V)
    for i, s in enumerate(states):
        if s == "Sleep":
            continue
        # Bellman OPTIMALITY: take the best action's value
        V_new[i] = max(q_value(V, s, a) for a in mdp[s])
    delta = np.max(np.abs(V_new - V))
    V = V_new
    if delta < theta:
        print(f"\nEXP 3 | Value Iteration converged in {iteration + 1} iterations")
        break

# Extract optimal policy: in each state pick the action with highest q
print("Optimal values and policy:")
for i, s in enumerate(states):
    if s == "Sleep":
        print(f"  {s:<9}: v* = {V[i]:5.1f}   (terminal)")
    else:
        best = max(mdp[s], key=lambda a: q_value(V, s, a))
        print(f"  {s:<9}: v* = {V[i]:5.1f}   best action = {best}")
# Expected: C1=6 (Study) C2=8 (Study) C3=10 (Study) Facebook=6 (Quit)
# Check by hand: C1 = max(Study: -2 + 8, Facebook: -1 + 6) = 6


# #####################################################################
# EXPERIMENT 4 : On-Policy First-Visit Monte-Carlo Control
#                (Level "REPLAY")
# ---------------------------------------------------------------------
# No model given. Agent plays FULL episodes in a 4x4 grid, then looks
# back and averages the returns it got for each (state, action).
#   G     = gamma*G + r          (computed walking BACKWARDS)
#   Q(s,a) = average of all first-visit returns G for (s,a)
#
# Grid:   S( 0)  .( 1)  .( 2)  .( 3)      S = start
#         .( 4)  .( 5)  .( 6)  .( 7)      G = goal  (+10, ends)
#         .( 8)  .( 9)  X(10)  .(11)      X = trap  (-10, ends)
#         .(12)  .(13)  .(14)  G(15)      . = step  (-0.05)
# Actions: 0=UP 1=RIGHT 2=DOWN 3=LEFT
# #####################################################################
import numpy as np
import random

n_states, n_actions = 16, 4
gamma = 0.9  # discount factor
epsilon = 1.0  # start fully random (explore)
epsilon_decay = 0.995  # explore a bit less each episode
min_epsilon = 0.05
n_episodes = 2000

Q = np.zeros((n_states, n_actions))
returns_sum = np.zeros((n_states, n_actions))  # total of returns seen
returns_count = np.zeros((n_states, n_actions))  # how many returns seen


def step(state, action):
    """Environment: move in the grid, return (next_state, reward, done)."""
    row, col = state // 4, state % 4  # state number -> row, col
    if action == 0:
        row = max(0, row - 1)  # UP    (min/max = stay in grid)
    elif action == 1:
        col = min(3, col + 1)  # RIGHT
    elif action == 2:
        row = min(3, row + 1)  # DOWN
    elif action == 3:
        col = max(0, col - 1)  # LEFT
    next_state = row * 4 + col  # row, col -> state number
    if next_state == 15:
        return next_state, 10.0, True  # goal
    if next_state == 10:
        return next_state, -10.0, True  # trap
    return next_state, -0.05, False  # normal step


def choose_action(state, epsilon):
    """Epsilon-greedy: random with prob epsilon, else best known action."""
    if random.uniform(0, 1) < epsilon:
        return random.randint(0, n_actions - 1)  # explore
    return int(np.argmax(Q[state]))  # exploit


for episode in range(n_episodes):
    # ---- 1) Play one full episode and record it ----
    state, done = 0, False
    episode_history = []  # list of (state, action, reward)
    while not done and len(episode_history) < 100:  # cap to avoid endless loops
        action = choose_action(state, epsilon)
        next_state, reward, done = step(state, action)
        episode_history.append((state, action, reward))
        state = next_state

    # ---- 2) Walk BACKWARDS computing return G, update Q ----
    G = 0
    for t in reversed(range(len(episode_history))):
        state, action, reward = episode_history[t]
        G = gamma * G + reward
        # FIRST-visit: update only if (state, action) did not appear earlier
        earlier = [(s, a) for s, a, _ in episode_history[:t]]
        if (state, action) not in earlier:
            returns_sum[state, action] += G
            returns_count[state, action] += 1
            Q[state, action] = returns_sum[state, action] / returns_count[state, action]

    # ---- 3) Explore less next time ----
    epsilon = max(min_epsilon, epsilon * epsilon_decay)

print("\nEXP 4 | Monte-Carlo training completed")
print("Q-table (states 0-4):\n", np.round(Q[0:5], 2))

# Test: follow the best action from start (no exploration)
state, done, path = 0, False, [0]
while not done and len(path) < 20:
    state, reward, done = step(state, int(np.argmax(Q[state])))
    path.append(state)
print("Path found by MC agent:", path)  # e.g. [0, 1, 2, 3, 7, 11, 15]


# #####################################################################
# EXPERIMENT 5 : Q-Learning, Off-Policy TD Control  (Level "LIVE")
# ---------------------------------------------------------------------
# Same 4x4 grid, but learn after EVERY step (don't wait for episode end).
#   td_target = r + gamma * max_a' Q(s', a')
#   Q(s,a)   += alpha * (td_target - Q(s,a))
# OFF-policy: acts epsilon-greedy, but learns the greedy policy (the max).
#
# Grid:   S( 0)  .( 1)  .( 2)  .( 3)      S = start
#         .( 4)  .( 5)  .( 6)  .( 7)      G = goal  (+10, ends)
#         .( 8)  .( 9)  X(10)  .(11)      X = trap  (-10, ends)
#         .(12)  .(13)  .(14)  G(15)      . = step  (-0.01)
# Actions: 0=UP 1=RIGHT 2=DOWN 3=LEFT
# #####################################################################
import numpy as np
import random

n_states, n_actions = 16, 4
alpha = 0.1  # learning rate: size of each correction
gamma = 0.99  # discount factor
epsilon = 1.0  # start fully random
epsilon_decay = 0.995
min_epsilon = 0.01
n_episodes = 1000

Q = np.zeros((n_states, n_actions))


def step(state, action):
    """Environment: move in the grid, return (next_state, reward, done)."""
    row, col = state // 4, state % 4
    if action == 0:
        row = max(0, row - 1)  # UP
    elif action == 1:
        col = min(3, col + 1)  # RIGHT
    elif action == 2:
        row = min(3, row + 1)  # DOWN
    elif action == 3:
        col = max(0, col - 1)  # LEFT
    next_state = row * 4 + col
    if next_state == 15:
        return next_state, 10.0, True  # goal
    if next_state == 10:
        return next_state, -10.0, True  # trap
    return next_state, -0.01, False  # normal step


def choose_action(state, epsilon):
    """Epsilon-greedy action selection."""
    if random.uniform(0, 1) < epsilon:
        return random.randint(0, n_actions - 1)  # explore
    return int(np.argmax(Q[state]))  # exploit


for episode in range(n_episodes):
    state, done = 0, False
    while not done:
        action = choose_action(state, epsilon)  # act (eps-greedy)
        next_state, reward, done = step(state, action)

        # ---- Q-learning update (happens every step) ----
        best_next = np.max(Q[next_state])  # learn (greedy max)
        td_target = reward + gamma * best_next * (
            not done
        )  # no future if episode ended
        td_error = td_target - Q[state, action]  # how wrong we were
        Q[state, action] += alpha * td_error  # small correction

        state = next_state
    epsilon = max(min_epsilon, epsilon * epsilon_decay)

print("\nEXP 5 | Q-Learning training completed")
print("Q-table:\n", np.round(Q, 2))

# Test: follow the best action from start
state, done, path = 0, False, [0]
while not done and len(path) < 20:
    state, reward, done = step(state, int(np.argmax(Q[state])))
    path.append(state)
print("Path found by Q-Learning agent:", path)  # any 6-move path to 15 avoiding 10
