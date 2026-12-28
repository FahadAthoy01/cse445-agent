# qlearning_gridworld.py
# CSE 445 Assignment 3, Problem 1(d): Q-learning in a 2x2 GridWorld
import numpy as np

# Environment. A state is written (first, second) exactly as in the figure:
#     (0,1)          (1,1) Goal
#     (0,0) Start    (1,0)
# So RIGHT adds 1 to the first number and UP adds 1 to the second number.
STATES = [(0, 0), (0, 1), (1, 0), (1, 1)]
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
MOVE = {"UP": (0, 1), "DOWN": (0, -1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
START, GOAL = (0, 0), (1, 1)


def step(state, action):
    """Take one action. Returns (next_state, reward, done)."""
    a = state[0] + MOVE[action][0]
    b = state[1] + MOVE[action][1]
    next_state = (a, b) if a in (0, 1) and b in (0, 1) else state  # wall: stay
    done = next_state == GOAL
    return next_state, (1.0 if done else 0.0), done


def choose_action(Q, s, epsilon, rng):
    """Epsilon-greedy: explore with probability epsilon, else best action."""
    if rng.random() < epsilon:
        return int(rng.integers(len(ACTIONS)))
    best = np.flatnonzero(Q[s] == Q[s].max())   # break ties randomly
    return int(rng.choice(best))


def train(episodes=500, alpha=0.1, gamma=0.9, eps_start=1.0, eps_min=0.1,
          eps_decay=0.995, seed=42):
    rng = np.random.default_rng(seed)
    Q = np.zeros((len(STATES), len(ACTIONS)))          # Requirement 1
    visits = np.zeros_like(Q, dtype=int)               # how often each pair is tried
    steps_log, reward_log = [], []
    epsilon = eps_start
    for _ in range(episodes):                          # Requirement 3
        state, done, steps, total = START, False, 0, 0.0
        while not done:
            s = STATES.index(state)
            a = choose_action(Q, s, epsilon, rng)      # Requirement 2
            next_state, r, done = step(state, ACTIONS[a])
            s2 = STATES.index(next_state)
            target = r if done else r + gamma * Q[s2].max()
            Q[s, a] += alpha * (target - Q[s, a])      # Bellman update
            visits[s, a] += 1
            state, steps, total = next_state, steps + 1, total + r
        steps_log.append(steps)
        reward_log.append(total)
        epsilon = max(eps_min, epsilon * eps_decay)    # decaying epsilon
    return Q, steps_log, reward_log, visits


def print_q_table(Q, title):                           # Requirement 4
    print(f"\n{title}")
    print(f"{'State':<8}" + "".join(f"{a:>9}" for a in ACTIONS) + "   Best")
    for i, s in enumerate(STATES):
        best = "terminal" if s == GOAL else " / ".join(
            ACTIONS[j] for j in np.flatnonzero(np.isclose(Q[i], Q[i].max(), atol=5e-3)))
        name = f"({s[0]},{s[1]})"
        print(f"{name:<8}" + "".join(f"{q:>9.4f}" for q in Q[i]) + f"   {best}")


def exact_q(gamma=0.9):
    """True Q* found by repeating the Bellman optimality equation."""
    Q = np.zeros((4, 4))
    for _ in range(200):
        for i, s in enumerate(STATES[:3]):
            for j, a in enumerate(ACTIONS):
                s2, r, done = step(s, a)
                Q[i, j] = r if done else r + gamma * Q[STATES.index(s2)].max()
    return Q


if __name__ == "__main__":
    Q, steps, rewards, visits = train()
    print("Episodes:", len(steps), "| total reward:", sum(rewards))
    for lo in range(0, 500, 100):
        print(f"Episodes {lo + 1:>3}-{lo + 100}: average steps = "
              f"{np.mean(steps[lo:lo + 100]):.2f}")
    print_q_table(Q, "Learned Q-table after 500 episodes")
    print("\nNumber of times each pair was tried")
    for s, row in zip(STATES[:3], visits):
        print(f"({s[0]},{s[1]})   " + "".join(f"{n:>9}" for n in row))
    print_q_table(exact_q(), "Theoretical Q* (Bellman optimality)")
    Q_long, _, _, _ = train(episodes=20000, eps_min=1.0)
    print_q_table(Q_long, "Extra check: 20000 episodes, full exploration")
    print("Largest error against Q*: "
          f"500 episodes = {np.abs(Q - exact_q())[:3].max():.4f}, "
          f"20000 episodes = {np.abs(Q_long - exact_q()).max():.6f}")
