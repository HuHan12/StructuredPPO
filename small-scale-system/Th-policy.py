import os
import numpy as np
import random
import itertools

# ==========================================
# 1. CONFIGURATION
# ==========================================
class Config:
    # --- System Dimensions ---
    NUM_MACHINES = 3
    NUM_BUFFERS = 2
    BUFFER_CAPACITY = 5

    # --- Flexible Topology Definition ---
    MACHINE_TOPOLOGY = [
        # M1 (Index 0): Source -> B1 (Index 0)
        {'id': 0, 'inputs': [],         'output': 0},

        # M2 (Index 1): Source -> B2 (Index 1)
        {'id': 1, 'inputs': [],         'output': 1},

        # M3 (Index 2): (B1 + B2) -> Sink (Revenue)
        {'id': 2, 'inputs': [0, 1],     'output': None}
    ]

    # --- States ---
    L = 5 # States 1, 2, 3, 4, 5 (State 5 is Failure/Absorbing)

    # --- Financials ---
    REVENUE_PER_UNIT = 50.0
    GAMMA = 0.95

    OP_COSTS = [
        [5, 10, 15, 20, 25], # M1
        [5, 10, 15, 20, 25], # M2
        [5, 10, 15, 20, 25]  # M3
    ]
    PM_COSTS = [40.0, 40.0, 50.0]
    CM_COSTS = [60.0, 60.0, 80.0]

    # --- Probabilities ---
    DEGRADATION_MATRIX = [
        [0.7, 0.2, 0.1, 0.0, 0.0], # State 1
        [0.0, 0.6, 0.4, 0.0, 0.0], # State 2
        [0.0, 0.0, 0.5, 0.5, 0.0], # State 3
        [0.0, 0.0, 0.0, 0.4, 0.6], # State 4
        [0.0, 0.0, 0.0, 0.0, 1.0]  # State 5 (Failure)
    ]

    PM_RATE = 0.6
    CM_RATE = 0.3

    # --- Evaluation Settings ---
    # Per-seed evaluation: 100 episodes x 500 steps after threshold determination
    EVAL_EPISODES = 100
    EVAL_MAX_STEPS = 500

    # --- Grid Search Settings ---
    # Thresholds searched per machine: m_i >= tau triggers PM.
    # tau in {1,...,L}; tau = L is effectively "PM only when forced" (since state L triggers CM).
    GRID_VALUES = [1, 2, 3, 4, 5]
    GRID_EPISODES = 20    # Episodes per grid point
    GRID_MAX_STEPS = 500  # Steps per grid episode

# ==========================================
# 2. ENVIRONMENT
# ==========================================
class ProductionSystemEnv:
    def __init__(self, cfg):
        self.cfg = cfg
        self.machines = [{'state':1, 'status':'OP'} for _ in range(cfg.NUM_MACHINES)]
        self.buffers = [0] * cfg.NUM_BUFFERS

    def reset(self):
        self.machines = [{'state':1, 'status':'OP'} for _ in range(self.cfg.NUM_MACHINES)]
        self.buffers = [0] * self.cfg.NUM_BUFFERS
        return self.get_state()

    def get_state(self):
        s = [m['state'] if m['status']=='OP' else self.cfg.L+1 for m in self.machines]
        b = self.buffers
        return np.array(s + b, dtype=np.float32)

    def step(self, binary_actions):
        # binary_actions: list of 0/1 (0=NoOp, 1=Maintain)
        reward = 0

        # 1. Decision
        for i, m in enumerate(self.machines):
            if m['state'] == self.cfg.L and m['status'] == 'OP':
                m['status'] = 'CM'
            elif m['status'] == 'OP':
                if binary_actions[i] == 1: m['status'] = 'PM'

        # 2. Maintenance & Costs
        avail = [False] * self.cfg.NUM_MACHINES
        for i, m in enumerate(self.machines):
            if m['status'] != 'OP':
                if m['status'] == 'PM':
                    reward -= self.cfg.PM_COSTS[i]; rate = self.cfg.PM_RATE
                else:
                    reward -= self.cfg.CM_COSTS[i]; rate = self.cfg.CM_RATE
                if np.random.rand() < rate: m['state'] = 1; m['status'] = 'OP'
            else:
                avail[i] = True

        # 3. Production
        active = []
        for m_conf in self.cfg.MACHINE_TOPOLOGY:
            mid = m_conf['id']
            if not avail[mid]: continue
            if m_conf['output'] is not None and self.buffers[m_conf['output']] >= self.cfg.BUFFER_CAPACITY: continue
            starved = False
            for iid in m_conf['inputs']:
                if self.buffers[iid] <= 0: starved = True; break
            if starved: continue
            active.append(m_conf)

        # Execute Active Machines
        for m_conf in active:
            mid = m_conf['id']
            m = self.machines[mid]

            # A. Deduct Operation Cost
            reward -= self.cfg.OP_COSTS[mid][m['state']-1]

            # B. Trigger Degradation
            probs = self.cfg.DEGRADATION_MATRIX[m['state']-1]
            m['state'] = np.random.choice(len(probs), p=probs) + 1

            # C. Update Buffers and Revenue
            for iid in m_conf['inputs']: self.buffers[iid] -= 1
            if m_conf['output'] is not None: self.buffers[m_conf['output']] += 1
            else: reward += self.cfg.REVENUE_PER_UNIT

        return self.get_state(), reward, False, {}

# ==========================================
# 3. 1TH POLICY
# ==========================================
def threshold_action(machines, thresholds):
    """Given current machine objects and per-machine thresholds tau_i,
    return binary PM action: 1 if (operational and state >= tau_i), else 0.
    Failure state is handled inside env (forces CM)."""
    actions = []
    for i, m in enumerate(machines):
        if m['status'] == 'OP' and m['state'] >= thresholds[i]:
            actions.append(1)
        else:
            actions.append(0)
    return actions

def evaluate_policy(cfg, env, thresholds, num_episodes, max_steps):
    """Run num_episodes episodes with the given fixed threshold vector. Returns array of episode rewards."""
    rewards = []
    for _ in range(num_episodes):
        env.reset()
        ep_r = 0
        for _ in range(max_steps):
            a = threshold_action(env.machines, thresholds)
            _, r, _, _ = env.step(a)
            ep_r += r
        rewards.append(ep_r)
    return np.array(rewards)

def grid_search(cfg, env):
    """Joint grid search over thresholds in GRID_VALUES^NUM_MACHINES.
    Returns best threshold tuple and dict of all results."""
    grid = list(itertools.product(cfg.GRID_VALUES, repeat=cfg.NUM_MACHINES))
    results = {}
    best_mean = -np.inf
    best_thresh = None
    for thresh in grid:
        ep_rewards = evaluate_policy(cfg, env, list(thresh), cfg.GRID_EPISODES, cfg.GRID_MAX_STEPS)
        mean_r = ep_rewards.mean()
        results[thresh] = mean_r
        if mean_r > best_mean:
            best_mean = mean_r
            best_thresh = thresh
    return best_thresh, best_mean, results

# ==========================================
# 4. MAIN EXECUTION (5 TRIALS)
# ==========================================
if __name__ == "__main__":
    print(f"\n{'='*40}")
    print(f"STARTING BENCHMARK: 1TH (5 TRIALS)")
    print(f"{'='*40}")

    seeds = [42, 43, 44, 45, 46]

    # Save the single summary file alongside this script.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    summary_file = os.path.join(script_dir, "1TH_3machine_results.txt")

    per_seed_eval_means = []
    per_seed_records = []  # (seed, best_thresh, eval_mean, eval_std)

    for trial_idx, seed in enumerate(seeds):
        print(f"\n--- Starting Trial {trial_idx + 1}/5 (Seed: {seed}) ---")

        # 1. Set Seed
        random.seed(seed)
        np.random.seed(seed)

        # 2. Init
        cfg = Config()
        env = ProductionSystemEnv(cfg)

        # 3. Grid search for optimal thresholds
        print(f"[Seed {seed}] Running grid search ({len(cfg.GRID_VALUES)**cfg.NUM_MACHINES} points x {cfg.GRID_EPISODES} eps)...")
        best_thresh, best_mean, _ = grid_search(cfg, env)
        print(f"[Seed {seed}] Best thresh={best_thresh}, grid score={best_mean:.1f}")

        # 4. Evaluation on 100 independent runs x 500 steps (post-threshold-determination eval).
        eval_rewards = evaluate_policy(cfg, env, list(best_thresh),
                                       cfg.EVAL_EPISODES, cfg.EVAL_MAX_STEPS)
        eval_mean = float(eval_rewards.mean())
        eval_std = float(eval_rewards.std())
        print(f"[Seed {seed}] Eval ({cfg.EVAL_EPISODES} eps x {cfg.EVAL_MAX_STEPS} steps): "
              f"mean={eval_mean:.1f}, std={eval_std:.1f}")

        per_seed_eval_means.append(eval_mean)
        per_seed_records.append((seed, best_thresh, eval_mean, eval_std))

    # Aggregate across seeds
    overall_mean = float(np.mean(per_seed_eval_means))
    overall_std = float(np.std(per_seed_eval_means, ddof=1))

    print(f"\n{'='*40}")
    print(f"FINAL 1TH RESULT (3-machine system)")
    print(f"  Across {len(seeds)} seeds, headline = per-seed eval mean "
          f"({Config.EVAL_EPISODES} eps x {Config.EVAL_MAX_STEPS} steps)")
    print(f"  Mean: {overall_mean:.2f}")
    print(f"  Std (across seeds, ddof=1): {overall_std:.2f}")
    print(f"{'='*40}")

    # Save one txt file with per-seed lines and final mean/std.
    with open(summary_file, 'w') as f:
        f.write("1TH Benchmark Results - 3-machine system\n")
        f.write(f"Evaluation: {Config.EVAL_EPISODES} episodes x {Config.EVAL_MAX_STEPS} steps per seed\n")
        f.write("\nPer-seed details:\n")
        f.write(f"Seed | Best Thresholds | Eval Mean | Eval Std (within-seed, {Config.EVAL_EPISODES} eps)\n")
        for seed, thresh, m, s in per_seed_records:
            f.write(f"{seed} | {thresh} | {m:.2f} | {s:.2f}\n")
        f.write("\nFinal headline (mean +- std across seeds):\n")
        f.write(f"  Mean = {overall_mean:.2f}\n")
        f.write(f"  Std  = {overall_std:.2f}\n")

    print(f"\nResults saved to {summary_file}")