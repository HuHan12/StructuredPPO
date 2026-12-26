import numpy as np
import os
import random

# ==========================================
# 0. SETUP & UTILS
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)

# ==========================================
# 1. CONFIGURATION
# ==========================================
class Config:
    NUM_MACHINES = 14
    NUM_BUFFERS = 13
    L = 5
    BUFFER_CAPACITY = [1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1]

    REVENUE_PER_UNIT = 100.0
    GAMMA = 0.99

    PM_COSTS = [40, 60, 40, 40, 60, 40, 40, 40, 40, 50, 40, 40, 40, 40]
    CM_COSTS = [80, 120, 80, 80, 120, 80, 80, 80, 80, 100, 80, 80, 80, 80]
    OP_COSTS = [[5.0 * (s + 1) for s in range(5)] for i in range(14)]

    degradation_probs = [0.2607,0.0404,0.0042,0.0410,0.0122,0.0058,0.0233,0.0692,0.8126,0.0008,0.2970,0.6963,0.0063,0.8845]

    DEGRADATION_MATRIX = []
    for i in range(14):
        p = degradation_probs[i]
        DEGRADATION_MATRIX.append([
            [1-p,  p,    0.0,  0.0,  0.0],
            [0.0,  1-p,  p,    0.0,  0.0],
            [0.0,  0.0,  1-p,  p,    0.0],
            [0.0,  0.0,  0.0,  1-p,  p  ],
            [0.0,  0.0,  0.0,  0.0,  1.0]
        ])

    PM_RATES = [1.0000,0.4215,0.1439,0.4091,0.1942,0.4401,0.5660,1.0000,1.0000,0.1987,1.0000,1.0000,0.0863,1.0000]
    CM_RATES = [1.0000,0.2108,0.0719,0.2045,0.0971,0.2200,0.2830,1.0000,1.0000,0.0993,1.0000,1.0000,0.0431,1.0000]

    MACHINE_TOPOLOGY = [
        {'id': 0,  'inputs': [],           'output': 0},
        {'id': 1,  'inputs': [0, 10],      'output': 1},
        {'id': 2,  'inputs': [1],          'output': 2},
        {'id': 3,  'inputs': [2],          'output': 3},
        {'id': 4,  'inputs': [3, 12],      'output': 4},
        {'id': 5,  'inputs': [4],          'output': 5},
        {'id': 6,  'inputs': [5],          'output': 6},
        {'id': 7,  'inputs': [6],          'output': 7},
        {'id': 8,  'inputs': [7],          'output': 8},
        {'id': 9,  'inputs': [8],          'output': None},
        {'id': 10, 'inputs': [],           'output': 9},
        {'id': 11, 'inputs': [9],          'output': 10},
        {'id': 12, 'inputs': [],           'output': 11},
        {'id': 13, 'inputs': [11],         'output': 12}
    ]

    # --- Evaluation settings ---
    # Per-seed evaluation: 100 episodes x 2000 steps after threshold determination
    EVAL_EPISODES = 100
    EVAL_MAX_STEPS = 2000

    # --- Grid search settings ---
    GRID_VALUES = [1, 2, 3, 4, 5]    # tau_i: PM when m_i >= tau_i
    GRID_EPISODES = 10               # episodes per grid point
    GRID_MAX_STEPS = 2000            # steps per grid episode
    GRID_INIT_VALUES = [1, 2, 3, 4, 5]  # multi-restart: run coord-descent from each
    GRID_MAX_ROUNDS = 3              # cap on coordinate-descent passes per restart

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
                    reward -= self.cfg.PM_COSTS[i]
                    rate = self.cfg.PM_RATES[i]
                else:
                    reward -= self.cfg.CM_COSTS[i]
                    rate = self.cfg.CM_RATES[i]

                if np.random.rand() < rate:
                    m['state'] = 1
                    m['status'] = 'OP'
            else:
                avail[i] = True

        # 3. Production
        active = []
        for m_conf in self.cfg.MACHINE_TOPOLOGY:
            mid = m_conf['id']
            if not avail[mid]: continue

            if m_conf['output'] is not None:
                oid = m_conf['output']
                buffer_cap = self.cfg.BUFFER_CAPACITY[oid] if isinstance(self.cfg.BUFFER_CAPACITY, list) else self.cfg.BUFFER_CAPACITY
                if self.buffers[oid] >= buffer_cap: continue

            starved = False
            for iid in m_conf['inputs']:
                if self.buffers[iid] <= 0:
                    starved = True
                    break
            if starved: continue

            active.append(m_conf)

        for m_conf in active:
            mid = m_conf['id']
            m = self.machines[mid]
            reward -= self.cfg.OP_COSTS[mid][m['state']-1]
            mat = self.cfg.DEGRADATION_MATRIX[mid]
            probs = mat[m['state']-1]
            m['state'] = np.random.choice(len(probs), p=probs) + 1

            for iid in m_conf['inputs']: self.buffers[iid] -= 1
            if m_conf['output'] is not None: self.buffers[m_conf['output']] += 1
            else: reward += self.cfg.REVENUE_PER_UNIT

        return self.get_state(), reward, False, {}

# ==========================================
# 3. 1TH POLICY + COORDINATE-DESCENT GRID SEARCH
# ==========================================
def threshold_action(machines, thresholds):
    """PM if operational and degradation state >= tau_i. Failure forces CM in env."""
    actions = []
    for i, m in enumerate(machines):
        if m['status'] == 'OP' and m['state'] >= thresholds[i]:
            actions.append(1)
        else:
            actions.append(0)
    return actions

def evaluate_policy(env, thresholds, num_episodes, max_steps):
    """Per-episode rewards under fixed threshold vector. Returns 1D np.ndarray of length num_episodes."""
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

def coordinate_descent_search(cfg, env, init_value, log_fn=print):
    """Coordinate descent over thresholds in {1,...,L}^NUM_MACHINES from a given init.
    Init: all init_value. Sweep each machine sequentially; pick argmax over GRID_VALUES.
    Stop when a full pass produces no change, or after GRID_MAX_ROUNDS passes."""
    thresholds = [init_value] * cfg.NUM_MACHINES
    current_score = float(evaluate_policy(env, thresholds, cfg.GRID_EPISODES, cfg.GRID_MAX_STEPS).mean())
    log_fn(f"  [Init all-{init_value}] thresh={thresholds}, score={current_score:.1f}")

    history = [(list(thresholds), current_score)]

    for round_idx in range(cfg.GRID_MAX_ROUNDS):
        changed = False
        for i in range(cfg.NUM_MACHINES):
            best_val = thresholds[i]
            best_score = current_score
            for v in cfg.GRID_VALUES:
                if v == thresholds[i]: continue  # already evaluated as current_score
                trial = list(thresholds)
                trial[i] = v
                score = float(evaluate_policy(env, trial, cfg.GRID_EPISODES, cfg.GRID_MAX_STEPS).mean())
                if score > best_score:
                    best_score = score
                    best_val = v
            if best_val != thresholds[i]:
                thresholds[i] = best_val
                current_score = best_score
                changed = True
                log_fn(f"  [R{round_idx+1} M{i}] -> tau_{i}={best_val}, score={current_score:.1f}")
            history.append((list(thresholds), current_score))
        log_fn(f"  [Round {round_idx+1} done] thresh={thresholds}, score={current_score:.1f}, changed={changed}")
        if not changed:
            break

    return thresholds, current_score, history


def multi_init_search(cfg, env, log_fn=print):
    """Run coordinate descent from each init in GRID_INIT_VALUES; return the best result.
    Multi-restart reduces the chance of getting trapped in a sub-optimal basin
    (e.g., all-5 leading to perpetual-PM on M0 in the real-case system)."""
    best_thresh = None
    best_score = -float('inf')
    best_init = None
    all_runs = []
    for init_v in cfg.GRID_INIT_VALUES:
        log_fn(f"[Restart] coord-descent from init = all-{init_v}")
        thresh, score, _ = coordinate_descent_search(cfg, env, init_v, log_fn=log_fn)
        all_runs.append((init_v, thresh, score))
        if score > best_score:
            best_score = score
            best_thresh = thresh
            best_init = init_v
    log_fn(f"[Multi-init done] best init = all-{best_init}, thresh={best_thresh}, score={best_score:.1f}")
    return best_thresh, best_score, all_runs

# ==========================================
# 4. MAIN LOOP (5 TRIALS)
# ==========================================
if __name__ == "__main__":
    # Save the single summary file alongside this script.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    summary_file = os.path.join(script_dir, "1TH_real_case_results.txt")

    per_seed_eval_means = []
    per_seed_records = []  # (seed, best_thresh, eval_mean, eval_std)

    for TRIAL in range(1, 6):
        SEED = 42 + TRIAL - 1
        set_seed(SEED)

        print(f"\n{'='*60}")
        print(f"Starting 1TH | Trial: {TRIAL} | Seed: {SEED}")
        print(f"{'='*60}")

        cfg = Config()
        env = ProductionSystemEnv(cfg)

        # --- 1. Multi-init coordinate-descent grid search ---
        print(f"[Trial {TRIAL}] Multi-init coord-descent grid search "
              f"({len(cfg.GRID_INIT_VALUES)} restarts, max {cfg.GRID_MAX_ROUNDS} rounds, "
              f"{cfg.GRID_EPISODES} eps x {cfg.GRID_MAX_STEPS} steps per point)...")
        best_thresh, best_score, _ = multi_init_search(cfg, env)
        print(f"[Trial {TRIAL}] Best thresh={best_thresh}, grid score={best_score:.1f}")

        # --- 2. Evaluation on 100 independent runs x 2000 steps ---
        eval_rewards = evaluate_policy(env, best_thresh, cfg.EVAL_EPISODES, cfg.EVAL_MAX_STEPS)
        eval_mean = float(eval_rewards.mean())
        eval_std = float(eval_rewards.std())
        print(f"[Trial {TRIAL}] Eval ({cfg.EVAL_EPISODES} eps x {cfg.EVAL_MAX_STEPS} steps): "
              f"mean={eval_mean:.1f}, std={eval_std:.1f}")

        per_seed_eval_means.append(eval_mean)
        per_seed_records.append((SEED, best_thresh, eval_mean, eval_std))

    # Aggregate across seeds
    overall_mean = float(np.mean(per_seed_eval_means))
    overall_std = float(np.std(per_seed_eval_means, ddof=1))

    print(f"\n{'='*60}")
    print(f"FINAL 1TH RESULT (14-machine real case)")
    print(f"  Across {len(per_seed_records)} seeds, headline = per-seed eval mean "
          f"({Config.EVAL_EPISODES} eps x {Config.EVAL_MAX_STEPS} steps)")
    print(f"  Mean: {overall_mean:.2f}")
    print(f"  Std (across seeds, ddof=1): {overall_std:.2f}")
    print(f"{'='*60}")

    with open(summary_file, 'w') as f:
        f.write("1TH Benchmark Results - 14-machine real case\n")
        f.write(f"Evaluation: {Config.EVAL_EPISODES} episodes x {Config.EVAL_MAX_STEPS} steps per seed\n")
        f.write("\nPer-seed details:\n")
        f.write(f"Seed | Best Thresholds | Eval Mean | Eval Std (within-seed, {Config.EVAL_EPISODES} eps)\n")
        for seed, thresh, m, s in per_seed_records:
            f.write(f"{seed} | {thresh} | {m:.2f} | {s:.2f}\n")
        f.write("\nFinal headline (mean +- std across seeds):\n")
        f.write(f"  Mean = {overall_mean:.2f}\n")
        f.write(f"  Std  = {overall_std:.2f}\n")

    print(f"\nResults saved to {summary_file}")