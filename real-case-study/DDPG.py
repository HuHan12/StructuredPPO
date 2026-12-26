import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import copy
import multiprocessing as mp
import random
import argparse
import time

# ==========================================
# 0. REPRODUCIBILITY & UTILS
# ==========================================
def set_seed(seed=43):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

# ==========================================
# 1. PARALLEL ENVIRONMENT WRAPPERS
# ==========================================
def worker(remote, parent_remote, env_fn_wrapper):
    parent_remote.close()
    env = env_fn_wrapper.x() 
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == 'step':
                ns, r, d, info = env.step(data)
                if d: ns = env.reset() 
                remote.send((ns, r, d, info))
            elif cmd == 'reset':
                ns = env.reset()
                remote.send(ns)
            elif cmd == 'close':
                remote.close()
                break
            elif cmd == 'seed':
                env_seed = data
                np.random.seed(env_seed)
                random.seed(env_seed)
                remote.send(True)
    except KeyboardInterrupt:
        remote.close()

class CloudpickleWrapper(object):
    def __init__(self, x): self.x = x
    def __getstate__(self): import cloudpickle; return cloudpickle.dumps(self.x)
    def __setstate__(self, ob): import pickle; self.x = pickle.loads(ob)

class SubprocVecEnv:
    def __init__(self, env_fns):
        self.closed = False
        self.num_envs = len(env_fns)
        self.remotes, self.work_remotes = zip(*[mp.Pipe() for _ in range(self.num_envs)])
        self.ps = [mp.Process(target=worker, args=(work_remote, remote, CloudpickleWrapper(env_fn)))
                   for (work_remote, remote, env_fn) in zip(self.work_remotes, self.remotes, env_fns)]
        for p in self.ps: p.daemon = True; p.start()
        for remote in self.work_remotes: remote.close()

    def step_async(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(('step', action))

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        obs, rews, dones, infos = zip(*results)
        return np.stack(obs), np.stack(rews), np.stack(dones), infos

    def step(self, actions):
        self.step_async(actions)
        return self.step_wait()

    def reset(self):
        for remote in self.remotes: remote.send(('reset', None))
        return np.stack([remote.recv() for remote in self.remotes])
    
    def seed_envs(self, base_seed):
        for i, remote in enumerate(self.remotes):
            remote.send(('seed', base_seed + i))
            remote.recv()

    def close(self):
        if self.closed: return
        for remote in self.remotes: remote.send(('close', None))
        for p in self.ps: p.join()
        self.closed = True

# ==========================================
# 2. CONFIGURATION 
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
    
    TOTAL_EPISODES = 3000 
    MAX_STEPS = 2000
    
    # DDPG Hyperparams
    HIDDEN_DIM = 256
    BUFFER_SIZE = 200000
    BATCH_SIZE = 256
    LR_ACTOR = 1e-4
    LR_CRITIC = 1e-3
    TAU = 0.005 

class ProductionSystemEnv:
    def __init__(self, cfg):
        self.cfg = cfg
        self.machines = [{'state':1, 'status':'OP'} for _ in range(cfg.NUM_MACHINES)]
        self.buffers = [0] * cfg.NUM_BUFFERS
        self.step_count = 0
        
    def reset(self):
        self.machines = [{'state':1, 'status':'OP'} for _ in range(self.cfg.NUM_MACHINES)]
        self.buffers = [0] * self.cfg.NUM_BUFFERS
        self.step_count = 0
        return self.get_state()
    
    def get_state(self):
        s = [m['state'] if m['status']=='OP' else self.cfg.L+1 for m in self.machines]
        b = self.buffers
        return np.array(s + b, dtype=np.float32)
    
    def step(self, binary_actions):
        self.step_count += 1
        reward = 0
        
        # 1. Decision
        for i, m in enumerate(self.machines):
            if m['state'] == self.cfg.L and m['status'] == 'OP':
                m['status'] = 'CM'
            elif m['status'] == 'OP':
                if binary_actions[i] == 1: m['status'] = 'PM'
        
        # 2. Maintenance
        avail = [False] * self.cfg.NUM_MACHINES
        for i, m in enumerate(self.machines):
            if m['status'] != 'OP':
                if m['status'] == 'PM':
                    reward -= self.cfg.PM_COSTS[i]
                    rate = self.cfg.PM_RATES[i]
                else:
                    reward -= self.cfg.CM_COSTS[i]
                    rate = self.cfg.CM_RATES[i]
                if np.random.rand() < rate: m['state'] = 1; m['status'] = 'OP'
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
                if self.buffers[iid] <= 0: starved = True; break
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
        
        done = (self.step_count >= self.cfg.MAX_STEPS)
        return self.get_state(), reward, done, {}

# ==========================================
# 3. COMPONENTS
# ==========================================
class ReplayBuffer:
    def __init__(self, state_dim, action_dim, max_size, device):
        self.state = torch.zeros(max_size, state_dim).to(device)
        self.action = torch.zeros(max_size, action_dim).to(device)
        self.reward = torch.zeros(max_size, 1).to(device)
        self.next_state = torch.zeros(max_size, state_dim).to(device)
        self.done = torch.zeros(max_size, 1).to(device)
        self.ptr = 0
        self.size = 0
        self.max_size = max_size
        self.device = device

    def add(self, s, a, r, ns, d):
        self.state[self.ptr] = torch.FloatTensor(s).to(self.device)
        self.action[self.ptr] = torch.FloatTensor(a).to(self.device)
        self.reward[self.ptr] = torch.FloatTensor([r]).to(self.device)
        self.next_state[self.ptr] = torch.FloatTensor(ns).to(self.device)
        self.done[self.ptr] = torch.FloatTensor([d]).to(self.device)
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        return (self.state[ind], self.action[ind], self.reward[ind], self.next_state[ind], self.done[ind])

class DDPGAgent:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"DDPG | Device: {self.device}")
        
        self.state_dim = cfg.NUM_MACHINES + cfg.NUM_BUFFERS
        self.action_dim = cfg.NUM_MACHINES
        
        # Actor
        self.actor = nn.Sequential(
            nn.Linear(self.state_dim, cfg.HIDDEN_DIM), nn.ReLU(),
            nn.Linear(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM), nn.ReLU(),
            nn.Linear(cfg.HIDDEN_DIM, self.action_dim), nn.Tanh()
        ).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)
        
        # Critic
        self.critic = nn.Sequential(
            nn.Linear(self.state_dim + self.action_dim, cfg.HIDDEN_DIM), nn.ReLU(),
            nn.Linear(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM), nn.ReLU(),
            nn.Linear(cfg.HIDDEN_DIM, 1)
        ).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        
        self.opt_actor = optim.Adam(self.actor.parameters(), lr=cfg.LR_ACTOR)
        self.opt_critic = optim.Adam(self.critic.parameters(), lr=cfg.LR_CRITIC)
        
        self.memory = ReplayBuffer(self.state_dim, self.action_dim, cfg.BUFFER_SIZE, self.device)
    
    def select_action(self, state, noise=0.0):
        state_arr = np.array(state)
        if state_arr.ndim == 1: state_arr = state_arr[None, :]
        
        state_t = torch.FloatTensor(state_arr).to(self.device)
        with torch.no_grad():
            action = self.actor(state_t).cpu().numpy()
            
        if noise > 0:
            action += np.random.normal(0, noise, size=action.shape)
            
        action = np.clip(action, -1, 1)
        
        if state_arr.shape[0] == 1: return action[0]
        return action

    def update(self, batch_size):
        if self.memory.size < batch_size: return
        s, a, r, ns, d = self.memory.sample(batch_size)
        
        # Critic Update
        with torch.no_grad():
            target_a = self.actor_target(ns)
            target_q = self.critic_target(torch.cat([ns, target_a], 1))
            y = r + self.cfg.GAMMA * (1 - d) * target_q
        
        q = self.critic(torch.cat([s, a], 1))
        critic_loss = F.mse_loss(q, y)
        self.opt_critic.zero_grad(); critic_loss.backward(); self.opt_critic.step()
        
        # Actor Update
        actor_loss = -self.critic(torch.cat([s, self.actor(s)], 1)).mean()
        self.opt_actor.zero_grad(); actor_loss.backward(); self.opt_actor.step()
        
        # Soft Update
        for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
            pt.data.copy_(self.cfg.TAU * p.data + (1 - self.cfg.TAU) * pt.data)
        for p, pt in zip(self.actor.parameters(), self.actor_target.parameters()):
            pt.data.copy_(self.cfg.TAU * p.data + (1 - self.cfg.TAU) * pt.data)

# ==========================================
# 4. MAIN LOOP (ACCELERATED)
# ==========================================
if __name__ == "__main__":
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    script_dir = os.path.dirname(os.path.abspath(__file__))

    class BinaryWrapper:
        def __init__(self, env): self.env = env
        def reset(self): return self.env.reset()
        def step(self, action):
            binary = (action > 0).astype(int)
            return self.env.step(binary)

    for TRIAL in range(2, 6):
        SEED = 42 + (TRIAL - 1)
        set_seed(SEED)
        cfg = Config()

        print(f"\n{'='*60}")
        print(f"Starting DDPG | Trial: {TRIAL} | Seed: {SEED}")
        print(f"{'='*60}")

        num_envs = min(12, mp.cpu_count())
        vec_env = SubprocVecEnv([lambda: BinaryWrapper(ProductionSystemEnv(Config())) for _ in range(num_envs)])
        vec_env.seed_envs(SEED)

        agent = DDPGAgent(cfg)
        save_dir = os.path.join(script_dir, f"results_ddpg_trial_{TRIAL}")
        os.makedirs(save_dir, exist_ok=True)
    
        num_batches = cfg.TOTAL_EPISODES // num_envs 
        
        print(f"Training on {num_envs} CPUs.")
        print(f"Using seed = {SEED}")
        print(f"Goal: {cfg.TOTAL_EPISODES} episodes via {num_batches} parallel batches.")
        
        history_rewards = []
        best_avg_reward = -float('inf')
        best_ep_reward = -float('inf')
        
        start_time = time.time()
        next_print_threshold = 100
        total_episodes_done = 0
        
        try:
            for batch_idx in range(num_batches):
                s = vec_env.reset()
                batch_rewards = np.zeros(num_envs)
                
                # -------------------------------------------------------
                # PHASE 1: DATA COLLECTION (Pure CPU Speed)
                # -------------------------------------------------------
                for t in range(cfg.MAX_STEPS):
                    # Warmup or Action Selection
                    if batch_idx == 0 and t < 500:
                        a = np.random.uniform(-1, 1, (num_envs, agent.action_dim))
                    else:
                        a = agent.select_action(s, noise=0.2)
                    
                    ns, r, d, _ = vec_env.step(a)
                    batch_rewards += r
                    
                    # Add to memory
                    for i in range(num_envs):
                        agent.memory.add(s[i], a[i], r[i], ns[i], d[i])
                    
                    s = ns

                # -------------------------------------------------------
                # PHASE 2: TRAINING (Pure GPU Speed)
                # -------------------------------------------------------
                if agent.memory.size > cfg.BATCH_SIZE:
                    # Update as many times as steps taken to maintain ratio
                    n_updates = cfg.MAX_STEPS 
                    
                    # Use print end='\r' to avoid spamming console during updates
                    # print(f"  > Updating agent {n_updates} times...", end="\r")
                    for _ in range(n_updates):
                        agent.update(cfg.BATCH_SIZE)
                    # print(f"  > Updated agent {n_updates} times.      ")

                # -------------------------------------------------------
                # LOGGING
                # -------------------------------------------------------
                history_rewards.extend(batch_rewards)
                total_episodes_done += num_envs
                
                ep_r = np.mean(batch_rewards)
                avg_r = np.mean(history_rewards[-50:]) if len(history_rewards) >= 50 else np.mean(history_rewards)
                
                # Best Single Episode
                current_max = np.max(batch_rewards)
                if current_max > best_ep_reward:
                    best_ep_reward = current_max
                
                # Best Avg & Save
                if avg_r > best_avg_reward and total_episodes_done >= 50:
                    best_avg_reward = avg_r
                    torch.save(agent.actor.state_dict(), os.path.join(save_dir, "best_actor.pth"))
                    torch.save(agent.critic.state_dict(), os.path.join(save_dir, "best_critic.pth"))
                
                # Print
                if total_episodes_done >= next_print_threshold:
                    elapsed = time.time() - start_time
                    print(f"Ep {total_episodes_done} | Reward: {ep_r:.1f} | Avg: {avg_r:.1f} | Best Avg: {best_avg_reward:.1f} | Best ep: {best_ep_reward:.1f} | Time: {elapsed:.0f}s")
                    next_print_threshold += 100

        except KeyboardInterrupt:
            print("Training interrupted.")

        torch.save(agent.actor.state_dict(), os.path.join(save_dir, "last_actor.pth"))
        torch.save(agent.critic.state_dict(), os.path.join(save_dir, "last_critic.pth"))
        # ==========================================
        # FINAL EVALUATION (UNDISCOUNTED)
        # ==========================================
        print("\n" + "="*40)
        print("TRAINING FINISHED. STARTING UNDISCOUNTED EVALUATION.")
        print("="*40)
        
        try:
            agent.actor.load_state_dict(torch.load(os.path.join(save_dir, "best_actor.pth")))
            print("Loaded best model weights.")
        except FileNotFoundError:
            print("No best model found. Using current weights.")
            
        print(f"Evaluating for 1 batch ({num_envs} episodes) - UNDISCOUNTED...")
        
        eval_rewards = np.zeros(num_envs)
        s = vec_env.reset()
        
        # Note: No 'discounts' array here because we want raw sums
        
        for t in range(cfg.MAX_STEPS):
            # No noise for eval
            a = agent.select_action(s, noise=0.0)
            s, r, d, _ = vec_env.step(a)
            
            # Accumulate RAW reward (No gamma multiplication)
            eval_rewards += r
            
        final_mean = np.mean(eval_rewards)
        final_std = np.std(eval_rewards)
        print(f"\nFinal Undiscounted Mean Reward: {final_mean:.2f} +/- {final_std:.2f}")

        # ==========================================
        # SAVE RESULTS TO TXT
        # ==========================================
        result_file_path = os.path.join(save_dir, "final_performance.txt")
        
        with open(result_file_path, "w") as f:
            f.write("DDPG Undiscounted Evaluation\n")
            f.write("============================\n")
            f.write(f"Undiscounted Mean: {final_mean}\n")
            f.write(f"Undiscounted Std: {final_std}\n")
            f.write(f"Episodes evaluated: {num_envs}\n")
            f.write(f"Steps per episode: {cfg.MAX_STEPS}\n")
            f.write("\nRaw episode data:\n")
            f.write(str(eval_rewards.tolist()))

        print(f"Evaluation results saved to: {result_file_path}")
        
        # Close Envs
        vec_env.close()
        
        # SAVE RAW DATA FOR EXTERNAL PLOTTING
        np.save(os.path.join(save_dir, "training_history.npy"), np.array(history_rewards))
        print(f"Raw episode rewards saved to {os.path.join(save_dir, 'training_history.npy')}")
        print(f"Trial {TRIAL} Done.")

    print(f"\n{'='*60}")
    print("All 5 trials completed!")
    print(f"{'='*60}")