import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import copy
import multiprocessing as mp
import random

# ==========================================
# 0. REPRODUCIBILITY & UTILS
# ==========================================
def set_seed(seed=42):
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
# 2. CONFIGURATION & ENV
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
    
    HIDDEN_DIM = 256
    BATCH_SIZE = 512      
    BUFFER_SIZE = 200000
    LR_ACTOR = 3e-4
    LR_CRITIC = 1e-3
    TAU = 0.005 
    ALPHA = 0.2 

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
        
        # Force Done at Max Steps
        done = (self.step_count >= self.cfg.MAX_STEPS)
        
        return self.get_state(), reward, done, {}

# ==========================================
# 3. MASAC COMPONENTS
# ==========================================
class ReplayBuffer:
    def __init__(self, state_dim, num_agents, max_size, device):
        self.state = torch.zeros(max_size, state_dim).to(device)
        self.action = torch.zeros(max_size, num_agents).to(device)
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

class Actor(nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super(Actor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 2)
        )
    def forward(self, state):
        logits = self.net(state)
        probs = F.softmax(logits, dim=-1)
        return probs

class CentralizedCritic(nn.Module):
    def __init__(self, state_dim, num_agents, hidden_dim):
        super(CentralizedCritic, self).__init__()
        input_dim = state_dim + (num_agents * 2) 
        self.q1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.q2 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, state, actions_one_hot):
        actions_flat = actions_one_hot.view(actions_one_hot.size(0), -1)
        x = torch.cat([state, actions_flat], dim=1)
        return self.q1(x), self.q2(x)

class MASACAgent:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"MASAC | Device: {self.device}")
        
        self.num_agents = cfg.NUM_MACHINES
        self.state_dim = cfg.NUM_MACHINES + cfg.NUM_BUFFERS
        
        self.actors = [Actor(self.state_dim, cfg.HIDDEN_DIM).to(self.device) for _ in range(self.num_agents)]
        self.opt_actors = [optim.Adam(a.parameters(), lr=cfg.LR_ACTOR) for a in self.actors]
        
        self.critic = CentralizedCritic(self.state_dim, self.num_agents, cfg.HIDDEN_DIM).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        self.opt_critic = optim.Adam(self.critic.parameters(), lr=cfg.LR_CRITIC)
        
        self.memory = ReplayBuffer(self.state_dim, self.num_agents, cfg.BUFFER_SIZE, self.device)
        self.alpha = self.cfg.ALPHA

    def select_action(self, state, eval=False):
        state_arr = np.array(state)
        if state_arr.ndim == 1: state_arr = state_arr[None, :]
        state_t = torch.FloatTensor(state_arr).to(self.device)
        actions = []
        with torch.no_grad():
            for actor in self.actors:
                probs = actor(state_t)
                if eval: action = torch.argmax(probs, dim=1)
                else: dist = Categorical(probs); action = dist.sample()
                actions.append(action)
        action_matrix = torch.stack(actions).t().cpu().numpy()
        if state_arr.shape[0] == 1: return action_matrix[0].tolist()
        return action_matrix

    def update(self, batch_size):
        if self.memory.size < batch_size: return
        s, a, r, ns, d = self.memory.sample(batch_size)
        
        with torch.no_grad():
            next_actions_one_hot = []
            next_log_probs = []
            for i, actor in enumerate(self.actors):
                probs = actor(ns)
                dist = Categorical(probs)
                next_action = dist.sample()
                next_log_probs.append(dist.log_prob(next_action))
                next_actions_one_hot.append(F.one_hot(next_action, num_classes=2).float())
            next_actions_one_hot = torch.stack(next_actions_one_hot, dim=1)
            sum_next_log_probs = torch.stack(next_log_probs, dim=1).sum(dim=1, keepdim=True)
            tq1, tq2 = self.critic_target(ns, next_actions_one_hot)
            y = r + self.cfg.GAMMA * (1 - d) * (torch.min(tq1, tq2) - self.alpha * sum_next_log_probs)
        
        current_actions_one_hot = F.one_hot(a.long(), num_classes=2).float()
        q1, q2 = self.critic(s, current_actions_one_hot)
        loss_c = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic.zero_grad(); loss_c.backward(); self.opt_critic.step()
        
        new_actions_list, entropy_list = [], []
        for i, actor in enumerate(self.actors):
            logits = actor.net(s)
            probs = F.softmax(logits, dim=-1)
            new_actions_list.append(F.gumbel_softmax(logits, tau=1, hard=False))
            entropy_list.append(-(probs * torch.log(probs + 1e-8)).sum(dim=1))
        
        new_actions_oh = torch.stack(new_actions_list, dim=1)
        q1_new, q2_new = self.critic(s, new_actions_oh)
        loss_a = -(torch.min(q1_new, q2_new) + self.alpha * torch.stack(entropy_list, dim=1).sum(dim=1, keepdim=True)).mean()
        
        for opt in self.opt_actors: opt.zero_grad()
        loss_a.backward()
        for opt in self.opt_actors: opt.step()
        
        for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
            pt.data.copy_(self.cfg.TAU * p.data + (1 - self.cfg.TAU) * pt.data)

# ==========================================
# 4. MAIN LOOP
# ==========================================
if __name__ == "__main__":
    SEED = 42
    set_seed(SEED)
    cfg = Config()
    
    # ----------------------------------------------------
    # Parallel Setup
    # ----------------------------------------------------
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    num_envs = min(12, mp.cpu_count()) 
    vec_env = SubprocVecEnv([lambda: ProductionSystemEnv(Config()) for _ in range(num_envs)])
    vec_env.seed_envs(SEED)
    
    agent = MASACAgent(cfg)
  
    save_dir = "C:/Users/hhu98/production_system_CBM/real_case/MA_SAC_separate_trials/trial_1"
    os.makedirs(save_dir, exist_ok=True)
    
    num_batches = cfg.TOTAL_EPISODES // num_envs 
    
    print(f"Training on {num_envs} CPUs.")
    print(f"Goal: {cfg.TOTAL_EPISODES} episodes via {num_batches} parallel batches.")
    
    # This list will hold exactly 3000 float values (one per episode)
    history_rewards = [] 
    
    # Trackers
    best_avg_reward = -float('inf')
    
    try:
        # OUTER LOOP: Batches of Episodes
        for batch_idx in range(num_batches):
            
            s = vec_env.reset()
            batch_rewards = np.zeros(num_envs)
            
            # INNER LOOP: Steps within an episode
            for t in range(cfg.MAX_STEPS):
                
                # Warmup vs Action
                if batch_idx == 0 and t < 500:
                    a = np.random.randint(0, 2, size=(num_envs, cfg.NUM_MACHINES))
                else:
                    a = agent.select_action(s)
                
                # Step (Parallel)
                ns, r, d, _ = vec_env.step(a)
                
                batch_rewards += r
                
                # Add to buffer
                for i in range(num_envs):
                    agent.memory.add(s[i], a[i], r[i], ns[i], d[i])
                
                s = ns
                
                # Update Network
                if agent.memory.size > cfg.BATCH_SIZE:
                    agent.update(cfg.BATCH_SIZE)
            
            # --- CRITICAL CHANGE FOR YOUR BENCHMARKING ---
            # Append all individual rewards so you have a flat list of length 'TOTAL_EPISODES'
            history_rewards.extend(batch_rewards)
            
            # Calculate mean just for logging/saving best model
            avg_batch_reward = np.mean(batch_rewards)
            episodes_done = (batch_idx + 1) * num_envs
            print(f"Batch {batch_idx+1}/{num_batches} | Episodes: {episodes_done} | Avg Reward: {avg_batch_reward:.1f}")
            
            # Save Best Model if this batch average is the best seen so far
            if avg_batch_reward > best_avg_reward:
                best_avg_reward = avg_batch_reward
                print(f"   >>> New Best Reward: {best_avg_reward:.2f} | Saving Best Model...")
                for i, actor in enumerate(agent.actors):
                    torch.save(actor.state_dict(), os.path.join(save_dir, f"best_actor_{i}.pth"))
                torch.save(agent.critic.state_dict(), os.path.join(save_dir, "best_centralized_critic.pth"))

    except KeyboardInterrupt:
        print("Training interrupted.")

    for i, actor in enumerate(agent.actors):
        torch.save(actor.state_dict(), os.path.join(save_dir, f"last_actor_{i}.pth"))
    torch.save(agent.critic.state_dict(), os.path.join(save_dir, "last_centralized_critic.pth"))
        
    # ==========================================
    # FINAL EVALUATION (USING BEST MODEL)
    # ==========================================
    print("\n" + "="*40)
    print("TRAINING FINISHED. STARTING EVALUATION WITH BEST MODEL.")
    print("="*40)
    
    # Load Best Weights
    try:
        print("Loading best model weights...")
        for i, actor in enumerate(agent.actors):
            actor.load_state_dict(torch.load(os.path.join(save_dir, f"best_actor_{i}.pth")))
        print("Loaded successfully.")
    except FileNotFoundError:
        print("No best model file found. Using current weights.")

    # Evaluate
    print(f"Evaluating for 1 batch ({num_envs} episodes)...")
    eval_rewards = np.zeros(num_envs)
    s = vec_env.reset()
    
    for t in range(cfg.MAX_STEPS):
        a = agent.select_action(s, eval=True)
        s, r, d, _ = vec_env.step(a)
        eval_rewards += r
    
    final_avg_score = np.mean(eval_rewards)
    print(f"\nFinal Best Model Performance (Avg of {num_envs} episodes): {final_avg_score:.2f}")

    # Close Envs
    vec_env.close()
        
    # SAVE RAW DATA FOR EXTERNAL PLOTTING
    # This file will contain a 1D numpy array of size (3000,)
    np.save(os.path.join(save_dir, "training_history.npy"), np.array(history_rewards))
    print(f"Raw episode rewards saved to {os.path.join(save_dir, 'training_history.npy')}")
    print("Done.")