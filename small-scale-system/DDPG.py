import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import copy
import matplotlib.pyplot as plt
import random

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"DDPG Benchmark | Using device: {device}")

# ==========================================
# 1. CONFIGURATION (Matches PPO exactly)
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
    
    # Specific Costs (Indices 0, 1, 2 correspond to M1, M2, M3)
    # Note: Operation costs are state-dependent (0-indexed for states 1..5)
    OP_COSTS = [
        [5, 10, 15, 20, 25], # M1
        [5, 10, 15, 20, 25], # M2
        [5, 10, 15, 20, 25]  # M3
    ]
    PM_COSTS = [40.0, 40.0, 50.0]
    CM_COSTS = [60.0, 60.0, 80.0]
    
    # --- Probabilities ---
    # 5x5 Matrix
    DEGRADATION_MATRIX = [
        [0.7, 0.2, 0.1, 0.0, 0.0], # State 1
        [0.0, 0.6, 0.4, 0.0, 0.0], # State 2
        [0.0, 0.0, 0.5, 0.5, 0.0], # State 3
        [0.0, 0.0, 0.0, 0.4, 0.6], # State 4
        [0.0, 0.0, 0.0, 0.0, 1.0]  # State 5 (Failure)
    ]
    
    PM_RATE = 0.6
    CM_RATE = 0.3

    # Training Settings
    TOTAL_EPISODES = 3000 
    MAX_STEPS = 500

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
    
    def step(self, actions):
        # actions: Array of floats (size N)
        reward = 0
        
        # 1. Decision Phase (Continuous Thresholding)
        for i, m in enumerate(self.machines):
            if m['state'] == self.cfg.L and m['status'] == 'OP': 
                m['status'] = 'CM'
            elif m['status'] == 'OP':
                # Interpretation: If action > 0, perform PM
                if actions[i] > 0.0: 
                    m['status'] = 'PM'
        
        # 2. Maintenance & Availability
        avail = [False] * self.cfg.NUM_MACHINES
        for i, m in enumerate(self.machines):
            if m['status'] != 'OP':
                if m['status'] == 'PM': 
                    reward -= self.cfg.PM_COSTS[i]
                    rate = self.cfg.PM_RATE
                else: 
                    reward -= self.cfg.CM_COSTS[i]
                    rate = self.cfg.CM_RATE
                
                if np.random.rand() < rate: 
                    m['state'] = 1
                    m['status'] = 'OP'
            else:
                avail[i] = True

        # 3. Identify Active Machines
        active = []
        for m_conf in self.cfg.MACHINE_TOPOLOGY:
            mid = m_conf['id']
            if not avail[mid]: continue
            
            if m_conf['output'] is not None and self.buffers[m_conf['output']] >= self.cfg.BUFFER_CAPACITY: 
                continue
            
            starved = False
            for iid in m_conf['inputs']:
                if self.buffers[iid] <= 0: starved = True; break
            if starved: continue
            
            active.append(m_conf)

        # 4. Execute Active Machines
        for m_conf in active:
            mid = m_conf['id']
            m = self.machines[mid]

            # A. Deduct Operation Cost
            reward -= self.cfg.OP_COSTS[mid][m['state']-1]

            # B. Trigger Degradation (FIXED)
            probs = self.cfg.DEGRADATION_MATRIX[m['state']-1]
            m['state'] = np.random.choice(len(probs), p=probs) + 1

            # C. Update Buffers & Revenue
            for iid in m_conf['inputs']: self.buffers[iid] -= 1
            if m_conf['output'] is not None: self.buffers[m_conf['output']] += 1
            else: reward += self.cfg.REVENUE_PER_UNIT

        return self.get_state(), reward, False, {}

# ==========================================
# 3. BINARY ACTION WRAPPER
# ==========================================
class BinaryActionWrapper:
    def __init__(self, env):
        self.env = env
        self.cfg = env.cfg
        self.state_dim = self.cfg.NUM_MACHINES + self.cfg.NUM_BUFFERS
        self.action_dim = self.cfg.NUM_MACHINES

    def reset(self):
        return self.env.reset()

    def step(self, continuous_actions):
        # Direct Thresholding at 0.0
        binary_actions = (continuous_actions > 0).astype(int)
        return self.env.step(binary_actions)

class ReplayBuffer:
    def __init__(self, state_dim, action_dim, max_size=100000):
        self.ptr = 0
        self.size = 0
        self.max_size = max_size
        self.state = np.zeros((max_size, state_dim))
        self.action = np.zeros((max_size, action_dim))
        self.reward = np.zeros((max_size, 1))
        self.next_state = np.zeros((max_size, state_dim))
        self.done = np.zeros((max_size, 1))
        
    def add(self, s, a, r, ns, d):
        self.state[self.ptr] = s
        self.action[self.ptr] = a
        self.reward[self.ptr] = r
        self.next_state[self.ptr] = ns
        self.done[self.ptr] = d
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        
    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.state[ind]).to(device),
            torch.FloatTensor(self.action[ind]).to(device),
            torch.FloatTensor(self.reward[ind]).to(device),
            torch.FloatTensor(self.next_state[ind]).to(device),
            torch.FloatTensor(self.done[ind]).to(device)
        )

# ==========================================
# 4. DDPG AGENT
# ==========================================
class DDPGAgent:
    def __init__(self, state_dim, action_dim):
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, action_dim), nn.Tanh() 
        ).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        
        self.critic = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        ).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        
        self.opt_actor = optim.Adam(self.actor.parameters(), lr=1e-4)
        self.opt_critic = optim.Adam(self.critic.parameters(), lr=1e-3)
        self.gamma = 0.95
        self.tau = 0.005

    def select_action(self, state, noise=0.0):
        state = torch.FloatTensor(state).to(device)
        with torch.no_grad():
            action = self.actor(state).cpu().numpy()
        if noise > 0:
            action += np.random.normal(0, noise, size=action.shape)
        return np.clip(action, -1, 1)

    def update(self, buffer, batch_size=100):
        s, a, r, ns, d = buffer.sample(batch_size)
        
        with torch.no_grad():
            target_a = self.actor_target(ns)
            target_q = self.critic_target(torch.cat([ns, target_a], 1))
            y = r + self.gamma * (1 - d) * target_q
        
        q = self.critic(torch.cat([s, a], 1))
        critic_loss = F.mse_loss(q, y)
        self.opt_critic.zero_grad(); critic_loss.backward(); self.opt_critic.step()
        
        actor_loss = -self.critic(torch.cat([s, self.actor(s)], 1)).mean()
        self.opt_actor.zero_grad(); actor_loss.backward(); self.opt_actor.step()
        
        for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
            pt.data.copy_(self.tau * p.data + (1-self.tau) * pt.data)
        for p, pt in zip(self.actor.parameters(), self.actor_target.parameters()):
            pt.data.copy_(self.tau * p.data + (1-self.tau) * pt.data)

    # --- ADDED: Save/Load Methods for Best Model ---
    def save_model(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic_target': self.critic_target.state_dict()
        }, path)

    def load_model(self, path):
        if not os.path.exists(path):
            print(f"Warning: Model path {path} not found.")
            return
        checkpoint = torch.load(path, map_location=device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])

# ==========================================
# 5. MAIN EXECUTION (DDPG) WITH 5 TRIALS
# ==========================================
if __name__ == "__main__":
    print(f"\n{'='*40}")
    print(f"STARTING BENCHMARK: DDPG (5 TRIALS)")
    print(f"{'='*40}")

    seeds = [42, 43, 44, 45, 46]
    # --- AUTO-PATH DETECTION ---
    # Get the directory where this script is located
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(current_script_dir, "ddpg_results")
    
    print(f"Results will be saved to: {save_dir}")
    os.makedirs(save_dir, exist_ok=True)
    
    # Store all 500 eval runs here (5 trials * 100 runs)
    all_eval_rewards = []
    
    for trial_idx, seed in enumerate(seeds):
        print(f"\n--- Starting Trial {trial_idx + 1}/5 (Seed: {seed}) ---")
        
        # 1. Set Seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        # 2. Init Environment & Agent
        cfg = Config() 
        raw_env = ProductionSystemEnv(cfg)
        env = BinaryActionWrapper(raw_env)
        
        state_dim = env.state_dim
        action_dim = env.action_dim
        
        agent = DDPGAgent(state_dim, action_dim)
        buffer = ReplayBuffer(state_dim, action_dim)
        
        history = []
        
        # --- ADDED: Best Model Tracking ---
        best_avg_reward = -float('inf')
        best_model_path = os.path.join(save_dir, f"best_model_seed_{seed}.pth")
        
        # 3. Train
        for ep in range(cfg.TOTAL_EPISODES):
            s = env.reset()
            ep_r = 0
            
            for t in range(cfg.MAX_STEPS):
                if ep < 50: # Warmup
                    a = np.random.uniform(-1, 1, action_dim)
                else:
                    a = agent.select_action(s, noise=0.2)
                
                ns, r, d, _ = env.step(a)
                buffer.add(s, a, r, ns, d)
                s = ns
                ep_r += r
                
                if buffer.size > 200:
                    agent.update(buffer)
            
            history.append(ep_r)
            
            # Check for best model every 100 episodes
            if (ep+1) % 100 == 0:
                avg = np.mean(history[-100:])
                print(f"[Seed {seed}] Episode {ep+1} | Avg Reward: {avg:.1f}")
                
                # --- ADDED: Save Best Model ---
                if avg > best_avg_reward:
                    best_avg_reward = avg
                    agent.save_model(best_model_path)
                    print(f"   >>> New Best Model Saved (Avg: {avg:.1f})")
        
        # Save individual trial history
        np.save(os.path.join(save_dir, f"training_history_seed_{seed}.npy"), np.array(history))
        
        # 4. Evaluation - LOAD BEST MODEL
        print(f"Evaluating DDPG (Seed {seed}, Best Avg: {best_avg_reward:.1f})...")
        agent.load_model(best_model_path)
        
        current_eval_rews = []
        for _ in range(100):
            s = env.reset()
            er = 0
            for _ in range(cfg.MAX_STEPS):
                a = agent.select_action(s, noise=0.0)
                s, r, _, _ = env.step(a)
                er += r
            current_eval_rews.append(er)
        
        print(f"Trial {trial_idx+1} Mean (Best Model): {np.mean(current_eval_rews):.2f}")
        all_eval_rewards.extend(current_eval_rews)
        
        # Clear Memory
        del agent
        del buffer
        torch.cuda.empty_cache()

    # ==========================================
    # 6. FINAL RESULTS AGGREGATION
    # ==========================================
    final_mean = np.mean(all_eval_rewards)
    final_std = np.std(all_eval_rewards)
    
    print(f"\n{'='*40}")
    print(f"FINAL AGGREGATED RESULTS (5 Trials, 500 Runs using Best Models)")
    print(f"Mean Reward: {final_mean:.4f}")
    print(f"Std Reward:  {final_std:.4f}")
    print(f"{'='*40}")
    
    # Save statistics to text file
    with open(os.path.join(save_dir, "ddpg_final_results.txt"), "w") as f:
        f.write(f"Method: DDPG - Best Model Eval\n")
        f.write(f"Trials: {len(seeds)}\n")
        f.write(f"Total Eval Runs: {len(all_eval_rewards)}\n")
        f.write(f"Mean Reward: {final_mean:.4f}\n")
        f.write(f"Std Reward: {final_std:.4f}\n")
        f.write(f"Raw Eval Rewards: {all_eval_rewards}\n")
        
    print(f"Results saved to {save_dir}")