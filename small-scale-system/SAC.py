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

# ==========================================
# 1. CONFIGURATION
# ==========================================
class Config:
    # --- System Dimensions ---
    NUM_MACHINES = 3
    NUM_BUFFERS = 2
    BUFFER_CAPACITY = 5
    
    # --- Topology ---
    MACHINE_TOPOLOGY = [
        {'id': 0, 'inputs': [],         'output': 0},    
        {'id': 1, 'inputs': [],         'output': 1},    
        {'id': 2, 'inputs': [0, 1],     'output': None}  
    ]

    # --- States ---
    L = 5 
    
    # --- Financials ---
    REVENUE_PER_UNIT = 50.0
    GAMMA = 0.95
    
    OP_COSTS = [
        [5, 10, 15, 20, 25], 
        [5, 10, 15, 20, 25], 
        [5, 10, 15, 20, 25]  
    ]
    PM_COSTS = [40.0, 40.0, 50.0]
    CM_COSTS = [60.0, 60.0, 80.0]
    
    # --- Probabilities ---
    DEGRADATION_MATRIX = [
        [0.7, 0.2, 0.1, 0.0, 0.0], 
        [0.0, 0.6, 0.4, 0.0, 0.0], 
        [0.0, 0.0, 0.5, 0.5, 0.0], 
        [0.0, 0.0, 0.0, 0.4, 0.6], 
        [0.0, 0.0, 0.0, 0.0, 1.0]  
    ]
    
    PM_RATE = 0.6
    CM_RATE = 0.3

    # Training Settings
    TOTAL_EPISODES = 3000
    MAX_STEPS = 500
    BATCH_SIZE = 256  # Increased for stability
    BUFFER_SIZE = 100000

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

            # B. Trigger Degradation
            probs = self.cfg.DEGRADATION_MATRIX[m['state']-1]
            m['state'] = np.random.choice(len(probs), p=probs) + 1

            # C. Update Buffers & Revenue
            for iid in m_conf['inputs']: self.buffers[iid] -= 1
            if m_conf['output'] is not None: self.buffers[m_conf['output']] += 1
            else: reward += self.cfg.REVENUE_PER_UNIT

        return self.get_state(), reward, False, {}

# ==========================================
# 3. WRAPPER & BUFFER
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
    def __init__(self, state_dim, action_dim, max_size):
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
# 4. SAC AGENT
# ==========================================
class SACAgent:
    def __init__(self, state_dim, action_dim):
        self.alpha = 0.2
        # Networks
        self.actor_fc = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(), 
            nn.Linear(256, 256), nn.ReLU()
        ).to(device)
        
        self.mean_layer = nn.Linear(256, action_dim).to(device)
        self.log_std_layer = nn.Linear(256, action_dim).to(device)
        
        # Twin Critics
        self.critic1 = nn.Sequential(
            nn.Linear(state_dim+action_dim, 256), nn.ReLU(), 
            nn.Linear(256, 256), nn.ReLU(), 
            nn.Linear(256, 1)
        ).to(device)
        self.critic2 = nn.Sequential(
            nn.Linear(state_dim+action_dim, 256), nn.ReLU(), 
            nn.Linear(256, 256), nn.ReLU(), 
            nn.Linear(256, 1)
        ).to(device)
        
        self.critic1_t = copy.deepcopy(self.critic1)
        self.critic2_t = copy.deepcopy(self.critic2)
        
        self.opt_actor = optim.Adam(
            list(self.actor_fc.parameters()) + 
            list(self.mean_layer.parameters()) + 
            list(self.log_std_layer.parameters()), lr=3e-4)
        
        self.opt_critic = optim.Adam(
            list(self.critic1.parameters()) + 
            list(self.critic2.parameters()), lr=1e-3)
        
        self.gamma = 0.95
        self.tau = 0.005

    def get_action_prob(self, state):
        x = self.actor_fc(state)
        mean = self.mean_layer(x)
        log_std = torch.clamp(self.log_std_layer(x), -20, 2)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        z = dist.rsample()
        action = torch.tanh(z)
        
        # Tanh correction for Log Prob
        log_prob = dist.log_prob(z) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob

    def select_action(self, state, eval=False):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            if eval:
                x = self.actor_fc(state)
                action = torch.tanh(self.mean_layer(x))
            else:
                action, _ = self.get_action_prob(state)
        return action.squeeze(0).cpu().numpy()

    def update(self, buffer, batch_size):
        if buffer.size < batch_size: return
        
        s, a, r, ns, d = buffer.sample(batch_size)
        
        with torch.no_grad():
            next_a, next_log_prob = self.get_action_prob(ns)
            target_q1 = self.critic1_t(torch.cat([ns, next_a], 1))
            target_q2 = self.critic2_t(torch.cat([ns, next_a], 1))
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_prob
            y = r + self.gamma * (1 - d) * target_q
        
        q1 = self.critic1(torch.cat([s, a], 1))
        q2 = self.critic2(torch.cat([s, a], 1))
        loss_c = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        
        self.opt_critic.zero_grad()
        loss_c.backward()
        self.opt_critic.step()
        
        new_a, log_prob = self.get_action_prob(s)
        q1_new = self.critic1(torch.cat([s, new_a], 1))
        q2_new = self.critic2(torch.cat([s, new_a], 1))
        loss_a = (self.alpha * log_prob - torch.min(q1_new, q2_new)).mean()
        
        self.opt_actor.zero_grad()
        loss_a.backward()
        self.opt_actor.step()
        
        for p, pt in zip(self.critic1.parameters(), self.critic1_t.parameters()):
            pt.data.copy_(self.tau * p.data + (1-self.tau) * pt.data)
        for p, pt in zip(self.critic2.parameters(), self.critic2_t.parameters()):
            pt.data.copy_(self.tau * p.data + (1-self.tau) * pt.data)

    # --- ADDED: Save/Load Methods for Best Model ---
    def save_model(self, path):
        # Save all network components
        checkpoint = {
            'actor_fc': self.actor_fc.state_dict(),
            'mean_layer': self.mean_layer.state_dict(),
            'log_std_layer': self.log_std_layer.state_dict(),
            'critic1': self.critic1.state_dict(),
            'critic2': self.critic2.state_dict(),
            'critic1_t': self.critic1_t.state_dict(),
            'critic2_t': self.critic2_t.state_dict()
        }
        torch.save(checkpoint, path)

    def load_model(self, path):
        if not os.path.exists(path):
            print(f"Warning: Model path {path} not found.")
            return
        
        checkpoint = torch.load(path, map_location=device)
        self.actor_fc.load_state_dict(checkpoint['actor_fc'])
        self.mean_layer.load_state_dict(checkpoint['mean_layer'])
        self.log_std_layer.load_state_dict(checkpoint['log_std_layer'])
        self.critic1.load_state_dict(checkpoint['critic1'])
        self.critic2.load_state_dict(checkpoint['critic2'])
        self.critic1_t.load_state_dict(checkpoint['critic1_t'])
        self.critic2_t.load_state_dict(checkpoint['critic2_t'])

# ==========================================
# 5. MAIN EXECUTION (5 TRIALS)
# ==========================================
if __name__ == "__main__":
    print(f"\n{'='*40}")
    print(f"STARTING BENCHMARK: SINGLE-AGENT SAC (5 TRIALS)")
    print(f"{'='*40}")

    seeds = [42, 43, 44, 45, 46]
    
    # Auto-detect path
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(current_script_dir, "sac_results")
    print(f"Results will be saved to: {save_dir}")
    os.makedirs(save_dir, exist_ok=True)
    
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

        # 2. Init
        cfg = Config() 
        raw_env = ProductionSystemEnv(cfg)
        env = BinaryActionWrapper(raw_env)
        
        state_dim = env.state_dim
        action_dim = env.action_dim
        
        agent = SACAgent(state_dim, action_dim)
        buffer = ReplayBuffer(state_dim, action_dim, cfg.BUFFER_SIZE)
        
        history = []

        # --- ADDED: Best Model Tracking ---
        best_avg_reward = -float('inf')
        best_model_path = os.path.join(save_dir, f"best_sac_model_seed_{seed}.pth")
        
        # 3. Train 
        for ep in range(cfg.TOTAL_EPISODES):
            s = env.reset()
            ep_r = 0
            
            for t in range(cfg.MAX_STEPS):
                # Warmup
                if ep < 20:
                    a = np.random.uniform(-1, 1, action_dim)
                else:
                    a = agent.select_action(s)
                
                ns, r, d, _ = env.step(a)
                buffer.add(s, a, r, ns, d)
                s = ns
                ep_r += r
                
                # Update
                if buffer.size > cfg.BATCH_SIZE:
                    agent.update(buffer, cfg.BATCH_SIZE)
            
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
        
        # 4. Evaluation
        print(f"Evaluating SAC (Seed {seed}, Best Avg: {best_avg_reward:.1f})...")
        agent.load_model(best_model_path) # Load best model
        
        current_eval_rews = []
        for _ in range(100):
            s = env.reset()
            er = 0
            for _ in range(cfg.MAX_STEPS):
                a = agent.select_action(s, eval=True)
                s, r, _, _ = env.step(a)
                er += r
            current_eval_rews.append(er)
            
        print(f"Trial {trial_idx+1} Mean (Best Model): {np.mean(current_eval_rews):.2f}")
        all_eval_rewards.extend(current_eval_rews)
        
        # Save individual history
        np.save(os.path.join(save_dir, f"training_history_seed_{seed}.npy"), np.array(history))
        
        # Cleanup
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
    
    with open(os.path.join(save_dir, "sac_final_results.txt"), "w") as f:
        f.write(f"Method: Single-Agent SAC (Binary Wrapper) - Best Model Eval\n")
        f.write(f"Trials: {len(seeds)}\n")
        f.write(f"Total Eval Runs: {len(all_eval_rewards)}\n")
        f.write(f"Mean Reward: {final_mean:.4f}\n")
        f.write(f"Std Reward: {final_std:.4f}\n")
        f.write(f"Raw Eval Rewards: {all_eval_rewards}\n")
        
    print(f"Results saved to {save_dir}")