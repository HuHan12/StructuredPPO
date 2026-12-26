import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import argparse
import os
import random
import time

# ==========================================
# 0. SETUP & UTILS
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)  
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8" 

def get_device():
    return torch.device("cpu") 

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
    
    TOTAL_EPISODES = 3000
    MAX_STEPS = 2000
    LR_ACTOR = 3e-4
    LR_CRITIC = 1e-3
    K_EPOCHS = 4
    EPS_CLIP = 0.2
    HIDDEN_DIM = 256  
    UPDATE_TIMESTEP = 4000

    ENTROPY_COEF = 0.001       
    GAE_LAMBDA = 0.95          
    GRAD_CLIP_NORM = 0.5       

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
    
    def step(self, thresholds):
        reward = 0
        
        # 1. Decision
        for i, m in enumerate(self.machines):
            if m['state'] == self.cfg.L and m['status'] == 'OP':
                m['status'] = 'CM'
            elif m['status'] == 'OP':
                cutoff = thresholds[i] + 1
                if m['state'] >= cutoff:
                    m['status'] = 'PM'
        
        # 2. Cost & Maintenance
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
# 3. AGENT 
# ==========================================

class VectorizedLinear(nn.Module):
    def __init__(self, num_models, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_models = num_models
        
        # Weights: (Num_Models, In, Out) - Independent weights for each model
        self.weight = nn.Parameter(torch.Tensor(num_models, in_features, out_features))
        # Bias: (Num_Models, Out)
        self.bias = nn.Parameter(torch.Tensor(num_models, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        # Standard initialization
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        bound = 1 / np.sqrt(self.in_features)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # x shape: (Batch_Size, In_Features)
        # We need to broadcast x to all models: (Batch, Num_Models, In)
        
        # If x is (Batch, In), we assume same input for all models
        if x.dim() == 2:
            # Operation: batch matrix mul
            # (Batch, 1, In) @ (Num_Models, In, Out) -> This doesn't broadcast cleanly with bmm directly
            # Easier with einsum: "batch in, models in out -> batch models out"
            return torch.einsum('bi,nio->bno', x, self.weight) + self.bias
        else:
            # If x is already (Batch, Num_Models, In)
            return torch.einsum('bni,nio->bno', x, self.weight) + self.bias

class VectorizedIndependentActors(nn.Module):
    def __init__(self, state_dim, num_machines, action_dim, hidden_dim):
        super().__init__()
        # Mathematically identical to 14 nn.Sequential models
        # but stored in 3 tensors for speed.
        self.layer1 = VectorizedLinear(num_machines, state_dim, hidden_dim)
        self.tanh1 = nn.Tanh()
        self.layer2 = VectorizedLinear(num_machines, hidden_dim, hidden_dim)
        self.tanh2 = nn.Tanh()
        self.layer3 = VectorizedLinear(num_machines, hidden_dim, action_dim)
        self.softmax = nn.Softmax(dim=-1)
        
    def forward(self, state):
        x = self.tanh1(self.layer1(state))
        x = self.tanh2(self.layer2(x))
        x = self.softmax(self.layer3(x))
        return x

class StructuredPPO_Optimized:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = get_device()
        print(f"Agent using Device: {self.device} (Vectorized Independent)")
        
        self.state_dim = cfg.NUM_MACHINES + cfg.NUM_BUFFERS
        self.action_dim = cfg.L + 1
        
        # 1. Vectorized Actors (14 Independent Agents in parallel)
        self.actors = VectorizedIndependentActors(
            self.state_dim, cfg.NUM_MACHINES, self.action_dim, cfg.HIDDEN_DIM
        ).to(self.device)
        
        # 2. Centralized Critic
        self.critic = nn.Sequential(
            nn.Linear(self.state_dim, cfg.HIDDEN_DIM), nn.Tanh(),
            nn.Linear(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM), nn.Tanh(),
            nn.Linear(cfg.HIDDEN_DIM, 1)
        ).to(self.device)
        
        # 3. Single Optimizer
        self.opt_actors = optim.Adam(self.actors.parameters(), lr=cfg.LR_ACTOR)
        self.opt_critic = optim.Adam(self.critic.parameters(), lr=cfg.LR_CRITIC)
        
        self.memory = {'s':[], 'a':[], 'logp':[], 'r':[], 's_next':[]}
        
    def select_action(self, state, eval=False):
        # Input: (State_Dim) -> (1, State_Dim)
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # Run all 14 agents in ONE gpu call
            probs = self.actors(state_t) # Shape: (1, 14, Action_Dim)
            
            if eval:
                actions = torch.argmax(probs, dim=2)
                return actions.cpu().numpy().flatten().tolist(), None
            else:
                dist = Categorical(probs)
                actions = dist.sample()      # Shape: (1, 14)
                logprobs = dist.log_prob(actions) # Shape: (1, 14)
                
                return actions.cpu().numpy().flatten().tolist(), logprobs.cpu().numpy().flatten().tolist()

    def update(self):
  
        # 1. Build tensors from memory
        states     = torch.tensor(np.array(self.memory['s']),      dtype=torch.float32).to(self.device)
        s_next     = torch.tensor(np.array(self.memory['s_next']), dtype=torch.float32).to(self.device)
        old_actions  = torch.tensor(np.array(self.memory['a']),    dtype=torch.float32).to(self.device)
        old_logprobs = torch.tensor(np.array(self.memory['logp']), dtype=torch.float32).to(self.device)
        rewards_t  = torch.tensor(np.array(self.memory['r']) / 100.0, dtype=torch.float32).to(self.device)

        # 2. Compute GAE advantages and returns using the current critic
    
        with torch.no_grad():
            values      = self.critic(states).squeeze(-1)      # V(s_t),     shape (T,)
            next_values = self.critic(s_next).squeeze(-1)      # V(s_{t+1}), shape (T,)

        deltas = rewards_t + self.cfg.GAMMA * next_values - values
        gae_advantages = torch.zeros_like(rewards_t)
        running_gae = 0.0
        for t in reversed(range(len(rewards_t))):
            running_gae = deltas[t] + self.cfg.GAMMA * self.cfg.GAE_LAMBDA * running_gae
            gae_advantages[t] = running_gae
        returns = gae_advantages + values   # critic targets

        # Normalize advantages for policy loss; keep returns on their natural scale for critic loss.
        adv_norm = (gae_advantages - gae_advantages.mean()) / (gae_advantages.std() + 1e-7)
        adv_norm = adv_norm.unsqueeze(1)   # (T, 1) so it broadcasts over the 14 machines

        for _ in range(self.cfg.K_EPOCHS):
            # ---- Critic update ----
            new_values = self.critic(states).squeeze(-1)
            critic_loss = nn.MSELoss()(new_values, returns)
            self.opt_critic.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.GRAD_CLIP_NORM)
            self.opt_critic.step()

            # ---- Actor update ----
            probs = self.actors(states)           # (T, 14, action_dim)
            dist = Categorical(probs)
            new_logp = dist.log_prob(old_actions) # (T, 14)
            ratio = torch.exp(new_logp - old_logprobs)

            surr1 = ratio * adv_norm
            surr2 = torch.clamp(ratio, 1 - self.cfg.EPS_CLIP, 1 + self.cfg.EPS_CLIP) * adv_norm

            actor_loss = -torch.min(surr1, surr2).mean() - self.cfg.ENTROPY_COEF * dist.entropy().mean()

            self.opt_actors.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actors.parameters(), self.cfg.GRAD_CLIP_NORM)
            self.opt_actors.step()

        self.memory = {'s':[], 'a':[], 'logp':[], 'r':[], 's_next':[]}

    def save(self, filepath):
        torch.save({
            'actors': self.actors.state_dict(),
            'critic': self.critic.state_dict()
        }, filepath)
    
    def load(self, filepath):
        if not os.path.exists(filepath): return
        checkpoint = torch.load(filepath, map_location=self.device)
        self.critic.load_state_dict(checkpoint['critic'])
        self.actors.load_state_dict(checkpoint['actors'])
        print(f"Model loaded from {filepath}")

# ==========================================
# 4. MAIN LOOP
# ==========================================
if __name__ == "__main__":
    # Resolve save root next to this script (works on any OS).
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Run trials 1-5 sequentially
    for TRIAL in range(1, 6):
        SEED = 42 + TRIAL - 1
        set_seed(SEED)
        
        print(f"\n{'='*60}")
        print(f"Starting Training | Trial: {TRIAL} | Seed: {SEED}")
        print(f"{'='*60}")
        
        save_dir = os.path.join(script_dir, f"results_structured_trial_{TRIAL}")
        os.makedirs(save_dir, exist_ok=True)

        cfg = Config()
        env = ProductionSystemEnv(cfg)
        agent = StructuredPPO_Optimized(cfg)
        
        history_rewards = []
        best_avg_reward = -float('inf')
        best_ep_reward = -float('inf')
        
        start_time = time.time()
        
        timestep = 0
        for ep in range(cfg.TOTAL_EPISODES):
            s = env.reset()
            ep_r = 0
            for _ in range(cfg.MAX_STEPS):
                timestep += 1
                a, logp = agent.select_action(s)
                ns, r, d, _ = env.step(a)
                
                agent.memory['s'].append(s)
                agent.memory['a'].append(a)
                agent.memory['logp'].append(logp)
                agent.memory['r'].append(r)
                agent.memory['s_next'].append(ns)
                
                s = ns
                ep_r += r
                
                if timestep % cfg.UPDATE_TIMESTEP == 0:
                    agent.update()
            
            history_rewards.append(ep_r)
            
            # 1. Calculate Average
            avg_r = np.mean(history_rewards[-50:]) if len(history_rewards) >= 50 else np.mean(history_rewards)
            
            # Track Best Single Episode
            if ep_r > best_ep_reward:
                best_ep_reward = ep_r
            # 2. Update Best Model 
            if ep >= 50 and avg_r > best_avg_reward:
                best_avg_reward = avg_r
                agent.save(os.path.join(save_dir, "best_model.pth"))

            # 3. Print Status 
            if (ep+1) % 100 == 0:
                elapsed = time.time() - start_time
                print(f"Ep {ep+1} | Reward: {ep_r:.1f} | Avg: {avg_r:.1f} | Best Avg: {best_avg_reward:.1f} | Best Ep: {best_ep_reward:.1f} | Time: {elapsed:.0f}s")

        # Save Results for this trial
        agent.save(os.path.join(save_dir, "last_model.pth"))
        trial_time = time.time() - start_time
        print(f"\nTrial {TRIAL} completed in {trial_time:.0f}s")
        print(f"Final Avg Reward: {avg_r:.1f} | Best Avg: {best_avg_reward:.1f} | Best Ep: {best_ep_reward:.1f}")
        
        np.save(os.path.join(save_dir, "training_rewards.npy"), np.array(history_rewards))
        
        # Save trial time
        with open(os.path.join(save_dir, "trial_time.txt"), 'w') as f:
            f.write(f"Trial {TRIAL} total running time: {trial_time:.2f} seconds\n")
    
    print(f"\n{'='*60}")
    print("All 5 trials completed!")
    print(f"{'='*60}")