import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import copy
import random

# ==========================================
# 1. CONFIGURATION & ENV (Same as provided)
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

    # Training Settings
    TOTAL_EPISODES = 3000 
    MAX_STEPS = 500
    HIDDEN_DIM = 256
    BATCH_SIZE = 256
    BUFFER_SIZE = 100000
    LR_ACTOR = 3e-4
    LR_CRITIC = 1e-3
    TAU = 0.005  # Soft update
    ALPHA = 0.2  # Entropy regularization coefficient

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
    
    def step(self, agent_actions):
        # agent_actions: List of actions from different agents
        reward = 0
        
        # 1. Decision Phase
        for i, m in enumerate(self.machines):
            # Extract scalar value safely
            val = agent_actions[i]
            if hasattr(val, 'item'): val = val.item()
            
            if m['state'] == self.cfg.L and m['status'] == 'OP': 
                m['status'] = 'CM'
            elif m['status'] == 'OP':
                # Interpretation: If action > 0, perform PM
                if val > 0.0: 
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
# 2. MASAC COMPONENTS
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

# ==========================================
# 3. MASAC AGENT
# ==========================================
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
        
        self.target_entropy = -0.98 * np.log(2) 
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_optim = optim.Adam([self.log_alpha], lr=cfg.LR_ACTOR)
        self.alpha = self.cfg.ALPHA

    def select_action(self, state, eval=False):
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        actions = []
        with torch.no_grad():
            for actor in self.actors:
                probs = actor(state_t)
                if eval:
                    action = torch.argmax(probs, dim=1)
                else:
                    dist = Categorical(probs)
                    action = dist.sample()
                actions.append(action.item())
        return actions

    def update(self, batch_size):
        if self.memory.size < batch_size: return
        
        s, a, r, ns, d = self.memory.sample(batch_size)
        
        # 1. Update Critic
        with torch.no_grad():
            next_actions_one_hot = []
            next_log_probs = []
            
            for i, actor in enumerate(self.actors):
                probs = actor(ns) 
                dist = Categorical(probs)
                next_action = dist.sample()
                next_log_prob = dist.log_prob(next_action)
                
                next_log_probs.append(next_log_prob)
                next_actions_one_hot.append(F.one_hot(next_action, num_classes=2).float())
            
            next_actions_one_hot = torch.stack(next_actions_one_hot, dim=1)
            sum_next_log_probs = torch.stack(next_log_probs, dim=1).sum(dim=1, keepdim=True)
            
            target_q1, target_q2 = self.critic_target(ns, next_actions_one_hot)
            target_min = torch.min(target_q1, target_q2)
            target_val = target_min - self.alpha * sum_next_log_probs
            y = r + self.cfg.GAMMA * (1 - d) * target_val
        
        current_actions_one_hot = F.one_hot(a.long(), num_classes=2).float()
        q1, q2 = self.critic(s, current_actions_one_hot)
        
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic.zero_grad()
        critic_loss.backward()
        self.opt_critic.step()
        
        # 2. Update Actors
        new_actions_one_hot_list = []
        entropy_list = []
        
        for i, actor in enumerate(self.actors):
            logits = actor.net(s) 
            new_action_one_hot = F.gumbel_softmax(logits, tau=1, hard=False) 
            new_actions_one_hot_list.append(new_action_one_hot)
            
            probs = F.softmax(logits, dim=-1)
            log_probs = torch.log(probs + 1e-8)
            p_log_p = (probs * log_probs).sum(dim=1)
            entropy_list.append(-p_log_p)

        new_actions_one_hot = torch.stack(new_actions_one_hot_list, dim=1)
        
        q1_new, q2_new = self.critic(s, new_actions_one_hot)
        q_new = torch.min(q1_new, q2_new)
        
        total_entropy = torch.stack(entropy_list, dim=1).sum(dim=1, keepdim=True)
        actor_loss = -(q_new + self.alpha * total_entropy).mean()
        
        for opt in self.opt_actors: opt.zero_grad()
        actor_loss.backward()
        for opt in self.opt_actors: opt.step()
        
        # 3. Soft Update Target
        for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
            pt.data.copy_(self.cfg.TAU * p.data + (1 - self.cfg.TAU) * pt.data)

    # --- ADDED: Save/Load Methods for Best Model ---
    def save_model(self, path):
        checkpoint = {
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actors': [actor.state_dict() for actor in self.actors]
        }
        torch.save(checkpoint, path)

    def load_model(self, path):
        if not os.path.exists(path):
            print(f"Warning: Model path {path} not found.")
            return
        checkpoint = torch.load(path, map_location=self.device)
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        for actor, state_dict in zip(self.actors, checkpoint['actors']):
            actor.load_state_dict(state_dict)

# ==========================================
# 4. MAIN LOOP (Modified for 5 Trials & Auto-Save)
# ==========================================
if __name__ == "__main__":
    print(f"\n{'='*40}")
    print(f"STARTING BENCHMARK: MA-SAC (5 TRIALS)")
    print(f"{'='*40}")

    seeds = [42, 43, 44, 45, 46]
    
    # --- AUTO-PATH DETECTION ---
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(current_script_dir, "masac_results")
    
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

        # 2. Init Environment & Agent (Fresh for every trial)
        cfg = Config()
        env = ProductionSystemEnv(cfg)
        agent = MASACAgent(cfg)
        
        history = []
        
        # --- ADDED: Best Model Tracking ---
        best_avg_reward = -float('inf')
        best_model_path = os.path.join(save_dir, f"best_model_seed_{seed}.pth")
        
        # 3. Train
        for ep in range(cfg.TOTAL_EPISODES):
            s = env.reset()
            ep_r = 0
            
            for t in range(cfg.MAX_STEPS):
                # Warmup (Optional, but good practice for SAC)
                if ep < 20: 
                    a = np.random.randint(0, 2, size=cfg.NUM_MACHINES).tolist()
                else:
                    a = agent.select_action(s)
                
                ns, r, d, _ = env.step(a)
                agent.memory.add(s, a, r, ns, d)
                s = ns
                ep_r += r
                
                # Update frequently
                if agent.memory.size > cfg.BATCH_SIZE:
                    agent.update(cfg.BATCH_SIZE)
                    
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
        print(f"Evaluating MA-SAC (Seed {seed}, Best Avg: {best_avg_reward:.1f})...")
        agent.load_model(best_model_path)
        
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
        
        # Clean up agent to free VRAM for next trial
        del agent
        del env
        torch.cuda.empty_cache()

    # ==========================================
    # 5. FINAL RESULTS AGGREGATION
    # ==========================================
    final_mean = np.mean(all_eval_rewards)
    final_std = np.std(all_eval_rewards)
    
    print(f"\n{'='*40}")
    print(f"FINAL AGGREGATED RESULTS (5 Trials, 500 Runs using Best Models)")
    print(f"Mean Reward: {final_mean:.4f}")
    print(f"Std Reward:  {final_std:.4f}")
    print(f"{'='*40}")
    
    # Save statistics to text file
    with open(os.path.join(save_dir, "masac_final_results.txt"), "w") as f:
        f.write(f"Method: MA-SAC - Best Model Eval\n")
        f.write(f"Trials: {len(seeds)}\n")
        f.write(f"Total Eval Runs: {len(all_eval_rewards)}\n")
        f.write(f"Mean Reward: {final_mean:.4f}\n")
        f.write(f"Std Reward: {final_std:.4f}\n")
        f.write(f"Raw Eval Rewards: {all_eval_rewards}\n")
        
    print(f"Results saved to {save_dir}")