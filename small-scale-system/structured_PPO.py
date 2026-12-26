import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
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
    LR_ACTOR = 3e-4
    LR_CRITIC = 1e-3
    K_EPOCHS = 4
    EPS_CLIP = 0.2
    HIDDEN_DIM = 256
    UPDATE_TIMESTEP = 2000

# ==========================================
# 2. ENVIRONMENT (Fixed)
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
        # Normalize roughly 0-1
        s = [m['state'] if m['status']=='OP' else self.cfg.L+1 for m in self.machines]
        b = self.buffers
        return np.array(s + b, dtype=np.float32)

    def step(self, thresholds):
        # thresholds: list of integers (0-5)
        reward = 0
        
        # 1. Decision (Apply Structure)
        for i, m in enumerate(self.machines):
            if m['state'] == self.cfg.L and m['status'] == 'OP':
                m['status'] = 'CM'
            elif m['status'] == 'OP':
                # Structured Logic: Maintain if State >= Threshold + 1
                cutoff = thresholds[i] + 1
                if m['state'] >= cutoff:
                    m['status'] = 'PM'

        # 2. Cost & Maintenance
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

        # 3. Production
        active = []
        for m_conf in self.cfg.MACHINE_TOPOLOGY:
            mid = m_conf['id']
            if not avail[mid]: continue
            
            # Check Output
            if m_conf['output'] is not None:
                oid = m_conf['output']
                if self.buffers[oid] >= self.cfg.BUFFER_CAPACITY: continue
            
            # Check Input
            starved = False
            for iid in m_conf['inputs']:
                if self.buffers[iid] <= 0: 
                    starved = True
                    break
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

            # C. Update Buffers and Revenue
            for iid in m_conf['inputs']: self.buffers[iid] -= 1
            if m_conf['output'] is not None: self.buffers[m_conf['output']] += 1 
            else: reward += self.cfg.REVENUE_PER_UNIT

        return self.get_state(), reward, False, {}

# ==========================================
# 3. STRUCTURED PPO AGENT
# ==========================================
class StructuredPPO:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = device # Use global device
        
        self.state_dim = cfg.NUM_MACHINES + cfg.NUM_BUFFERS
        self.action_dim = cfg.L + 1 # Thresholds 0..5
        
        # 10 Independent Actors (One per machine)
        self.actors = [nn.Sequential(
            nn.Linear(self.state_dim, cfg.HIDDEN_DIM), nn.Tanh(),
            nn.Linear(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM), nn.Tanh(),
            nn.Linear(cfg.HIDDEN_DIM, self.action_dim), nn.Softmax(dim=-1)
        ).to(self.device) for _ in range(cfg.NUM_MACHINES)]
        
        # 1 Centralized Critic
        self.critic = nn.Sequential(
            nn.Linear(self.state_dim, cfg.HIDDEN_DIM), nn.Tanh(),
            nn.Linear(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM), nn.Tanh(),
            nn.Linear(cfg.HIDDEN_DIM, 1)
        ).to(self.device)
        
        self.opt_actors = [optim.Adam(a.parameters(), lr=cfg.LR_ACTOR) for a in self.actors]
        self.opt_critic = optim.Adam(self.critic.parameters(), lr=cfg.LR_CRITIC)
        self.memory = {'s':[], 'a':[], 'logp':[], 'r':[], 'done':[]}
        
    def select_action(self, state, eval=False):
        state_t = torch.FloatTensor(state).to(self.device)
        actions = []
        logprobs = []
        with torch.no_grad():
            for actor in self.actors:
                probs = actor(state_t)
                if eval:
                    action = torch.argmax(probs)
                    logprobs.append(torch.tensor(0.0)) # Dummy
                else:
                    dist = Categorical(probs)
                    action = dist.sample()
                    logprobs.append(dist.log_prob(action))
                actions.append(action.item())
        return actions, logprobs

    def update(self):
        # 1. Discounted Returns
        rewards = []
        disc_r = 0
        for r in reversed(self.memory['r']):
            disc_r = r/100.0 + self.cfg.GAMMA * disc_r
            rewards.insert(0, disc_r)
        
        rewards = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        if len(rewards) > 1 and rewards.std() > 0:
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
        
        states = torch.tensor(np.array(self.memory['s']), dtype=torch.float32).to(self.device)
        old_actions = torch.tensor(np.array(self.memory['a']), dtype=torch.float32).to(self.device)
        
        # Stack logprobs properly: List of lists -> (Batch, Num_Agents)
        old_logprobs = torch.stack([torch.stack(l) for l in self.memory['logp']]).to(self.device).detach()
        
        # 2. PPO Update Loop
        for _ in range(self.cfg.K_EPOCHS):
            # A. Update Critic (Centralized)
            values = self.critic(states).squeeze()
            adv = rewards - values.detach()
            
            critic_loss = nn.MSELoss()(values, rewards)
            self.opt_critic.zero_grad()
            critic_loss.backward()
            self.opt_critic.step()
            
            # B. Update Actors (Decentralized)
            for i, actor in enumerate(self.actors):
                probs = actor(states)
                dist = Categorical(probs)
                
                # Select specific agent actions/logprobs from the batch
                new_logp = dist.log_prob(old_actions[:, i])
                ratio = torch.exp(new_logp - old_logprobs[:, i])
                
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1-self.cfg.EPS_CLIP, 1+self.cfg.EPS_CLIP) * adv
                
                # Maximize Expectation (Minimize neg)
                actor_loss = -torch.min(surr1, surr2).mean() - 0.01 * dist.entropy().mean()
                
                self.opt_actors[i].zero_grad()
                actor_loss.backward()
                self.opt_actors[i].step()
        
        self.memory = {'s':[], 'a':[], 'logp':[], 'r':[], 'done':[]}

    # --- ADDED: Save/Load Methods for Best Model ---
    def save_model(self, path):
        state_dict = {
            'critic': self.critic.state_dict(),
            'actors': [a.state_dict() for a in self.actors]
        }
        torch.save(state_dict, path)

    def load_model(self, path):
        if not os.path.exists(path):
            print(f"Warning: Model path {path} not found.")
            return
        
        checkpoint = torch.load(path, map_location=self.device)
        self.critic.load_state_dict(checkpoint['critic'])
        for i, actor in enumerate(self.actors):
            actor.load_state_dict(checkpoint['actors'][i])

# ==========================================
# 4. MAIN EXECUTION (5 TRIALS)
# ==========================================
if __name__ == "__main__":
    print(f"\n{'='*40}")
    print(f"STARTING BENCHMARK: STRUCTURED PPO (5 TRIALS)")
    print(f"{'='*40}")

    seeds = [42, 43, 44, 45, 46]
    
    # Auto-path detection
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(current_script_dir, "structured_ppo_results")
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
        env = ProductionSystemEnv(cfg)
        agent = StructuredPPO(cfg)
        
        history = []
        timestep = 0
        
        # --- ADDED: Best Model Tracking ---
        best_avg_reward = -float('inf')
        best_model_path = os.path.join(save_dir, f"best_model_seed_{seed}.pth")

        # 3. Train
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
                
                s = ns
                ep_r += r
                
                if timestep % cfg.UPDATE_TIMESTEP == 0:
                    agent.update()
            
            history.append(ep_r)
            
            # Check for best model every 100 episodes
            if (ep+1) % 100 == 0: 
                avg = np.mean(history[-100:])
                print(f"[Seed {seed}] Ep {ep+1} | Avg Reward: {avg:.1f}")
                
                # --- ADDED: Save Best Model ---
                if avg > best_avg_reward:
                    best_avg_reward = avg
                    agent.save_model(best_model_path)
                    print(f"   >>> New Best Model Saved (Avg: {avg:.1f})")
        
        # Save training history
        np.save(os.path.join(save_dir, f"training_history_seed_{seed}.npy"), np.array(history))
        
        # 4. Evaluation - LOAD BEST MODEL
        print(f"Evaluating Best Model (Seed {seed}, Best Avg: {best_avg_reward:.1f})...")
        agent.load_model(best_model_path)
        
        eval_rews = []
        for _ in range(100):
            s = env.reset()
            er = 0
            for _ in range(cfg.MAX_STEPS):
                a, _ = agent.select_action(s, eval=True)
                s, r, _, _ = env.step(a)
                er += r
            eval_rews.append(er)
            
        print(f"Trial {trial_idx+1} Mean (Best Model): {np.mean(eval_rews):.2f}")
        all_eval_rewards.extend(eval_rews)
        
        # Cleanup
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
    
    with open(os.path.join(save_dir, "structured_ppo_final_results.txt"), "w") as f:
        f.write(f"Method: Structured PPO (Threshold Actions) - Best Model Eval\n")
        f.write(f"Trials: {len(seeds)}\n")
        f.write(f"Total Eval Runs: {len(all_eval_rewards)}\n")
        f.write(f"Mean Reward: {final_mean:.4f}\n")
        f.write(f"Std Reward: {final_std:.4f}\n")
        f.write(f"Raw Eval Rewards: {all_eval_rewards}\n")
        
    print(f"Results saved to {save_dir}")