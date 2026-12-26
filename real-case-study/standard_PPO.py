import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import random
import time

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Standard PPO Benchmark | Using device: {device}")

# ==========================================
# 0. REPRODUCIBILITY & UTILS
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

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
    
    def step(self, binary_actions):
        reward = 0
        
        # 1. Decision Phase
        for i, m in enumerate(self.machines):
            if m['state'] == self.cfg.L and m['status'] == 'OP': 
                m['status'] = 'CM'
            elif m['status'] == 'OP':
                if binary_actions[i] == 1: 
                    m['status'] = 'PM'
        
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
                
                if np.random.rand() < rate: 
                    m['state'] = 1
                    m['status'] = 'OP'
            else:
                avail[i] = True
        
        # 3. Active Machines
        active = []
        for m_conf in self.cfg.MACHINE_TOPOLOGY:
            mid = m_conf['id']
            if not avail[mid]: continue
            
            if m_conf['output'] is not None:
                oid = m_conf['output']
                buffer_cap = self.cfg.BUFFER_CAPACITY[oid] if isinstance(self.cfg.BUFFER_CAPACITY, list) else self.cfg.BUFFER_CAPACITY
                if self.buffers[oid] >= buffer_cap: 
                    continue
            
            starved = False
            for iid in m_conf['inputs']:
                if self.buffers[iid] <= 0: 
                    starved = True; break
            if starved: continue
            active.append(m_conf)
        
        # 4. Production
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
# 3. OPTIMIZED STANDARD PPO AGENT
# ==========================================
class StandardPPOAgent:
    def __init__(self, cfg):
        self.cfg = cfg
        self.state_dim = cfg.NUM_MACHINES + cfg.NUM_BUFFERS
        # Standard PPO: 2^14 = 16384 unique actions
        self.action_dim = 2 ** cfg.NUM_MACHINES 
        
        # OPTIMIZATION 1: Pre-compute action map (Integer -> Binary Array)
        # Instead of string formatting every step, we simply lookup the index.
        # This is a massive speedup for the environment step.
        print("Pre-computing action lookup table...")
        self.action_lookup = np.array([
            [int(x) for x in format(i, f'0{cfg.NUM_MACHINES}b')] 
            for i in range(self.action_dim)
        ], dtype=np.int8)
        
        self.policy = nn.Sequential(
            nn.Linear(self.state_dim, cfg.HIDDEN_DIM), nn.Tanh(),
            nn.Linear(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM), nn.Tanh(),
            nn.Linear(cfg.HIDDEN_DIM, self.action_dim), nn.Softmax(dim=-1)
        ).to(device)
        
        self.critic = nn.Sequential(
            nn.Linear(self.state_dim, cfg.HIDDEN_DIM), nn.Tanh(),
            nn.Linear(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM), nn.Tanh(),
            nn.Linear(cfg.HIDDEN_DIM, 1)
        ).to(device)
        
        self.opt_pol = optim.Adam(self.policy.parameters(), lr=cfg.LR_ACTOR)
        self.opt_val = optim.Adam(self.critic.parameters(), lr=cfg.LR_CRITIC)
        
        # Buffer Storage (using Lists for flexibility, but could use Arrays)
        self.clear_memory()

    def clear_memory(self):
        self.memory = {'s':[], 'a':[], 'logp':[], 'r':[], 's_next':[], 'done':[]}

    def select_action(self, state, eval=False):
        state_t = torch.FloatTensor(state).to(device)
        
        # OPTIMIZATION 2: No Grad Context
        # We don't need gradients during rollout/inference
        with torch.no_grad():
            probs = self.policy(state_t)
        
        if eval:
            action_idx = torch.argmax(probs).item()
            return action_idx, 0
        else:
            dist = Categorical(probs)
            action = dist.sample()
            return action.item(), dist.log_prob(action).item()

    def get_binary_action(self, action_idx):
        # Fast lookup
        return self.action_lookup[action_idx]

    def update(self):
        """PPO update with three improvements over the original:
          1. GAE(lambda) advantages instead of Monte Carlo returns minus values.
          2. Lower entropy coefficient (cfg.ENTROPY_COEF) to avoid pulling concentrated policies toward uniform.
          3. Gradient norm clipping on both actor and critic to stabilize updates.
        Rewards are scaled by /100 (same as original) to keep returns on a reasonable magnitude.
        """
        # 1. Build tensors from memory
        states     = torch.tensor(np.array(self.memory['s']),      dtype=torch.float32).to(device)
        s_next     = torch.tensor(np.array(self.memory['s_next']), dtype=torch.float32).to(device)
        old_actions  = torch.tensor(np.array(self.memory['a']),    dtype=torch.float32).to(device)
        old_logprobs = torch.tensor(np.array(self.memory['logp']), dtype=torch.float32).to(device)
        rewards_t  = torch.tensor(np.array(self.memory['r']) / 100.0, dtype=torch.float32).to(device)

        # 2. Compute GAE advantages and returns using the current critic
        # (Episodes do not terminate within the buffer, so no done masking is needed.)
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

        for _ in range(self.cfg.K_EPOCHS):
            # ---- Critic update ----
            new_values = self.critic(states).squeeze(-1)
            critic_loss = nn.MSELoss()(new_values, returns)
            self.opt_val.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.GRAD_CLIP_NORM)
            self.opt_val.step()

            # ---- Actor update ----
            probs = self.policy(states)
            dist = Categorical(probs)
            new_logp = dist.log_prob(old_actions)
            ratio = torch.exp(new_logp - old_logprobs)

            surr1 = ratio * adv_norm
            surr2 = torch.clamp(ratio, 1 - self.cfg.EPS_CLIP, 1 + self.cfg.EPS_CLIP) * adv_norm

            actor_loss = -torch.min(surr1, surr2).mean() - self.cfg.ENTROPY_COEF * dist.entropy().mean()

            self.opt_pol.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.GRAD_CLIP_NORM)
            self.opt_pol.step()

        self.clear_memory()

# ==========================================
# 4. MAIN EXECUTION (5 TRIALS)
# ==========================================
if __name__ == "__main__":
    # Resolve save root next to this script (works on any OS).
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Run trials 1-5 sequentially
    for TRIAL in range(1, 6):
        SEED = 42 + (TRIAL - 1)
        set_seed(SEED)

        print(f"\n{'='*60}")
        print(f"STARTING BENCHMARK: Standard PPO | Trial {TRIAL} | Seed: {SEED}")
        print(f"{'='*60}")

        cfg = Config()
        env = ProductionSystemEnv(cfg)
        agent = StandardPPOAgent(cfg)

        save_dir = os.path.join(script_dir, f"results_standard_ppo_trial_{TRIAL}")
        os.makedirs(save_dir, exist_ok=True)

        history = []
        timestep = 0
        start_time = time.time()
        best_avg_reward = -float('inf')
        best_ep_reward = -float('inf')

        for ep in range(cfg.TOTAL_EPISODES):
            s = env.reset()
            ep_r = 0

            for _ in range(cfg.MAX_STEPS):
                timestep += 1
                a_idx, logp = agent.select_action(s)

                # Use fast lookup instead of string conversion
                a_bin = agent.get_binary_action(a_idx)

                ns, r, d, _ = env.step(a_bin)

                agent.memory['s'].append(s)
                agent.memory['a'].append(a_idx)
                agent.memory['logp'].append(logp)
                agent.memory['r'].append(r)
                agent.memory['s_next'].append(ns)

                s = ns
                ep_r += r

                if timestep % cfg.UPDATE_TIMESTEP == 0:
                    agent.update()

            history.append(ep_r)

            # Track Stats
            avg_r = np.mean(history[-100:]) if len(history) >= 100 else np.mean(history)
            if ep_r > best_ep_reward:
                best_ep_reward = ep_r

            if avg_r > best_avg_reward and ep >= 50:
                best_avg_reward = avg_r
                torch.save(agent.policy.state_dict(), os.path.join(save_dir, "best_policy.pth"))

            if (ep + 1) % 100 == 0:
                elapsed = time.time() - start_time
                print(f"Ep {ep+1} | Reward: {ep_r:.1f} | Avg: {avg_r:.1f} | Best Avg: {best_avg_reward:.1f} | Best Ep: {best_ep_reward:.1f} | Time: {elapsed:.0f}s")

        # --- SAVE RESULTS for this trial ---
        trial_time = time.time() - start_time
        print(f"\nTrial {TRIAL} completed in {trial_time:.0f}s")

        plt.figure(figsize=(10, 5))
        plt.plot(history)
        plt.title(f"Standard PPO Training (Trial {TRIAL})")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, "ppo_standard_curve.png"))
        plt.close()

        np.save(os.path.join(save_dir, "training_history.npy"), np.array(history))

        with open(os.path.join(save_dir, "trial_time.txt"), 'w') as f:
            f.write(f"Trial {TRIAL} total running time: {trial_time:.2f} seconds\n")


        torch.save(agent.policy.state_dict(), os.path.join(save_dir, "last_policy.pth"))

        # --- EVALUATION with best model (per trial) ---
        print(f"\n{'-'*40}")
        print(f"Trial {TRIAL}: Evaluating with best model")
        print(f"{'-'*40}")

        try:
            agent.policy.load_state_dict(torch.load(os.path.join(save_dir, "best_policy.pth")))
            print("Loaded best model weights.")
        except FileNotFoundError:
            print("No best model found. Using current weights.")

        eval_rewards = []
        for _ in range(100):
            s = env.reset()
            er = 0
            for _ in range(2000):
                a_idx, _ = agent.select_action(s, eval=True)
                a_bin = agent.get_binary_action(a_idx)
                s, r, _, _ = env.step(a_bin)
                er += r
            eval_rewards.append(er)

        final_avg = float(np.mean(eval_rewards))
        final_std = float(np.std(eval_rewards))

        print(f"Trial {TRIAL} Final Undiscounted Reward: Mean={final_avg:.2f}, Std={final_std:.2f}")

        with open(os.path.join(save_dir, "evaluation_results.txt"), "w") as f:
            f.write(f"Mean Reward: {final_avg:.2f}\n")
            f.write(f"Std Reward: {final_std:.2f}\n")

    print(f"\n{'='*60}")
    print("All 5 trials completed!")
    print(f"{'='*60}")