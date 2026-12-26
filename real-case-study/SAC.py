import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import copy
import matplotlib.pyplot as plt
import argparse
import random
import time

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"SAC Benchmark | Using device: {device}")

# ==========================================
# 1. CONFIGURATION
# ==========================================
class Config:
    NUM_MACHINES = 14
    NUM_BUFFERS = 13
    L = 5  # States 1..5 (5 is Failure)

    # Buffer Capacities (heterogeneous)
    BUFFER_CAPACITY = [1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1]  # B1-B9, B18-B21

    # Financials
    REVENUE_PER_UNIT = 100.0
    GAMMA = 0.99  

    # Heterogeneous Costs
    PM_COSTS = [40, 60, 40, 40, 60, 40, 40, 40, 40, 50, 40, 40, 40, 40]
    CM_COSTS = [80, 120, 80, 80, 120, 80, 80, 80, 80, 100, 80, 80, 80, 80]

    # Operation Costs
    OP_COSTS = [[5.0 * (s + 1) for s in range(5)] for i in range(14)]

    # Heterogeneous Degradation
    degradation_probs = [0.2607,0.0404,0.0042,0.0410,0.0122,0.0058,0.0233,0.0692,0.8126,0.0008,0.2970,0.6963,0.0063,0.8845]

    DEGRADATION_MATRIX = []
    for i in range(14):
        p = degradation_probs[i]
        DEGRADATION_MATRIX.append([
            [1-p,  p,    0.0,  0.0,  0.0],  # State 1
            [0.0,  1-p,  p,    0.0,  0.0],  # State 2
            [0.0,  0.0,  1-p,  p,    0.0],  # State 3
            [0.0,  0.0,  0.0,  1-p,  p  ],  # State 4
            [0.0,  0.0,  0.0,  0.0,  1.0]   # State 5 (Failure)
        ])

    # Heterogeneous Maintenance Rates
    PM_RATES = [1.0000,0.4215,0.1439,0.4091,0.1942,0.4401,0.5660,1.0000,1.0000,0.1987,1.0000,1.0000,0.0863,1.0000]
    CM_RATES = [1.0000,0.2108,0.0719,0.2045,0.0971,0.2200,0.2830,1.0000,1.0000,0.0993,1.0000,1.0000,0.0431,1.0000]

    # Topology
    MACHINE_TOPOLOGY = [
        {'id': 0,  'inputs': [],           'output': 0},   # M1 -> B1
        {'id': 1,  'inputs': [0, 10],      'output': 1},   # M2 (assembly): B1, B19 -> B2
        {'id': 2,  'inputs': [1],          'output': 2},   # M3: B2 -> B3
        {'id': 3,  'inputs': [2],          'output': 3},   # M4: B3 -> B4
        {'id': 4,  'inputs': [3, 12],      'output': 4},   # M5 (assembly): B4, B21 -> B5
        {'id': 5,  'inputs': [4],          'output': 5},   # M6: B5 -> B6
        {'id': 6,  'inputs': [5],          'output': 6},   # M7: B6 -> B7
        {'id': 7,  'inputs': [6],          'output': 7},   # M8: B7 -> B8
        {'id': 8,  'inputs': [7],          'output': 8},   # M9: B8 -> B9
        {'id': 9,  'inputs': [8],          'output': None},# M10: B9 -> (final, no output buffer)
        {'id': 10, 'inputs': [],           'output': 9},   # M18 -> B18
        {'id': 11, 'inputs': [9],          'output': 10},  # M19: B18 -> B19
        {'id': 12, 'inputs': [],           'output': 11},  # M20 -> B20
        {'id': 13, 'inputs': [11],         'output': 12}   # M21: B20 -> B21
    ]
    
    # Training Settings
    TOTAL_EPISODES = 3000  # Modified per instruction
    MAX_STEPS = 2000

# ==========================================
# 2. ENVIRONMENT (Direct Binary Action)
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
    
    def step(self, actions):
        reward = 0
        
        # 1. Decision Phase
        for i, m in enumerate(self.machines):
            if m['state'] == self.cfg.L and m['status'] == 'OP':
                m['status'] = 'CM'
            elif m['status'] == 'OP':
                if actions[i] == 1:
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
        
        # 3. Production Phase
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
                    starved = True; break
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
    def __init__(self, state_dim, action_dim, max_size=200000):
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
        self.actor_fc = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(), 
            nn.Linear(256, 256), nn.ReLU()
        ).to(device)
        self.mean_layer = nn.Linear(256, action_dim).to(device)
        self.log_std_layer = nn.Linear(256, action_dim).to(device)
        
        self.critic1 = nn.Sequential(nn.Linear(state_dim+action_dim, 256), nn.ReLU(), 
                                     nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1)).to(device)
        self.critic2 = nn.Sequential(nn.Linear(state_dim+action_dim, 256), nn.ReLU(), 
                                     nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1)).to(device)
        self.critic1_t = copy.deepcopy(self.critic1)
        self.critic2_t = copy.deepcopy(self.critic2)
        
        self.opt_actor = optim.Adam(
            list(self.actor_fc.parameters()) + 
            list(self.mean_layer.parameters()) + 
            list(self.log_std_layer.parameters()), lr=3e-4)
        self.opt_critic = optim.Adam(list(self.critic1.parameters()) + list(self.critic2.parameters()), lr=1e-3)
        self.gamma = 0.99
        self.tau = 0.005

    def get_action_prob(self, state):
        x = self.actor_fc(state)
        mean = self.mean_layer(x)
        log_std = torch.clamp(self.log_std_layer(x), -20, 2)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        z = dist.rsample()
        action = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob

    def select_action(self, state, eval=False):
        state = torch.FloatTensor(state).to(device)
        with torch.no_grad():
            if eval:
                x = self.actor_fc(state)
                action = torch.tanh(self.mean_layer(x))
            else:
                action, _ = self.get_action_prob(state)
        return action.cpu().numpy()

    def update(self, buffer, batch_size=100):
        s, a, r, ns, d = buffer.sample(batch_size)
        with torch.no_grad():
            next_a, next_log_prob = self.get_action_prob(ns)
            target_q = torch.min(self.critic1_t(torch.cat([ns, next_a], 1)), 
                                 self.critic2_t(torch.cat([ns, next_a], 1))) - self.alpha * next_log_prob
            y = r + self.gamma * (1 - d) * target_q
        
        q1 = self.critic1(torch.cat([s, a], 1))
        q2 = self.critic2(torch.cat([s, a], 1))
        loss_c = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_critic.zero_grad(); loss_c.backward(); self.opt_critic.step()
        
        new_a, log_prob = self.get_action_prob(s)
        q1_new = self.critic1(torch.cat([s, new_a], 1))
        q2_new = self.critic2(torch.cat([s, new_a], 1))
        loss_a = (self.alpha * log_prob - torch.min(q1_new, q2_new)).mean()
        self.opt_actor.zero_grad(); loss_a.backward(); self.opt_actor.step()
        
        for p, pt in zip(self.critic1.parameters(), self.critic1_t.parameters()):
            pt.data.copy_(self.tau * p.data + (1-self.tau) * pt.data)
        for p, pt in zip(self.critic2.parameters(), self.critic2_t.parameters()):
            pt.data.copy_(self.tau * p.data + (1-self.tau) * pt.data)

# ==========================================
# 5. MAIN EXECUTION (SAC)
# ==========================================
if __name__ == "__main__":
    def set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ['PYTHONHASHSEED'] = str(seed)

    script_dir = os.path.dirname(os.path.abspath(__file__))

    for TRIAL in range(2, 6):
        SEED = 42 + (TRIAL - 1)
        set_seed(SEED)

        print(f"\n{'='*60}")
        print(f"Starting SAC | Trial: {TRIAL} | Seed: {SEED}")
        print(f"{'='*60}")

        cfg = Config()
        raw_env = ProductionSystemEnv(cfg)
        env = BinaryActionWrapper(raw_env)

        state_dim = env.state_dim
        action_dim = env.action_dim

        agent = SACAgent(state_dim, action_dim)
        save_dir = os.path.join(script_dir, f"results_sac_trial_{TRIAL}")
        os.makedirs(save_dir, exist_ok=True)
    
        buffer = ReplayBuffer(state_dim, action_dim)
        
        history = []
        
        # --- ADDED: Tracking Variables ---
        best_avg_reward = -float('inf')
        best_ep_reward = -float('inf')
        start_time = time.time()
        
        # Train 
        for ep in range(cfg.TOTAL_EPISODES):
            s = env.reset()
            ep_r = 0
            
            for t in range(cfg.MAX_STEPS):
                if ep < 50: # Warmup
                    a = np.random.uniform(-1, 1, action_dim)
                else:
                    a = agent.select_action(s)
                
                ns, r, d, _ = env.step(a)
                buffer.add(s, a, r, ns, d)
                s = ns
                ep_r += r

            if buffer.size > 2000:
                n_updates = cfg.MAX_STEPS
                for _ in range(n_updates):
                    agent.update(buffer)
            
            history.append(ep_r)
            
            # --- ADDED: Logging & Saving Logic ---
            avg_r = np.mean(history[-100:]) if len(history) >= 100 else np.mean(history)
            
            if ep_r > best_ep_reward:
                best_ep_reward = ep_r
                
            # Save best model logic (only after some initial episodes to stabilize)
            if avg_r > best_avg_reward and ep >= 100:
                best_avg_reward = avg_r
                torch.save(agent.actor_fc.state_dict(), os.path.join(save_dir, "best_actor.pth"))
                torch.save(agent.mean_layer.state_dict(), os.path.join(save_dir, "best_mean.pth"))
                torch.save(agent.log_std_layer.state_dict(), os.path.join(save_dir, "best_log_std.pth"))
            
            if (ep+1) % 100 == 0:
                elapsed = time.time() - start_time
                print(f"Episode {ep+1} | Reward: {ep_r:.1f} | Avg: {avg_r:.1f} | Best Avg: {best_avg_reward:.1f} | Best Ep: {best_ep_reward:.1f} | Time: {elapsed:.0f}s")
        
        # --- SAVE RESULTS & PLOT ---
        
        # 1. Plot Training Curve
        plt.figure(figsize=(10, 5))
        plt.plot(history)
        plt.title(f"SAC Training Reward (Trial {TRIAL})")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, "sac_training_curve.png"))
        plt.close()
        
        # 2. Save Data
        np.save(os.path.join(save_dir, "training_history.npy"), np.array(history))

        torch.save(agent.actor_fc.state_dict(), os.path.join(save_dir, "last_actor.pth"))
        torch.save(agent.mean_layer.state_dict(), os.path.join(save_dir, "last_mean.pth"))
        torch.save(agent.log_std_layer.state_dict(), os.path.join(save_dir, "last_log_std.pth"))

        
        print("\n" + "="*40)
        print("TRAINING FINISHED. STARTING EVALUATION WITH BEST MODEL.")
        print("="*40)
        
        # --- ADDED: Final Undiscounted Evaluation ---
        try:
            agent.actor_fc.load_state_dict(torch.load(os.path.join(save_dir, "best_actor.pth")))
            agent.mean_layer.load_state_dict(torch.load(os.path.join(save_dir, "best_mean.pth")))
            agent.log_std_layer.load_state_dict(torch.load(os.path.join(save_dir, "best_log_std.pth")))
            print("Loaded best model weights.")
        except FileNotFoundError:
            print("No best model found. Using current weights.")
            
        print(f"Evaluating for 1 batch (100 episodes) - UNDISCOUNTED...")
        eval_rewards = []
        
        for _ in range(100):
            s = env.reset()
            er = 0
            for t in range(cfg.MAX_STEPS):
                # No noise for eval (Deterministic)
                a = agent.select_action(s, eval=True)
                s, r, d, _ = env.step(a)
                er += r # Raw reward sum
                
            eval_rewards.append(er)
            
        final_mean = np.mean(eval_rewards)
        final_std = np.std(eval_rewards)
        print(f"\nFinal Undiscounted Mean Reward: {final_mean:.2f} +/- {final_std:.2f}")

        # Save Results text file
        with open(os.path.join(save_dir, "final_performance.txt"), "w") as f:
            f.write(f"Undiscounted Mean: {final_mean}\nStd: {final_std}\n")
            
        print(f"SAC Results saved to {save_dir}")
        print(f"Trial {TRIAL} Done.")

    print(f"\n{'='*60}")
    print("All 5 trials completed!")
    print(f"{'='*60}")