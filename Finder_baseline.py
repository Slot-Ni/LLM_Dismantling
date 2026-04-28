import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import networkx as nx
import numpy as np
import random
from collections import deque
import os
import json
import matplotlib.pyplot as plt


# ==========================================
# 1. 核心模型: FINDER Encoder-Decoder
# ==========================================
class FinderGraphSAGE(nn.Module):
    """
    FINDER 的核心网络结构：
    输入：图结构 (Adj) + 节点特征 (Degree)
    输出：每个节点的 Q 值 (代表移除该节点的长期收益)
    """

    def __init__(self, embedding_dim=64):
        super(FinderGraphSAGE, self).__init__()

        # --- Encoder (GraphSAGE-like) ---
        # Layer 1
        self.w1 = nn.Linear(2, embedding_dim)  # 输入特征: [归一化度数, 1]
        self.p1 = nn.Linear(embedding_dim, embedding_dim)

        # Layer 2
        self.w2 = nn.Linear(2 * embedding_dim, embedding_dim)
        self.p2 = nn.Linear(embedding_dim, embedding_dim)

        # --- Decoder (Q-Function) ---
        # 输入: 节点嵌入 + 全图嵌入 -> Q值
        self.q_l1 = nn.Linear(2 * embedding_dim, 128)
        self.q_l2 = nn.Linear(128, 64)
        self.q_out = nn.Linear(64, 1)

    def embed_and_predict(self, adj, degrees, device):
        """
        前向传播：计算所有节点的 Q 值
        adj: (N, N) 归一化邻接矩阵
        degrees: (N, 1) 归一化度数
        """
        N = adj.shape[0]

        # 1. 初始特征构建
        ones = torch.ones(N, 1).to(device)
        input_feat = torch.cat([degrees, ones], dim=1)  # (N, 2)

        # 2. 第一层卷积
        h1_self = self.w1(input_feat)
        h1_agg = torch.mm(adj, h1_self)  # 聚合邻居
        h1 = F.relu(h1_self + self.p1(h1_agg))

        # 3. 第二层卷积
        h2_self = torch.cat([h1_self, h1], dim=1)
        h2_map = self.w2(h2_self)
        h2_agg = torch.mm(adj, h1)
        embeddings = F.relu(h2_map + self.p2(h2_agg))  # (N, 64) -> 节点嵌入

        # 4. 全图嵌入 (Max Pooling)
        # FINDER 认为全图状态是所有节点状态的最大值
        global_emb = torch.max(embeddings, dim=0, keepdim=True)[0]  # (1, 64)
        global_emb = global_emb.expand(N, -1)  # 广播到每个节点

        # 5. 预测 Q 值
        # 拼接 (节点嵌入, 全图嵌入)
        cat_emb = torch.cat([embeddings, global_emb], dim=1)  # (N, 128)

        x = F.relu(self.q_l1(cat_emb))
        x = F.relu(self.q_l2(x))
        q_values = self.q_out(x)  # (N, 1)

        return q_values.squeeze()


# ==========================================
# 2. n-step 经验回放池
# ==========================================
class NStepReplayBuffer:
    def __init__(self, capacity, n_step=5, gamma=0.99):
        self.capacity = capacity
        self.n_step = n_step
        self.gamma = gamma
        self.memory = []
        self.position = 0
        self.n_step_buffer = deque(maxlen=n_step)

    def add(self, state, action, reward, next_state, done):
        self.n_step_buffer.append((state, action, reward, next_state, done))

        # 当缓冲区攒够 n 步，或者遇到 done 时，计算 n-step reward 并存储
        if len(self.n_step_buffer) == self.n_step:
            self._process_n_step()

        if done:
            while len(self.n_step_buffer) > 0:
                self._process_n_step()
                self.n_step_buffer.popleft()

    def _process_n_step(self):
        # 计算折扣回报 R = r0 + gamma*r1 + gamma^2*r2 ...
        R = 0
        for i, (_, _, r, _, _) in enumerate(self.n_step_buffer):
            R += r * (self.gamma ** i)

        s0, a0, _, _, _ = self.n_step_buffer[0]
        _, _, _, s_end, d_end = self.n_step_buffer[-1]
        self._store(s0, a0, R, s_end, d_end)

    def _store(self, state, action, reward, next_state, done):
        if len(self.memory) < self.capacity:
            self.memory.append(None)
        self.memory[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


# ==========================================
# 3. 训练环境
# ==========================================
class FinderEnv:
    def __init__(self):
        self.g_list = []
        self.current_g = None

    def generate_train_graphs(self, num_graphs=100):
        print(f"[FINDER] Generating {num_graphs} synthetic training graphs (BA model)...")
        self.g_list = []
        for _ in range(num_graphs):
            # 随机生成 30-50 个节点的图用于训练
            n = random.randint(30, 50)
            m = 4
            g = nx.barabasi_albert_graph(n, m)
            self.g_list.append(g)

    def reset(self):
        self.current_g = random.choice(self.g_list).copy()
        self.initial_size = self.current_g.number_of_nodes()
        return self._get_state_matrix(self.current_g)

    def _get_state_matrix(self, g):
        # 转为 Tensor
        adj = nx.adjacency_matrix(g).todense()
        adj = torch.FloatTensor(adj)
        # Row-normalize
        row_sum = torch.sum(adj, dim=1) + 1e-10
        adj = adj / row_sum.unsqueeze(1)
        # Normalized Degrees
        degs = torch.sum(adj, dim=1).unsqueeze(1)
        degs = degs / (torch.max(degs) + 1e-10)
        return adj, degs, list(g.nodes())

    def step(self, action_node):
        if action_node in self.current_g:
            self.current_g.remove_node(action_node)

        if self.current_g.number_of_nodes() > 0:
            lcc = len(max(nx.connected_components(self.current_g), key=len))
        else:
            lcc = 0

        # Reward 设计：最小化 LCC 积分 -> 每步 Reward = - (当前LCC / 初始大小)
        # 这样累积 Reward 最大化 等同于 LCC 曲线下面积最小化
        reward = -(lcc / self.initial_size)

        # 结束条件：图空了，或者 LCC 已经很小
        done = (self.current_g.number_of_nodes() == 0) or (lcc <= 1)

        next_state = self._get_state_matrix(self.current_g) if not done else (None, None, None)
        return next_state, reward, done


# ==========================================
# 4. Agent 主逻辑
# ==========================================
class FinderBaseline:
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"[FINDER] Initializing on device: {self.device}")

        self.policy_net = FinderGraphSAGE().to(self.device)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=0.001)
        self.memory = NStepReplayBuffer(capacity=5000, n_step=3)
        self.env = FinderEnv()

    def train(self, episodes=500):
        self.env.generate_train_graphs()
        epsilon = 1.0
        print(f"[FINDER] Starting training for {episodes} episodes...")

        loss_hist = []

        for epi in range(episodes):
            adj, degs, mapping = self.env.reset()

            while True:
                # Epsilon-Greedy Action
                if random.random() < epsilon:
                    idx = random.randint(0, len(mapping) - 1)
                else:
                    self.policy_net.eval()
                    with torch.no_grad():
                        q = self.policy_net.embed_and_predict(
                            adj.to(self.device), degs.to(self.device), self.device
                        )
                        idx = torch.argmax(q).item()

                # Execution
                node = mapping[idx]
                (n_adj, n_degs, n_map), reward, done = self.env.step(node)

                # Store (CPU tensors to save VRAM)
                self.memory.add((adj, degs), idx, reward, (n_adj, n_degs) if not done else None, done)

                # Learn
                if len(self.memory) > 64:
                    loss = self._learn_step(batch_size=32)
                    loss_hist.append(loss)

                if done: break
                adj, degs, mapping = n_adj, n_degs, n_map

            # Decay exploration
            if epsilon > 0.05: epsilon *= 0.995

            if (epi + 1) % 50 == 0:
                avg_l = sum(loss_hist[-50:]) / 50 if loss_hist else 0
                print(f"Episode {epi + 1} | Loss: {avg_l:.4f} | Epsilon: {epsilon:.2f}")

    def _learn_step(self, batch_size):
        self.policy_net.train()
        batch = self.memory.sample(batch_size)
        total_loss = 0

        # 简单处理变长图 Batch：逐个计算梯度累积
        self.optimizer.zero_grad()
        for (s_a, s_d), idx, r, s_next, done in batch:
            # Current Q
            q_all = self.policy_net.embed_and_predict(s_a.to(self.device), s_d.to(self.device), self.device)
            q_pred = q_all[idx]

            # Target Q
            q_target = r
            if not done:
                n_a, n_d = s_next
                with torch.no_grad():
                    q_next = self.policy_net.embed_and_predict(n_a.to(self.device), n_d.to(self.device), self.device)
                    q_target += (0.99 ** 3) * torch.max(q_next).item()  # gamma^n_step

            loss = F.mse_loss(q_pred, torch.tensor(q_target).to(self.device))
            loss.backward()
            total_loss += loss.item()

        self.optimizer.step()
        return total_loss / batch_size

    def evaluate(self, G_target):
        print(f"\n[FINDER] Evaluating on target graph ({G_target.number_of_nodes()} nodes)...")
        self.policy_net.eval()
        G_curr = G_target.copy()
        removed = []
        lcc_hist = [len(max(nx.connected_components(G_curr), key=len))]

        while G_curr.number_of_nodes() > 0:
            # 准备数据
            adj = nx.adjacency_matrix(G_curr).todense()
            adj = torch.FloatTensor(adj)
            row_sum = torch.sum(adj, dim=1) + 1e-10
            adj = adj / row_sum.unsqueeze(1)
            degs = torch.sum(adj, dim=1).unsqueeze(1)
            degs = degs / (torch.max(degs) + 1e-10)
            mapping = list(G_curr.nodes())

            # 预测
            with torch.no_grad():
                q = self.policy_net.embed_and_predict(adj.to(self.device), degs.to(self.device), self.device)

            # 贪婪选择
            best_idx = torch.argmax(q).item()
            node = mapping[best_idx]

            # 移除
            G_curr.remove_node(node)
            removed.append(node)

            # 记录
            if G_curr.number_of_nodes() > 0:
                lcc = len(max(nx.connected_components(G_curr), key=len))
            else:
                lcc = 0
            lcc_hist.append(lcc)

            # 进度条效果
            if len(removed) % 20 == 0:
                print(f"\rRemoved: {len(removed)} | LCC: {lcc}", end="")

            if lcc <= 0.01 * G_target.number_of_nodes():
                break

        print("\nDismantling Complete.")
        return removed, lcc_hist


# ==========================================
# 5. 主程序入口 (含绘图与保存)
# ==========================================
if __name__ == "__main__":
    # 1. 训练 Baseline
    finder = FinderBaseline()
    finder.train(episodes=500)

    # 2. 加载数据
    print("\n--- Loading Real Data ---")
    try:
        # 尝试加载 Facebook 数据
        data = np.load('data/facebook_adj_matrix.npz')
        adj_real = data['adj_matrix']
        G_real = nx.from_numpy_array(adj_real)
        print(f"Loaded Real Graph: {G_real.number_of_nodes()} nodes.")
    except Exception as e:
        print(f"Load failed ({e}), creating synthetic graph for testing.")
        G_real = nx.barabasi_albert_graph(200, 4)

    # 3. 评估
    removed_nodes, lcc_history = finder.evaluate(G_real)

    # 4. 数据处理
    N = G_real.number_of_nodes()
    normalized_lcc = [x / N for x in lcc_history]
    fraction_removed = [i / N for i in range(len(normalized_lcc))]

    # 5. 保存结果 (JSON)
    results = {
        "method": "FINDER_Baseline",
        "initial_nodes": N,
        "removed_count": len(removed_nodes),
        "fraction_removed": fraction_removed,
        "normalized_lcc": normalized_lcc,
        "removed_ids": [int(n) for n in removed_nodes]
    }

    save_dir = "results"
    if not os.path.exists(save_dir): os.makedirs(save_dir)
    save_path = os.path.join(save_dir, "finder_baseline_results.json")

    with open(save_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"[Success] Results saved to: {save_path}")

    # 6. 绘图 (Visualization)
    plt.figure(figsize=(10, 6))
    plt.plot(fraction_removed, normalized_lcc, label='FINDER (Baseline)', color='red', linewidth=2)
    plt.title(f'Network Dismantling Baseline (N={N})')
    plt.xlabel('Fraction of Nodes Removed')
    plt.ylabel('Normalized LCC Size')
    plt.grid(True, alpha=0.3)
    plt.legend()

    img_path = os.path.join(save_dir, "finder_baseline_curve.png")
    plt.savefig(img_path)
    print(f"[Success] Plot saved to: {img_path}")
    plt.show()