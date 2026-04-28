import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import re
from collections import deque
import networkx as nx
from dashscope import MultiModalConversation
import dashscope
from config import LLM_CONFIG
import os


# ==========================================
# 1. 基础工具：SumTree & PER
# ==========================================
class SumTree:
    data_pointer = 0

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)

    def add(self, priority, data):
        tree_index = self.data_pointer + self.capacity - 1
        self.data[self.data_pointer] = data
        self.update(tree_index, priority)

        self.data_pointer += 1
        if self.data_pointer >= self.capacity:
            self.data_pointer = 0

    def update(self, tree_index, priority):
        change = priority - self.tree[tree_index]
        self.tree[tree_index] = priority

        while tree_index != 0:
            tree_index = (tree_index - 1) // 2
            self.tree[tree_index] += change

    def get_leaf(self, v):
        parent_index = 0
        while True:
            left_child_index = 2 * parent_index + 1
            right_child_index = left_child_index + 1

            if left_child_index >= len(self.tree):
                leaf_index = parent_index
                break

            if v <= self.tree[left_child_index]:
                parent_index = left_child_index
            else:
                v -= self.tree[left_child_index]
                parent_index = right_child_index

        data_index = leaf_index - self.capacity + 1
        return leaf_index, self.tree[leaf_index], self.data[data_index]

    @property
    def total_priority(self):
        return self.tree[0]


class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6, beta_start=0.4, beta_frames=100000):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1
        self.epsilon = 0.01
        self.max_priority = 1.0

    def push(self, state, node, reward, next_state, done):
        transition = (state, node, reward, next_state, done)
        self.tree.add(self.max_priority, transition)

    def sample(self, batch_size):
        batch = []
        idxs = []
        segment = self.tree.total_priority / batch_size
        priorities = []

        beta = min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)
        self.frame += 1

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)

            (idx, p, data) = self.tree.get_leaf(s)

            if data is None or (isinstance(data, (int, float)) and data == 0):
                idx, p, data = self.tree.get_leaf(random.uniform(0, self.tree.total_priority))

            batch.append(data)
            idxs.append(idx)
            priorities.append(p)

        sampling_probabilities = np.array(priorities) / self.tree.total_priority
        is_weights = np.power(self.tree.capacity * sampling_probabilities, -beta)
        if is_weights.max() > 0:
            is_weights /= is_weights.max()
        else:
            is_weights = np.ones_like(is_weights)

        batch_states, batch_nodes, batch_rewards, batch_next_states, batch_dones = zip(*batch)

        return (batch_states, batch_nodes, batch_rewards, batch_next_states, batch_dones), idxs, is_weights

    def update_priorities(self, idxs, td_errors):
        for idx, error in zip(idxs, td_errors):
            p = (np.abs(error) + self.epsilon) ** self.alpha
            self.tree.update(idx, p)
            self.max_priority = max(self.max_priority, p)

    def __len__(self):
        return self.capacity if self.tree.data_pointer == 0 and isinstance(self.tree.data[0],
                                                                           tuple) else self.tree.data_pointer


# ==========================================
# 2. 网络架构：Dueling DQN
# ==========================================
class DuelingDQN(nn.Module):
    def __init__(self, state_dim, hidden_dim=128):
        super(DuelingDQN, self).__init__()
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        features = self.feature_layer(x)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        q_vals = values + (advantages - advantages.mean(dim=1, keepdim=True))
        return q_vals


# ==========================================
# 3. RL 评分器 (纯净 6 维特征版)
# ==========================================
class RLNodeScorer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state_dim = config['state_dim']

        print(
            f"[INFO] RL Scorer initialized on {self.device}. Dim: {self.state_dim} with Prioritized Experience Replay")

        self.q_net = DuelingDQN(self.state_dim, config['hidden_dim']).to(self.device)
        self.target_net = DuelingDQN(self.state_dim, config['hidden_dim']).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=config['learning_rate'])

        self.memory = PrioritizedReplayBuffer(
            capacity=config['buffer_size'],
            alpha=0.6,
            beta_start=0.4
        )

        self.epsilon = config.get('epsilon_start', 1.0)
        self.epsilon_min = 0.1
        self.epsilon_decay = 0.9995
        self.steps = 0

    def get_state_dict(self):
        """提取当前神经网络的权重快照"""
        import copy
        return copy.deepcopy(self.q_net.state_dict())

    def load_state_dict(self, state_dict):
        """将权重快照加载进神经网络"""
        self.q_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(state_dict)
        # 可选：重置探索率，让它在每个新图初期都能稍微探索一下
        self.epsilon = self.config.get('epsilon_start', 1.0)
    def extract_node_features(self, G, target_node, removed_set, community_map, global_stats):
        if target_node not in G:
            return np.zeros(self.state_dim, dtype=np.float32)

        features = []
        deg = G.degree(target_node)
        max_deg = max(1, global_stats.get('max_degree', 1))

        ci_score = 0
        if deg > 1:
            try:
                sum_kj = 0
                for nbr in G.neighbors(target_node):
                    sum_kj += (G.degree(nbr) - 1)
                ci_score = (deg - 1) * sum_kj
            except:
                ci_score = 0
        features.append(np.log1p(ci_score))

        try:
            if deg < 50:
                ego_g = nx.ego_graph(G, target_node, radius=1, center=True)
                if len(ego_g) > 2:
                    bet = nx.betweenness_centrality(ego_g, normalized=True).get(target_node, 0)
                    features.append(bet)
                else:
                    features.append(0.0)
            else:
                features.append(0.0)
        except:
            features.append(0.0)

        max_core = max(1, global_stats.get('max_core', 1))
        core_val = global_stats.get('core_numbers', {}).get(target_node, 0)
        features.append(core_val / max_core)

        init_deg = global_stats.get('initial_degrees', {}).get(target_node, deg)
        features.append((init_deg - deg) / max(1, init_deg))

        cid = community_map.get(target_node, -1)
        if cid != -1 and deg > 0:
            extra = sum(1 for nbr in G.neighbors(target_node) if community_map.get(nbr, -2) != cid)
            features.append(extra / deg)
        else:
            features.append(0.0)

        top_k_r = global_stats.get('top_k_ratio', 0.0)
        ncc_r = global_stats.get('ncc_ratio', 0.0)
        integrity_score = (top_k_r + (1.0 - ncc_r)) / 2.0
        features.append(integrity_score)

        return np.array(features, dtype=np.float32)

    def predict_with_exploration(self, G, nodes, removed_list, community_map, stats):
        removed_set = set(removed_list)
        feats = []
        valid_nodes = []

        for node in nodes:
            f = self.extract_node_features(G, node, removed_set, community_map, stats)
            feats.append(f)
            valid_nodes.append(node)

        if not feats: return {}, False

        t_feats = torch.FloatTensor(np.array(feats)).to(self.device)

        self.q_net.eval()
        with torch.no_grad():
            preds = self.q_net(t_feats).squeeze().cpu().numpy()
            if preds.shape == (): preds = [preds.item()]

        if len(preds) > 0:
            min_p, max_p = np.min(preds), np.max(preds)
            if max_p > min_p:
                preds = (preds - min_p) / (max_p - min_p)

        scores = dict(zip(valid_nodes, preds))

        is_exploring = False
        if random.random() < self.epsilon:
            is_exploring = True
            for n in scores:
                scores[n] += np.random.normal(0, 0.3)

        return scores, is_exploring

    def train_step(self):
        if len(self.memory) < self.config['batch_size']:
            return 0

        batch, idxs, is_weights = self.memory.sample(self.config['batch_size'])
        states, _, rewards, next_states, dones = batch

        b_states = torch.FloatTensor(np.array(list(states))).to(self.device)
        b_rewards = torch.FloatTensor(np.array(list(rewards))).to(self.device).unsqueeze(1)
        b_next = torch.FloatTensor(np.array(list(next_states))).to(self.device)
        b_dones = torch.BoolTensor(np.array(list(dones))).to(self.device).unsqueeze(1)
        b_weights = torch.FloatTensor(is_weights).to(self.device).unsqueeze(1)

        self.q_net.train()
        curr_q = self.q_net(b_states)

        with torch.no_grad():
            next_q = self.target_net(b_next)
            target_q = b_rewards + (self.config['gamma'] * next_q * (~b_dones))

        td_errors = torch.abs(curr_q - target_q).detach().cpu().numpy()
        self.memory.update_priorities(idxs, td_errors.flatten())

        element_wise_loss = nn.SmoothL1Loss(reduction='none')(curr_q, target_q)
        loss = (element_wise_loss * b_weights).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
        self.optimizer.step()

        self.steps += 1
        if self.steps % self.config['target_update_freq'] == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return loss.item()


# ==========================================
# 4. LLM 接口 (集成 ZOOM 与 多轮对话)
# ==========================================
class LLMInterface:
    def __init__(self, config=None):
        self.config = config or LLM_CONFIG
        api_key = self.config.get('api_key') or os.getenv("DASHSCOPE_API_KEY")
        if api_key:
            dashscope.api_key = api_key
        else:
            print("[WARN] DASHSCOPE_API_KEY is not set. LLM API calls will fail until it is configured.")
        self.rl_scorer = RLNodeScorer(self.config['rl_config']) if self.config['enable_rl'] else None

    def rl_enhanced_query(self, G_orig, G_curr, img_path, labeled_nodes, removed_nodes, budget, comm_map,
                          is_endgame=False, visualizer=None, zoom_dir=""):  # <=== 这里
        phase_str = "ENDGAME (Micro-Surgery)" if is_endgame else "NORMAL"
        print(f"[INFO] Analyzing with LLM (Phase: {phase_str})... Budget: {budget}")

        max_deg = max([d for n, d in G_curr.degree()], default=1)
        stats = {
            'max_degree': max_deg,
            'initial_degrees': {n: G_orig.degree(n) for n in labeled_nodes}
        }

        rl_scores = {}
        if self.rl_scorer:
            if G_curr.number_of_nodes() > 0:
                comps = list(nx.connected_components(G_curr))
                top_k_sum = sum(len(c) for c in sorted(comps, key=len, reverse=True)[:10])
                top_k_ratio = top_k_sum / G_orig.number_of_nodes()
                ncc_ratio = len(comps) / G_orig.number_of_nodes()
            else:
                top_k_ratio = 0
                ncc_ratio = 1.0

            temp_stats = stats.copy()
            temp_stats['top_k_ratio'] = top_k_ratio
            temp_stats['ncc_ratio'] = ncc_ratio
            temp_stats['core_numbers'] = {}

            rl_scores, _ = self.rl_scorer.predict_with_exploration(
                G_curr, list(labeled_nodes), removed_nodes, comm_map, temp_stats
            )

        prompt = self._build_prompt(rl_scores, budget, labeled_nodes, is_endgame)

        # 1. 初始化对话历史
        messages = [
            {'role': 'user', 'content': [
                {'image': f'file://{img_path}'},
                {'text': prompt}
            ]}
        ]

        llm_selected = []
        prune_requested = False
        zoom_budget = 2
        zoom_count = 0

        # 2. 多轮视觉推理循环
        while True:
            try:
                resp = MultiModalConversation.call(model=self.config['model_name'], messages=messages)
                if resp.status_code == 200:
                    content = resp.output.choices[0].message.content[0]['text']
                    print(f"\n✨ [DEBUG-LLM] {content.strip()}")

                    # 检查大模型是否请求了 ZOOM
                    if "ZOOM" in content.upper() and zoom_count < zoom_budget and visualizer:
                        try:
                            action_part = content.split("Action:")[1] if "Action:" in content else content
                            zoom_ids = [int(x) for x in re.findall(r'\b\d+\b', action_part)]


                            if zoom_ids:
                                target_node = zoom_ids[0]

                                # 🌟 智能命名：结合原图的名字(包含ep和round)来命名放大图，防止不同回合覆盖
                                base_img_name = os.path.basename(img_path).replace('.png', '')
                                zoom_filename = f"{base_img_name}_zoomed_node_{target_node}_step{zoom_count}.png"
                                zoom_img_path = os.path.join(zoom_dir, zoom_filename)

                                success = visualizer.save_zoomed_subgraph(G_curr, target_node, zoom_img_path,
                                                                          radius=2, comm_map=comm_map)



                                if success:
                                    print(
                                        f"\n🔍 [LLM REQUESTED ZOOM] Generating local view & topology data for node {target_node}...")

                                    # ==========================================
                                    # 🌟 核心新增：提取局部拓扑文本字典 (Text-Assisted Topology)
                                    # ==========================================
                                    ego_g = nx.ego_graph(G_curr, target_node, radius=2)
                                    topology_lines = []
                                    # 按度数从大到小排序，优先展示局部最核心的节点
                                    sorted_ego_nodes = sorted(ego_g.nodes(), key=lambda x: ego_g.degree(x),
                                                              reverse=True)

                                    # 限制最多输出 15 个节点的连接，防止早期大块导致 Token 爆炸
                                    for n in sorted_ego_nodes[:15]:
                                        neighbors = list(ego_g.neighbors(n))
                                        topology_lines.append(f"- Node {n} connects to: {neighbors}")

                                    if len(sorted_ego_nodes) > 15:
                                        topology_lines.append(
                                            "... (Showing top 15 highest-degree nodes in this local area)")

                                    topology_text = "\n".join(topology_lines)
                                    # ==========================================

                                    messages.append({'role': 'assistant', 'content': content})

                                    # 构造图文并茂的追问 Prompt
                                    follow_up_text = (
                                        f"Here is the 2-hop zoomed-in view of node {target_node}.\n"
                                        f"Because visual overlap might still occur, here is the exact mathematical connection data for this local cluster:\n\n"
                                        f"[Local Topology Data]\n"
                                        f"{topology_text}\n\n"
                                        f"Combine the visual image with this exact connection data to identify the true central pivot.\n"
                                        f"Now, provide your final action (ZOOM or REMOVE)."
                                    )

                                    messages.append({'role': 'user', 'content': [
                                        {'image': f'file://{zoom_img_path}'},
                                        {'text': follow_up_text}
                                    ]})
                                    zoom_count += 1
                                    continue
                                else:
                                    messages.append({'role': 'assistant', 'content': content})
                                    messages.append({'role': 'user',
                                                     'content': "Node not found or error zooming. Please REMOVE directly."})
                                    continue
                        except Exception as e:
                            print(f"[DEBUG] Error during ZOOM extraction: {e}")
                            pass  # 解析失败则回退到直接 REMOVE

                    # 执行 REMOVE 或 预算耗尽
                    action_part = content.split("Action:")[1] if "Action:" in content else content
                    llm_selected = [int(x) for x in re.findall(r'\b\d+\b', action_part)]
                    llm_selected = [n for n in llm_selected if n in G_curr]
                    break

                else:
                    print(f"[ERROR] API Error: {resp.code}")
                    break
            except Exception as e:
                print(f"[ERROR] LLM Multi-turn Failed: {e}")
                break

        overlap_count = 0
        overlap_rate = 0.0
        if rl_scores and llm_selected:
            sorted_rl = sorted(rl_scores.keys(), key=lambda x: rl_scores[x], reverse=True)
            rl_top_k = set(sorted_rl[:budget])
            llm_set = set(llm_selected)
            intersection = llm_set.intersection(rl_top_k)
            overlap_count = len(intersection)
            overlap_rate = overlap_count / budget if budget > 0 else 0.0
            print(f"[METRIC] Overlap: {overlap_count}/{budget} (Rate: {overlap_rate:.2f})")

        extra_info = {
            'rl_scores': rl_scores,
            'prune_requested': prune_requested,
            'overlap_rate': overlap_rate
        }

        return self._merge_selection(llm_selected, rl_scores, budget, G_curr), extra_info

    def _build_prompt(self, scores, budget, labeled_nodes=None, is_endgame=False):
        if scores:
            top_k_detail = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:10]
            advice_text = "RL Agent Threat Assessment:\n" + "\n".join(
                [f"- Node {n} (Score: {s:.2f})" for n, s in top_k_detail])
        else:
            if labeled_nodes:
                top_candidates = list(labeled_nodes)[:15]
                advice_text = "Available visual candidates:\n" + "\n".join([f"- Node {n}" for n in top_candidates])
            else:
                advice_text = "No pre-filtered candidates available. Scan the entire image."

        # 提取公共的输出要求模块 (加入 ZOOM 机制)
        output_req = (
            f"[Output Requirements]\n"
            f"You have TWO options. Choose ONLY ONE:\n"
            f"Option A (Need more detail): If the image is too cluttered to confidently identify the target, request a zoomed-in view of a specific node's neighborhood. (Max 2 zooms per round).\n"
            f"-> Format: 'Action: ZOOM node: [id]'\n\n"
            f"Option B (Confident to strike): Execute the removal.\n"
            f"-> Format: 'Action: REMOVE nodes: [id1, id2, ...]'\n\n"
            f"Provide a brief visual justification before your action.\n"
            f"**Analysis**: [Your reasoning]\n"
            f"**Action**: [ZOOM or REMOVE command]\n"
        )

        if not is_endgame:
            prompt = (
                f"Objective: Network Dismantling. Maximize the number of disconnected components (NCC) by removing exactly {budget} node(s).\n\n"
                f"[Visual Mapping Protocol]\n"
                f"- Node Colors: Indicate community affiliation. Same color = same community.\n"
                f"- Edges: Sparse lines connecting different colored clusters indicate structural bridges.\n"
                f"- Labels: Only nodes with numeric labels are valid targets.\n\n"
                f"[Tactical Directives]\n"
                f"1. Bridge Hunting: Prioritize nodes that serve as the sole connection between two distinct color clusters.\n"
                f"2. Hub Disruption: If a single color cluster is overwhelmingly large, target its central hub.\n"
                f"3. Constraint: Never select leaf nodes (degree=1).\n\n"
                f"[Intelligence Integration]\n"
                f"{advice_text}\n"
                f"Note: The RL scores indicate mathematical vulnerability. You must visually cross-reference these candidates. Select them only if they visibly function as bridges or hubs.\n\n"
                f"{output_req}"
            )
        else:
            prompt = (
                f"Objective: Micro-Surgery Phase. The macroscopic network has collapsed into fragmented clusters. Remove exactly {budget} node(s) to further shatter these remnants.\n\n"
                f"[Tactical Directives]\n"
                f"1. Target Dense Blobs: Due to high fragmentation, remaining structures visually collapse into tight, overlapping clusters. Locate these dense, multi-colored blobs and target the central labeled node.\n"
                f"2. Ignore Pairs: Do not target fragments containing only 2 nodes. Removing them yields zero structural gain.\n\n"
                f"[Intelligence Integration]\n"
                f"{advice_text}\n"
                f"Note: Visual clutter is high in this phase. The RL agent has pre-filtered these candidates ensuring they belong to fragments of size >= 3. Rely heavily on this list, verify their central position in a blob, and execute.\n\n"
                f"{output_req}"
            )
        return prompt

    def _merge_selection(self, llm_nodes, rl_scores, budget, G_curr=None):
        final_list = []
        seen = set()

        for n in llm_nodes:
            valid_selection = False
            if rl_scores:
                if n in rl_scores: valid_selection = True
            else:
                valid_selection = True

            if valid_selection and n not in seen:
                final_list.append(n)
                seen.add(n)

            if len(final_list) >= budget: break

        if len(final_list) < budget and rl_scores:
            sorted_rl = sorted(rl_scores.keys(), key=lambda x: rl_scores[x], reverse=True)
            for n in sorted_rl:
                if n not in seen:
                    final_list.append(n)
                    seen.add(n)
                    if len(final_list) >= budget: break

        if len(final_list) < budget and not rl_scores and G_curr is not None:
            degrees = dict(G_curr.degree())
            sorted_deg = sorted(degrees.keys(), key=degrees.get, reverse=True)
            for n in sorted_deg:
                if n not in seen:
                    final_list.append(n)
                    seen.add(n)
                if len(final_list) >= budget: break

        return final_list[:budget]
