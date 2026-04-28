import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import random
import pandas as pd
import seaborn as sns
from tqdm import tqdm
import networkx.algorithms.community as nx_comm

from llm_interface import RLNodeScorer
from config import LLM_CONFIG

# 设置字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


class TemporalFeatureAnalyzer:
    def __init__(self, model_path, config=None):
        self.config = config or LLM_CONFIG
        self.device = torch.device("cpu")

        print(f"[INIT] Loading RL model from: {model_path}")
        self.scorer = RLNodeScorer(self.config['rl_config'])
        self.scorer.device = self.device
        self.scorer.q_net.to(self.device)
        self.scorer.target_net.to(self.device)

        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=self.device)
            self.scorer.q_net.load_state_dict(state_dict)
            self.scorer.q_net.eval()
        else:
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.feature_names = [
            "F1: Collective Influence (CI)",
            "F2: Bridging Coefficient",
            "F3: Ego-Betweenness",
            "F4: Coreness",
            "F5: Normalized Degree",
            "F6: Degree Drop (Dynamic)",
            "F7: External Conn Ratio",
            "F8: Struct Integrity (Phase)"  # 改个名，强调它是阶段特征
        ]

    def generate_temporal_data(self, graph_file, stages=5):
        """
        [核心逻辑] 生成跨越多个时间阶段的混合数据
        stages=5 意味着会采集 [0%, 5%, 10%, 15%, 20%] 五个阶段的数据混合在一起
        """
        print(f"[INFO] Loading graph: {graph_file}...")
        try:
            G_orig = nx.read_adjlist(graph_file, comments='#', nodetype=int)
        except:
            data = np.load(graph_file, allow_pickle=True)
            adj = data['adj_matrix'] if 'adj_matrix' in data else data[data.files[0]]
            import scipy.sparse
            if scipy.sparse.issparse(adj): adj = adj.toarray()
            G_orig = nx.from_numpy_array(adj)

        G_orig = nx.Graph(G_orig)
        G_orig.remove_edges_from(nx.selfloop_edges(G_orig))

        initial_degrees = dict(G_orig.degree())
        total_nodes = G_orig.number_of_nodes()

        all_samples = []

        # 定义要采样的几个关键节点（进度百分比）
        # 我们混合了不同阶段的图，这样 F8 就有了方差！
        ratios = np.linspace(0, 0.25, stages)

        print(f"[TIMELINE] Simulating attack timeline: {ratios}")

        for r in ratios:
            # 1. 制造对应的历史时刻
            G_curr = G_orig.copy()
            num_remove = int(total_nodes * r)

            # 模拟：随机移除（或者你可以改为移除度数最高的，模拟真实攻击）
            # 这里为了简单和多样性，使用随机移除
            if num_remove > 0:
                removals = random.sample(list(G_curr.nodes()), num_remove)
                G_curr.remove_nodes_from(removals)
            else:
                removals = []

            # 2. 计算该时刻的全局状态 (这是 F8 变化的关键)
            try:
                comms = nx_comm.louvain_communities(G_curr, seed=42)
                comm_map = {n: i for i, c in enumerate(comms) for n in c}
            except:
                comm_map = {}

            comps = list(nx.connected_components(G_curr))
            if len(comps) > 0:
                top_k_sum = sum(len(c) for c in sorted(comps, key=len, reverse=True)[:10])
                top_k_ratio = top_k_sum / total_nodes
                ncc_ratio = len(comps) / total_nodes
            else:
                top_k_ratio = 0
                ncc_ratio = 1.0

            # F8 的值在每一轮循环里都会变！
            integrity = (top_k_ratio + (1.0 - ncc_ratio)) / 2.0
            print(f"   -> Stage {r * 100:.0f}%: Integrity(F8) = {integrity:.4f}")

            stats = {
                'max_degree': max([d for n, d in G_curr.degree()], default=1),
                'initial_degrees': initial_degrees,
                'core_numbers': nx.core_number(G_curr),
                'max_core': 1,  # 简化计算
                'top_k_ratio': top_k_ratio,
                'ncc_ratio': ncc_ratio
            }
            stats['max_core'] = max(stats['core_numbers'].values()) if stats['core_numbers'] else 1

            # 3. 采样该阶段的节点特征
            # 每个阶段只采 500 个样本，避免数据量过大
            curr_nodes = list(G_curr.nodes())
            if len(curr_nodes) > 500:
                curr_nodes = random.sample(curr_nodes, 500)

            for node in curr_nodes:
                feat = self.scorer.extract_node_features(G_curr, node, set(removals), comm_map, stats)
                all_samples.append(feat)

        return np.array(all_samples)

    def compute_importance(self, X_data):
        print(f"\n[ANALYSIS] Computing importance on mixed temporal dataset ({X_data.shape[0]} samples)...")
        X_tensor = torch.FloatTensor(X_data).to(self.device)

        with torch.no_grad():
            baseline_preds = self.scorer.q_net(X_tensor).numpy()

        importances = {}
        for i in range(X_data.shape[1]):
            X_perm = X_data.copy()
            # 打乱时，我们会把“Phase A图里的F8”换给“Phase B图里的节点”
            # 这会导致模型对局势产生误判，从而产生预测误差
            np.random.shuffle(X_perm[:, i])

            X_perm_tensor = torch.FloatTensor(X_perm).to(self.device)
            with torch.no_grad():
                perm_preds = self.scorer.q_net(X_perm_tensor).numpy()

            diff = np.mean(np.abs(perm_preds - baseline_preds))
            importances[self.feature_names[i]] = diff

        return importances

    def plot(self, importances):
        df = pd.DataFrame(list(importances.items()), columns=['Feature', 'Importance'])
        df = df.sort_values(by='Importance', ascending=False)

        print("\n=== ⏳ Temporal Feature Importance Ranking ===")
        print(df)

        plt.figure(figsize=(10, 6))
        sns.barplot(x='Importance', y='Feature', data=df, hue='Feature', legend=False, palette='magma')
        plt.title('Feature Importance across Full Dismantling Lifecycle\n(Mixed phases: 0% -> 25%)')
        plt.xlabel('Impact on Prediction (MAE)')
        plt.tight_layout()
        plt.savefig('feature_importance_temporal.png', dpi=300)
        print("[PLOT] Saved to feature_importance_temporal.png")


if __name__ == "__main__":
    # 修改为你的模型路径
    MODEL_PATH = "models/facebook_adj_matrix/rl_model_ep4.pth"
    GRAPH_FILE = "data/facebook_adj_matrix.npz"

    try:
        analyzer = TemporalFeatureAnalyzer(MODEL_PATH)
        # 生成跨越 0%~25% 的 6 个阶段的混合数据
        X_data = analyzer.generate_temporal_data(GRAPH_FILE, stages=6)
        scores = analyzer.compute_importance(X_data)
        analyzer.plot(scores)
    except Exception as e:
        print(f"Error: {e}")