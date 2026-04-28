import networkx as nx
import networkx.algorithms.community as nx_comm
from typing import List, Tuple, Dict
from config import PREPROCESSING_CONFIG, FUSION_CONFIG


class NetworkPreprocessor:
    def __init__(self, config=None):
        self.config = config or PREPROCESSING_CONFIG
        self.fusion_config = FUSION_CONFIG

    def preprocess_graph(self, G: nx.Graph) -> Tuple[nx.Graph, Dict]:
        print(f"[INFO] Preprocessing graph: {G.number_of_nodes()} nodes")

        if self.config.get('enable_fusion', True):
            try:
                G_processed, fusion_map = self.apply_node_fusion(G)
                print(f"[INFO] Fusion complete. Mapped {len(fusion_map)} nodes.")
            except Exception as e:
                print(f"[WARN] Fusion failed: {e}. Skipping.")
                G_processed = G.copy()
                fusion_map = {}
        else:
            G_processed = G.copy()
            fusion_map = {}

        return G_processed, {'original': G.number_of_nodes(), 'final': G_processed.number_of_nodes()}

    def detect_communities(self, G: nx.Graph) -> List[List[str]]:
        """检测并合并社区"""
        try:
            raw = list(nx_comm.louvain_communities(G, seed=42))
        except AttributeError:
            raw = list(nx_comm.greedy_modularity_communities(G))

        communities = [list(c) for c in raw]
        return self._merge_communities(G, communities, self.config['target_communities'])

    def _merge_communities(self, G, communities, target_num):
        """合并小社区逻辑"""
        communities = list(communities)
        node_to_comm = {n: i for i, c in enumerate(communities) for n in c}

        while len(communities) > target_num:
            # 找最小社区
            smallest_idx = min(range(len(communities)), key=lambda i: len(communities[i]))
            smallest_nodes = communities[smallest_idx]

            # 计算连接强度
            neighbor_counts = {}
            for u in smallest_nodes:
                for v in G.neighbors(u):
                    if node_to_comm.get(v) != smallest_idx:
                        nid = node_to_comm.get(v)
                        if nid is not None:
                            neighbor_counts[nid] = neighbor_counts.get(nid, 0) + 1

            if not neighbor_counts:
                # 孤立社区，随机合并给最大的
                candidates = [i for i in range(len(communities)) if i != smallest_idx]
                if not candidates: break
                target_idx = max(candidates, key=lambda i: len(communities[i]))
            else:
                target_idx = max(neighbor_counts, key=neighbor_counts.get)

            # 合并
            communities[target_idx].extend(smallest_nodes)
            del communities[smallest_idx]
            # 重建映射 (优化点：可以只更新变动部分，这里为了逻辑清晰重写)
            node_to_comm = {n: i for i, c in enumerate(communities) for n in c}

        return communities

    def calculate_bridge_scores(self, G, communities):
        """计算桥接支持度分数 (还原完整逻辑)"""
        node_to_comm = {n: i for i, c in enumerate(communities) for n in c}
        scores_raw = {}

        # 识别桥接节点
        bridge_nodes = set()
        for u, v in G.edges():
            if node_to_comm.get(u) != node_to_comm.get(v):
                bridge_nodes.add(u)
                bridge_nodes.add(v)

        for node in G.nodes():
            cid = node_to_comm.get(node)
            if cid is None: continue

            ext_deg = sum(1 for n in G.neighbors(node) if node_to_comm.get(n) != cid)
            intra_deg = G.degree(node) - ext_deg
            bridge_support = sum(1 for n in G.neighbors(node) if n in bridge_nodes)

            scores_raw[node] = {'ext': ext_deg, 'intra': intra_deg, 'supp': bridge_support}

        # 归一化并加权
        alpha, gamma = self.fusion_config['alpha'], self.fusion_config['gamma']
        final_scores = {}

        # 简单最大值归一化
        max_vals = {'ext': 1, 'intra': 1, 'supp': 1}
        for k in max_vals:
            vals = [v[k] for v in scores_raw.values()]
            if vals: max_vals[k] = max(vals) or 1

        for node, v in scores_raw.items():
            norm_ext = v['ext'] / max_vals['ext']
            norm_intra = v['intra'] / max_vals['intra']
            norm_supp = v['supp'] / max_vals['supp']
            final_scores[node] = norm_ext + alpha * norm_supp + gamma * norm_intra

        return final_scores

    def apply_node_fusion(self, G_original):
        """基于重要性的节点融合"""
        G = G_original.copy()
        communities = self.detect_communities(G)
        scores = self.calculate_bridge_scores(G, communities)
        fusion_map = {}

        threshold = 0.5 - self.config['fusion_ratio']

        for comm in communities:
            if len(comm) <= 2: continue

            # 区分核心与边缘
            comm_nodes = sorted(comm, key=lambda n: scores.get(n, 0), reverse=True)
            core_size = max(1, int(len(comm) * self.fusion_config['core_ratio']))
            cores = comm_nodes[:core_size]

            # 融合低分节点
            for node in comm_nodes[core_size:]:
                if scores.get(node, 0) < threshold:
                    # 找最近的核心
                    best_core = None
                    min_dist = float('inf')
                    for c in cores:
                        try:
                            d = nx.shortest_path_length(G, node, c)
                            if d < min_dist:
                                min_dist = d
                                best_core = c
                        except:
                            continue

                    if best_core:
                        # 转移边
                        for nbr in list(G.neighbors(node)):
                            if nbr != best_core and not G.has_edge(best_core, nbr):
                                G.add_edge(best_core, nbr)
                        G.remove_node(node)
                        fusion_map[node] = best_core

        return G, fusion_map