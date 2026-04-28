"""
网络预处理模块：社区检测、节点融合等
"""
import networkx as nx
import networkx.algorithms.community as nx_comm
from typing import List, Tuple, Dict, Any
from config import PREPROCESSING_CONFIG, FUSION_CONFIG


class NetworkPreprocessor:
    """网络预处理器：负责社区检测、节点融合等操作"""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or PREPROCESSING_CONFIG
        self.fusion_config = FUSION_CONFIG
        self.enable_fusion = self.config.get('enable_fusion', True)

    def detect_communities(self, G: nx.Graph, target_num: int = None) -> List[List[str]]:
        """社区检测"""
        target_num = target_num or self.config['target_communities']

        try:
            raw_communities = list(nx_comm.louvain_communities(G, seed=42))
        except AttributeError:
            raw_communities = list(nx_comm.greedy_modularity_communities(G))

        communities = [list(c) for c in raw_communities]
        return self.merge_communities(G, communities, target_num)

    def merge_communities(self, G: nx.Graph, communities_list: List[List[str]], target_num: int) -> List[List[str]]:
        """合并小社区到目标数量"""
        if len(communities_list) <= target_num:
            return communities_list

        node_to_comm_id = {node: i for i, comm in enumerate(communities_list) for node in comm}

        while len(communities_list) > target_num:
            # 找到最小的社区
            smallest_comm_idx = min(range(len(communities_list)),
                                    key=lambda i: len(communities_list[i]))
            smallest_comm_nodes = communities_list[smallest_comm_idx]

            # 计算与其他社区的连接数
            neighbor_counts = {}
            for u in smallest_comm_nodes:
                for v in G.neighbors(u):
                    if node_to_comm_id.get(v) != smallest_comm_idx:
                        neighbor_comm_id = node_to_comm_id[v]
                        neighbor_counts[neighbor_comm_id] = neighbor_counts.get(neighbor_comm_id, 0) + 1

            # 选择合并目标
            if not neighbor_counts:
                temp_indices = list(range(len(communities_list)))
                temp_indices.remove(smallest_comm_idx)
                if not temp_indices:
                    break
                closest_comm_idx = max(temp_indices, key=lambda i: len(communities_list[i]))
            else:
                closest_comm_idx = max(neighbor_counts, key=neighbor_counts.get)

            # 执行合并
            communities_list[closest_comm_idx].extend(smallest_comm_nodes)
            del communities_list[smallest_comm_idx]
            node_to_comm_id = {node: i for i, comm in enumerate(communities_list) for node in comm}

        return communities_list

    def calculate_bridge_support_scores(self, G: nx.Graph, communities: List[List[str]]) -> Dict[str, float]:
        """计算桥接支持度分数"""
        node_to_comm_id = {node: i for i, comm in enumerate(communities) for node in comm}
        bridge_nodes = {node for node in G.nodes() if
                        any(node_to_comm_id.get(neighbor) != node_to_comm_id.get(node)
                            for neighbor in G.neighbors(node))}

        scores_raw = {}
        for node in G.nodes():
            node_comm_id = node_to_comm_id.get(node)
            if node_comm_id is None:
                scores_raw[node] = {'ext': 0, 'intra': 0, 'bridge_support': 0}
                continue

            ext_deg = sum(1 for n in G.neighbors(node)
                          if node_to_comm_id.get(n) != node_comm_id)
            intra_deg = G.degree(node) - ext_deg
            bridge_support_deg = sum(1 for n in G.neighbors(node) if n in bridge_nodes)

            scores_raw[node] = {
                'ext': ext_deg,
                'intra': intra_deg,
                'bridge_support': bridge_support_deg
            }

        # 归一化
        def normalize_scores(scores_dict: Dict, key: str) -> Dict[str, float]:
            values = [d[key] for d in scores_dict.values()]
            min_val, max_val = min(values), max(values)
            range_val = max_val - min_val if max_val > min_val else 1
            return {node: (d[key] - min_val) / range_val for node, d in scores_dict.items()}

        norm_ext = normalize_scores(scores_raw, 'ext')
        norm_intra = normalize_scores(scores_raw, 'intra')
        norm_bridge_support = normalize_scores(scores_raw, 'bridge_support')

        alpha = self.fusion_config['alpha']
        gamma = self.fusion_config['gamma']

        final_scores = {
            node: norm_ext[node] + alpha * norm_bridge_support[node] + gamma * norm_intra[node]
            for node in G.nodes()
        }

        return final_scores

    def apply_node_fusion(self, G_original: nx.Graph, fusion_ratio: float = None) -> Tuple[nx.Graph, Dict[str, str]]:
        """应用节点融合"""
        fusion_ratio = fusion_ratio or self.config['fusion_ratio']

        G_core = G_original.copy()

        # 移除孤立节点
        isolated_nodes = list(nx.isolates(G_core))
        if isolated_nodes:
            G_core.remove_nodes_from(isolated_nodes)
            print(f"   移除 {len(isolated_nodes)} 个孤立节点")

        # 社区检测
        communities = self.detect_communities(G_core)

        # 节点融合
        importance_threshold = 0.5 - fusion_ratio
        core_ratio = 0.3 + fusion_ratio * 0.3

        G_fused, fusion_mapping = self._node_fusion_importance_hierarchy(
            G_core, communities, importance_threshold, core_ratio
        )

        return G_fused, fusion_mapping

    def _node_fusion_importance_hierarchy(self, G: nx.Graph, communities: List[List[str]],
                                          importance_threshold: float, core_ratio: float) -> Tuple[
        nx.Graph, Dict[str, str]]:
        """基于重要性层次的节点融合"""
        G_fused = G.copy()
        fusion_mapping = {}

        node_scores = self.calculate_bridge_support_scores(G, communities)

        for comm_idx, community in enumerate(communities):
            if len(community) <= 2:
                continue

            # 识别核心节点
            comm_subgraph = G.subgraph(community)
            comm_degrees = dict(comm_subgraph.degree())
            comm_scores = {node: node_scores[node] for node in community}

            combined_scores = {
                node: 0.6 * (comm_degrees[node] / max(comm_degrees.values())) + 0.4 * comm_scores[node]
                for node in community
            }

            core_count = max(1, int(len(community) * core_ratio))
            core_nodes = sorted(combined_scores.keys(), key=combined_scores.get, reverse=True)[:core_count]
            peripheral_nodes = [n for n in community if n not in core_nodes]

            # 筛选需要融合的节点
            nodes_to_fuse = [node for node in peripheral_nodes
                             if combined_scores[node] < importance_threshold]

            if not nodes_to_fuse:
                continue

            # 执行融合
            for node_to_fuse in nodes_to_fuse:
                if node_to_fuse not in G_fused:
                    continue

                best_core = self._find_best_core(G_fused, node_to_fuse, core_nodes)
                if best_core is None:
                    continue

                # 转移连接
                neighbors_to_connect = list(G_fused.neighbors(node_to_fuse))
                for neighbor in neighbors_to_connect:
                    if neighbor != best_core and not G_fused.has_edge(best_core, neighbor):
                        G_fused.add_edge(best_core, neighbor)

                # 移除被融合的节点
                G_fused.remove_node(node_to_fuse)
                fusion_mapping[node_to_fuse] = best_core

            print(f"✅ 融合完成！融合了 {len(fusion_mapping)} 个节点")
            print(f"📈 网络规模：{G.number_of_nodes()} -> {G_fused.number_of_nodes()}")

            return G_fused, fusion_mapping

    def _find_best_core(self, G: nx.Graph, node_to_fuse: str, core_nodes: List[str]) -> str:
        """找到最佳的核心节点进行融合"""
        best_core = None
        min_distance = float('inf')

        for core_node in core_nodes:
            if core_node not in G:
                continue
            try:
                distance = nx.shortest_path_length(G, node_to_fuse, core_node)
                if distance < min_distance:
                    min_distance = distance
                    best_core = core_node
            except nx.NetworkXNoPath:
                continue

        # 如果找不到路径，选择度数最高的核心节点
        if best_core is None:
            available_cores = [c for c in core_nodes if c in G]
            if available_cores:
                best_core = max(available_cores, key=lambda n: G.degree(n))

        return best_core
    def preprocess_graph(self, G: nx.Graph) -> Tuple[nx.Graph, Dict[str, Any]]:
        """完整的图预处理流程 - 添加节点融合开关"""
        print(f"🔧 开始网络预处理...")
        print(f"   原始图: {G.number_of_nodes()} 节点, {G.number_of_edges()} 边")

        # 节点融合开关
        if self.enable_fusion:
            print("🧩 执行节点融合...")
            try:
                G_processed, fusion_mapping = self.apply_node_fusion(G)
                fusion_info = {
                    'fusion_enabled': True,
                    'fusion_count': len(fusion_mapping)
                }
            except Exception as e:
                print(f"⚠️ 节点融合失败: {e}, 跳过融合")
                G_processed = G.copy()
                fusion_info = {'fusion_enabled': False, 'error': str(e)}
        else:
            print("⏭️ 跳过节点融合")
            G_processed = G.copy()
            fusion_info = {'fusion_enabled': False}

        # 预处理信息
        preprocess_info = {
            'original_nodes': G.number_of_nodes(),
            'original_edges': G.number_of_edges(),
            'final_nodes': G_processed.number_of_nodes(),
            'final_edges': G_processed.number_of_edges(),
            'node_reduction_ratio': (
                (G.number_of_nodes() - G_processed.number_of_nodes()) / G.number_of_nodes()
                if G.number_of_nodes() else 0
            ),
            **fusion_info
        }

        print(f"✅ 预处理完成!")
        print(f"   最终图: {G_processed.number_of_nodes()} 节点, {G_processed.number_of_edges()} 边")
        return G_processed, preprocess_info
