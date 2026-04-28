import networkx as nx
from tqdm import tqdm
from typing import List

class BaselineAlgorithms:
    """基线攻击算法集合"""

    @staticmethod
    def benchmark_hda(G: nx.Graph, k: int) -> List[str]:
        """High Degree Attack"""
        print(f"[INFO] Running HDA for {k} nodes...")
        G_copy = G.copy()
        seeds = []
        for _ in range(k):
            if G_copy.number_of_nodes() == 0: break
            degrees = dict(G_copy.degree())
            if not degrees: break
            node = max(degrees, key=degrees.get)
            seeds.append(node)
            G_copy.remove_node(node)
        return seeds

    @staticmethod
    def benchmark_hba(G: nx.Graph, k: int) -> List[str]:
        """High Betweenness Attack"""
        print(f"[INFO] Running HBA for {k} nodes (This may be slow)...")
        G_copy = G.copy()
        seeds = []
        for _ in range(k):
            if G_copy.number_of_nodes() == 0: break
            # 重新计算介数中心性
            try:
                betweenness = nx.betweenness_centrality(G_copy)
                if not betweenness: break
                node = max(betweenness, key=betweenness.get)
                seeds.append(node)
                G_copy.remove_node(node)
            except:
                break
        return seeds

    @staticmethod
    def benchmark_pagerank(G: nx.Graph, k: int, alpha: float = 0.85) -> List[str]:
        """PageRank Attack"""
        print(f"[INFO] Running PageRank for {k} nodes...")
        G_copy = G.copy()
        seeds = []
        for _ in range(k):
            if G_copy.number_of_nodes() == 0: break
            try:
                scores = nx.pagerank(G_copy, alpha=alpha)
                if not scores: break
                node = max(scores, key=scores.get)
                seeds.append(node)
                G_copy.remove_node(node)
            except:
                break
        return seeds

    @staticmethod
    def benchmark_h_index(G: nx.Graph, k: int) -> List[str]:
        """H-index Attack"""
        print(f"[INFO] Running H-index for {k} nodes...")
        G_copy = G.copy()
        seeds = []
        for _ in range(k):
            if G_copy.number_of_nodes() == 0: break
            try:
                h_scores = {}
                for node in G_copy.nodes():
                    neighbors = list(G_copy.neighbors(node))
                    deg_list = sorted([G_copy.degree(n) for n in neighbors], reverse=True)
                    h = 0
                    for i, d in enumerate(deg_list):
                        if d >= i + 1: h = i + 1
                        else: break
                    h_scores[node] = h
                
                if not h_scores: break
                # 处理相同分数：选度数最大的
                max_h = max(h_scores.values())
                candidates = [n for n, s in h_scores.items() if s == max_h]
                if len(candidates) > 1:
                    degs = {n: G_copy.degree(n) for n in candidates}
                    node = max(degs, key=degs.get)
                else:
                    node = candidates[0]
                
                seeds.append(node)
                G_copy.remove_node(node)
            except:
                break
        return seeds

    @staticmethod
    def benchmark_closeness(G: nx.Graph, k: int) -> List[str]:
        """Closeness Centrality Attack"""
        print(f"[INFO] Running Closeness for {k} nodes...")
        G_copy = G.copy()
        seeds = []
        for _ in range(k):
            if G_copy.number_of_nodes() == 0: break
            
            # 优化：只在大连通分量上计算，避免不连通导致的计算错误
            if not nx.is_connected(G_copy):
                largest = max(nx.connected_components(G_copy), key=len)
                G_temp = G_copy.subgraph(largest)
            else:
                G_temp = G_copy
                
            if G_temp.number_of_nodes() == 0: break
            
            try:
                scores = nx.closeness_centrality(G_temp)
                if not scores: break
                node = max(scores, key=scores.get)
                seeds.append(node)
                G_copy.remove_node(node)
            except:
                break
        return seeds