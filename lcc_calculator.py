"""
最大连通分量（LCC）计算器
"""
import networkx as nx
from typing import List, Set, Dict, Any


class LCCCalculator:
    """高效的LCC计算器，支持缓存优化"""

    def __init__(self, G_original: nx.Graph):
        self.G_original = G_original
        self.lcc_cache: Dict[frozenset, int] = {}
        self.total_nodes = G_original.number_of_nodes()
        print(f"🚀 LCC计算器初始化完成，原始网络节点数: {self.total_nodes}")

    def get_lcc_size(self, removed_nodes: List[str]) -> int:
        """获取移除指定节点后的最大连通分量大小"""
        if not removed_nodes:
            return self.total_nodes

        cache_key = frozenset(str(node) for node in removed_nodes)

        if cache_key in self.lcc_cache:
            return self.lcc_cache[cache_key]

        try:
            G_copy = self.G_original.copy()
            nodes_to_remove = [str(node) for node in removed_nodes if str(node) in G_copy]
            G_copy.remove_nodes_from(nodes_to_remove)

            if G_copy.number_of_nodes() == 0:
                result = 0
            else:
                components = list(nx.connected_components(G_copy))
                result = max(len(c) for c in components) if components else 0

        except Exception as e:
            print(f"⚠️ LCC计算出错: {e}")
            result = self.total_nodes

        self.lcc_cache[cache_key] = result
        return result

    def get_cache_stats(self) -> Dict[str, int]:
        """获取缓存统计信息"""
        return {
            'cache_size': len(self.lcc_cache),
            'total_calculations': len(self.lcc_cache)
        }

    def clear_cache(self) -> None:
        """清空缓存"""
        self.lcc_cache.clear()


def calculate_lcc_size(G: nx.Graph, removed_nodes: List[str]) -> int:
    """独立的LCC计算函数"""
    removed_list = list(removed_nodes) if removed_nodes else []
    if not removed_list:
        return G.number_of_nodes()

    G_copy = G.copy()
    nodes_to_remove = [str(node) for node in removed_list if str(node) in G_copy]
    G_copy.remove_nodes_from(nodes_to_remove)

    if G_copy.number_of_nodes() == 0:
        return 0

    component_sizes = [len(c) for c in nx.connected_components(G_copy)]
    return max(component_sizes) if component_sizes else 0
