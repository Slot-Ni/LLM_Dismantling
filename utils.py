import os
from typing import Dict, List

import networkx as nx
import numpy as np


def load_graph(file_path: str) -> nx.Graph:
    """Load a graph file used by this project."""
    try:
        if not os.path.exists(file_path):
            print(f"[ERROR] File not found: {file_path}")
            return None

        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.npz':
            try:
                import scipy.sparse
                try:
                    adj = scipy.sparse.load_npz(file_path)
                    return nx.from_scipy_sparse_array(adj)
                except Exception:
                    pass
            except ImportError:
                pass

            try:
                data = np.load(file_path, allow_pickle=True)
                adj = data['adj_matrix'] if 'adj_matrix' in data else data[data.files[0]]
                try:
                    import scipy.sparse
                    if scipy.sparse.issparse(adj):
                        return nx.from_scipy_sparse_array(adj)
                except ImportError:
                    pass
                return nx.from_numpy_array(adj)
            except Exception:
                return nx.read_adjlist(file_path)
        if ext == '.gml':
            try:
                return nx.read_gml(file_path)
            except nx.NetworkXError:
                return nx.read_gml(file_path, label='id')
        if ext in {'.edgelist', '.edges'}:
            return nx.read_edgelist(file_path)
        return nx.read_adjlist(file_path)
    except Exception as e:
        print(f"[ERROR] Failed to load graph: {e}")
        return None


def dynamic_budget_allocation(
    remaining_budget: int,
    recent_lcc_effects: List[int],
    iteration_count: int,
    max_iterations: int,
    budget_config: Dict,
) -> int:
    """Allocate a per-round removal budget from recent dismantling effects."""
    rounds_left = max(1, max_iterations - iteration_count + 1)
    base_budget = max(1, remaining_budget // rounds_left)

    if len(recent_lcc_effects) >= 2:
        avg_effect = sum(recent_lcc_effects[-2:]) / 2

        if avg_effect > budget_config.get('high_effect_threshold', 50):
            multiplier = budget_config.get('high_multiplier', 1.5)
        elif avg_effect > budget_config.get('medium_effect_threshold', 20):
            multiplier = budget_config.get('medium_multiplier', 1.2)
        elif avg_effect > budget_config.get('low_effect_threshold', 5):
            multiplier = budget_config.get('low_multiplier', 1.0)
        else:
            multiplier = budget_config.get('poor_multiplier', 0.5)
    else:
        multiplier = 1.0

    adjusted_budget = max(1, int(base_budget * multiplier))
    return min(adjusted_budget, remaining_budget)


class LCCCalculator:
    """Cached largest connected component calculator."""

    def __init__(self, G_original: nx.Graph):
        self.G_original = G_original
        self.lcc_cache = {}
        self.total_nodes = G_original.number_of_nodes()

    def get_lcc_size(self, removed_nodes: List[str]) -> int:
        if not removed_nodes:
            return self.total_nodes

        cache_key = frozenset(removed_nodes)
        if cache_key in self.lcc_cache:
            return self.lcc_cache[cache_key]

        try:
            G_copy = self.G_original.copy()
            nodes_to_remove = [node for node in removed_nodes if node in G_copy]
            G_copy.remove_nodes_from(nodes_to_remove)

            if G_copy.number_of_nodes() == 0:
                result = 0
            else:
                result = len(max(nx.connected_components(G_copy), key=len))
        except Exception:
            result = self.total_nodes

        self.lcc_cache[cache_key] = result
        return result
