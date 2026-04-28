import networkx as nx
from tqdm import tqdm
from collections import deque
from typing import List, Set, Dict


def benchmark_gnd(G: nx.Graph, k: int, ell: int = 2) -> List[str]:
    """
    GND (Generalized Network Dismantling) - Collective Influence方法

    参数:
        G: NetworkX图对象
        k: 要移除的节点数量
        ell: CI计算的距离参数 (默认2, 推荐范围2-4)

    返回:
        seeds: 按顺序移除的节点列表
    """
    G_copy = G.copy()
    seeds = []

    for i in tqdm(range(k), desc="GND-CI攻击进度"):
        if G_copy.number_of_nodes() == 0:
            break

        try:
            # 计算所有节点的CI值
            ci_scores = compute_collective_influence(G_copy, ell)

            if not ci_scores:
                break

            # 选择CI值最大的节点
            node_to_remove = max(ci_scores, key=ci_scores.get)
            seeds.append(node_to_remove)
            G_copy.remove_node(node_to_remove)

        except Exception as e:
            print(f"⚠️ GND计算出错: {e}")
            break

    return seeds


def compute_collective_influence(G: nx.Graph, ell: int) -> Dict[str, float]:
    """
    计算所有节点的Collective Influence值

    CI_ell(i) = (k_i - 1) * Σ_{j∈∂Ball(i,ell)} (k_j - 1)

    参数:
        G: NetworkX图对象
        ell: 距离参数

    返回:
        ci_scores: {节点: CI值} 字典
    """
    ci_scores = {}

    for node in G.nodes():
        # 获取节点度数
        degree = G.degree(node)

        if degree == 0:
            ci_scores[node] = 0
            continue

        # 找到距离为ell的边界节点
        boundary_nodes = get_ball_boundary(G, node, ell)

        # 计算边界节点的度数和
        boundary_sum = sum(G.degree(j) - 1 for j in boundary_nodes)

        # 计算CI值
        ci_scores[node] = (degree - 1) * boundary_sum

    return ci_scores


def get_ball_boundary(G: nx.Graph, source: str, ell: int) -> Set[str]:
    """
    使用BFS获取距离源节点恰好为ell的节点集合（边界节点）

    参数:
        G: NetworkX图对象
        source: 源节点
        ell: 距离

    返回:
        boundary: 边界节点集合
    """
    if ell == 0:
        return {source}

    # BFS遍历记录每个节点的距离
    distances = {source: 0}
    queue = deque([source])

    while queue:
        current = queue.popleft()
        current_dist = distances[current]

        # 只需要搜索到距离ell
        if current_dist >= ell:
            continue

        for neighbor in G.neighbors(current):
            if neighbor not in distances:
                distances[neighbor] = current_dist + 1
                queue.append(neighbor)

    # 返回距离恰好为ell的节点
    boundary = {node for node, dist in distances.items() if dist == ell}
    return boundary


# ==================== 优化版本（增量更新） ====================

def benchmark_gnd_optimized(G: nx.Graph, k: int, ell: int = 2) -> List[str]:
    """
    GND优化版本 - 使用增量更新减少重复计算

    参数:
        G: NetworkX图对象
        k: 要移除的节点数量
        ell: CI计算的距离参数

    返回:
        seeds: 按顺序移除的节点列表
    """
    G_copy = G.copy()
    seeds = []

    # 初始化所有节点的CI值
    ci_scores = compute_collective_influence(G_copy, ell)

    for i in tqdm(range(k), desc="GND-CI优化攻击进度"):
        if G_copy.number_of_nodes() == 0 or not ci_scores:
            break

        try:
            # 选择CI值最大的节点
            node_to_remove = max(ci_scores, key=ci_scores.get)
            seeds.append(node_to_remove)

            # 获取受影响的节点（2*ell跳内的邻居）
            affected_nodes = get_affected_nodes(G_copy, node_to_remove, 2 * ell)

            # 移除节点
            G_copy.remove_node(node_to_remove)
            del ci_scores[node_to_remove]

            # 只重新计算受影响节点的CI值
            for node in affected_nodes:
                if node in G_copy:
                    degree = G_copy.degree(node)
                    if degree == 0:
                        ci_scores[node] = 0
                    else:
                        boundary_nodes = get_ball_boundary(G_copy, node, ell)
                        boundary_sum = sum(G_copy.degree(j) - 1 for j in boundary_nodes)
                        ci_scores[node] = (degree - 1) * boundary_sum

        except Exception as e:
            print(f"⚠️ GND优化计算出错: {e}")
            break

    return seeds


def get_affected_nodes(G: nx.Graph, source: str, max_dist: int) -> Set[str]:
    """
    获取距离源节点不超过max_dist的所有节点

    参数:
        G: NetworkX图对象
        source: 源节点
        max_dist: 最大距离

    返回:
        affected: 受影响的节点集合
    """
    if source not in G:
        return set()

    distances = {source: 0}
    queue = deque([source])

    while queue:
        current = queue.popleft()
        current_dist = distances[current]

        if current_dist >= max_dist:
            continue

        for neighbor in G.neighbors(current):
            if neighbor not in distances:
                distances[neighbor] = current_dist + 1
                queue.append(neighbor)

    return set(distances.keys())


# ==================== 使用示例 ====================

if __name__ == "__main__":
    # 创建测试网络
    GRAPH_NAME = 'cora'
    G = nx.read_adjlist("data/cora_adj_matrix.npz")
    print("=" * 60)
    print("🔬 GND方法测试")
    print("=" * 60)
    k=int(len(G.nodes())*0.1)
    # 测试标准版本
    print("\n1️⃣ 标准GND-CI (ell=2):")
    seeds_gnd = benchmark_gnd(G, k, ell=2)
    print(f"✅ 移除节点序列: {seeds_gnd}")

    # 测试优化版本
    print("\n2️⃣ 优化GND-CI (ell=2):")
    seeds_gnd_opt = benchmark_gnd_optimized(G, k, ell=2)
    print(f"✅ 移除节点序列: {seeds_gnd_opt}")

    # 测试不同ell参数
    print("\n3️⃣ 不同距离参数对比:")
    for ell in [1, 2, 3, 4]:
        seeds = benchmark_gnd(G, k, ell=ell)
        print(f"   ell={ell}: {seeds}")

