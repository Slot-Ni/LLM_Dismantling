import networkx as nx
import numpy as np
import os

# ================= 您的文件路径 =================
# 请确保这两个文件是您刚刚实验生成的最新版
GRAPH_PATH = "facebook/facebook_adj_matrix.npz"
HDA_SEQ_PATH = "facebook/HDA_removed_seq.txt"


# 如果路径不对，请修改为实际路径，比如：
# HDA_SEQ_PATH = "HDA_removed_seq.txt"

def verify_truth():
    print(f"🔍 正在加载图: {GRAPH_PATH}")
    # 使用您代码中的加载逻辑
    try:
        G = nx.read_adjlist(GRAPH_PATH, comments='#', nodetype=int)
    except:
        print("尝试作为文本矩阵加载...")
        # 兼容这可能是个假npz
        G = nx.read_edgelist(GRAPH_PATH, comments='#', nodetype=int)

    G = G.to_undirected()
    G.remove_edges_from(nx.selfloop_edges(G))
    N = G.number_of_nodes()
    print(f"✅ 图加载完毕: N={N}, E={G.number_of_edges()}")

    if not os.path.exists(HDA_SEQ_PATH):
        print(f"❌ 找不到序列文件: {HDA_SEQ_PATH}，请检查路径！")
        return

    print(f"🔍 正在加载 HDA 序列: {HDA_SEQ_PATH}")
    with open(HDA_SEQ_PATH, 'r') as f:
        content = f.read().strip()
        if ',' in content:
            seq = [int(x) for x in content.split(',')]
        else:
            seq = [int(x) for x in content.split()]

    print(f"✅ 序列加载完毕，共 {len(seq)} 个节点。")
    print(f"   Top 5 Nodes: {seq[:5]}")

    # === 核心验证 ===
    # 我们只算 20% 的位置 (约 800 个节点)
    target_k = int(N * 0.2)
    print(f"\n🚀 开始模拟拆解 (目标: 移除前 {target_k} 个节点)...")

    G_work = G.copy()
    for i, node in enumerate(seq[:target_k]):
        if node in G_work:
            G_work.remove_node(node)

    # 计算最终 LCC
    largest_cc = len(max(nx.connected_components(G_work), key=len))
    final_lcc = largest_cc / N

    print("\n" + "=" * 40)
    print(f"📊 【最终裁决】")
    print(f"移除 {target_k} 个节点 (20%) 后：")
    print(f"剩余最大连通子图 (LCC) 大小: {largest_cc}")
    print(f"归一化 LCC 值: 【{final_lcc:.4f}】")
    print("=" * 40)

    if final_lcc > 0.6:
        print("💡 结论: HDA 确实只能降到 0.8 左右。Facebook 太结实了。")
    else:
        print("💡 结论: HDA 成功降到了 0.4！之前的推测有误，您的环境里图结构比较脆弱。")


if __name__ == "__main__":
    verify_truth()