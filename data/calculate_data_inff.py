import networkx as nx
import numpy as np
import os


def analyze_network_properties(file_path):
    print(f"\n{'=' * 30}")
    print(f"🔍 正在分析: {file_path}")

    if not os.path.exists(file_path):
        # 尝试一些可能的备用文件名，防止文件名不匹配
        alternatives = [
            file_path.replace("gnutella", "p2p-Gnutella08"),
            file_path.replace("grqc", "CA-GrQc"),
            "p2p-Gnutella08_adj_matrix.txt",
            "CA-GrQc_adj_matrix.txt"
        ]
        found = False
        for alt in alternatives:
            if os.path.exists(alt):
                file_path = alt
                found = True
                print(f"   (自动定位到文件: {file_path})")
                break

        if not found:
            print(f"❌ 找不到文件: {file_path}")
            return

    try:
        # 读取 adj_matrix 格式 (即 adjlist)
        G = nx.read_adjlist(file_path, nodetype=int)

        # 1. 基础属性
        N = G.number_of_nodes()
        E = G.number_of_edges()
        density = nx.density(G)

        # 2. 度分布统计
        degrees = [d for n, d in G.degree()]
        avg_degree = np.mean(degrees)
        max_degree = np.max(degrees)
        # 度异质性 (Degree Heterogeneity) = <k^2> / <k>^2
        # 值越大，说明 Hub 效应越明显
        k_sq_avg = np.mean([d ** 2 for d in degrees])
        heterogeneity = k_sq_avg / (avg_degree ** 2) if avg_degree > 0 else 0

        # 3. 聚类系数 (Global Clustering Coefficient)
        # 反映网络的“抱团”程度
        print("   ⏳ 正在计算聚类系数...")
        avg_clustering = nx.average_clustering(G)

        # 4. 同配性 (Assortativity)
        # 正值表示强强联合(社团)，负值表示强弱连接(星型结构)
        assortativity = nx.degree_assortativity_coefficient(G)

        # 5. 路径相关 (平均路径长度 & 直径)
        # 反映网络的传输效率
        avg_path_len = "N/A"
        diameter = "N/A"

        if nx.is_connected(G):
            if N < 10000:  # 1万节点以内通常能在几十秒内算完
                print("   ⏳ 正在计算路径属性 (请稍候)...")
                avg_path_len = nx.average_shortest_path_length(G)
                diameter = nx.diameter(G)
            else:
                avg_path_len = "Skipped (Too Large)"
                diameter = "Skipped (Too Large)"
        else:
            print("   ⚠️ 图不连通，跳过全局路径计算")

        # === 格式化输出报告 ===
        print(f"✅ 分析完成! 结果如下:")
        print(f"--------------------------------")
        print(f"  📊 基本规模")
        print(f"  - 节点数 (Nodes):      {N}")
        print(f"  - 边数 (Edges):        {E}")
        print(f"  - 密度 (Density):      {density:.6f}")
        print(f"\n  🕸️ 连接特性")
        print(f"  - 平均度 (Avg Deg):    {avg_degree:.4f}")
        print(f"  - 最大度 (Max Deg):    {max_degree}")
        print(f"  - 异质性 (Heterogeneity): {heterogeneity:.4f}")
        print(f"  - 同配性 (Assortativity): {assortativity:.4f}")
        print(f"\n  🔄 结构特性")
        print(f"  - 聚类系数 (Clustering): {avg_clustering:.4f}")
        print(f"  - 平均路径 (Avg Path):   {avg_path_len}")
        print(f"  - 直径 (Diameter):       {diameter}")
        print(f"{'=' * 30}\n")

    except Exception as e:
        print(f"❌ 分析出错: {e}")


# 执行分析
target_files = [
    "gnutella_adj_matrix.txt",  # 脚本会自动尝试 p2p-Gnutella08_adj_matrix.txt
    "grqc_adj_matrix.txt",  # 脚本会自动尝试 CA-GrQc_adj_matrix.txt
    "euroroad_adj_matrix.txt",
    "hamster_adj_matrix.npz",
    "cora_adj_matrix.npz",
    "vidal_adj_matrix.npz",
    "usair_adj_matrix.npz",
    "facebook_adj_matrix.npz",
    "polblogs_adj_matrix.npz"

]

for f in target_files:
    analyze_network_properties(f)