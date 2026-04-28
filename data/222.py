import networkx as nx
from scipy.io import mmread
import os


def convert_mtx_to_adjlist(mtx_file_path, output_dir="data"):
    if not os.path.exists(mtx_file_path):
        print(f"❌ 找不到文件: {mtx_file_path}")
        return

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 提取无后缀的文件名
    base_name = os.path.splitext(os.path.basename(mtx_file_path))[0]
    output_adjlist_path = os.path.join(output_dir, f"{base_name}_adjlist.txt")

    print(f"📥 正在读取 MTX 文件: {mtx_file_path}")

    try:
        # 1. 读取 MTX 文件 (返回 scipy 稀疏矩阵)
        sparse_matrix = mmread(mtx_file_path)

        # 2. 转换为 NetworkX 图
        # 注意：较新版本的 networkx 使用 from_scipy_sparse_array
        # 如果报错，可以改成 nx.from_scipy_sparse_matrix(sparse_matrix)
        G = nx.from_scipy_sparse_array(sparse_matrix)

        # 3. 核心清洗：转换为无向图，并移除自环（Self-loops）
        G = G.to_undirected()
        G.remove_edges_from(nx.selfloop_edges(G))

        # 4. 致命报错防御：重映射节点 ID
        # 很多 MTX 文件节点是从 1 开始的，或者是断层的。
        # 必须重新映射为 0 到 N-1 的连续整数，否则你的 DQN 网络会因为 Index Out of Bounds 崩溃！
        G_mapped = nx.convert_node_labels_to_integers(G, first_label=0)

        print(f"✅ 数据清洗与转换成功！")
        print(f"📊 最终网络规模: {G_mapped.number_of_nodes()} 节点, {G_mapped.number_of_edges()} 边")

        # 5. 保存为你的系统所需的 adjlist 格式
        nx.write_adjlist(G_mapped, output_adjlist_path)
        print(f"💾 已保存至标准格式: {output_adjlist_path}")

    except Exception as e:
        print(f"❌ 转换过程发生错误: {e}")


if __name__ == '__main__':
    # ==========================================
    # 👇 请把这里的路径替换为你下载的 mtx 文件的实际路径
    # ==========================================
    INPUT_MTX_FILE = "power-US-Grid.mtx"

    convert_mtx_to_adjlist(INPUT_MTX_FILE)