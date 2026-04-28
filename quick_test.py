"""
快速测试脚本 - 用于验证系统基本功能
"""
import os
import sys
from utils import load_graph
from network_preprocessor import NetworkPreprocessor
from lcc_calculator import calculate_lcc_size
import networkx as nx

try:
    sys.stdout.reconfigure(encoding='utf-8')
except AttributeError:
    pass


def quick_test(file_path: str = "data/football.adjlist"):
    """快速测试系统基本功能"""
    print("🚀 快速功能测试")
    print("=" * 50)

    # 1. 测试图加载
    print("1️⃣ 测试图加载...")
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")
        print("请确保有可用的图文件，例如:")
        print("   - data/football.adjlist")
        print("   - data/karate.gml")
        print("   - data/network.edgelist")
        return False

    G = load_graph(file_path)
    if G is None:
        print(f"❌ 图加载失败")
        return False

    print(f"✅ 图加载成功: {G.number_of_nodes()} 节点, {G.number_of_edges()} 边")

    # 2. 测试LCC计算
    print("\n2️⃣ 测试LCC计算...")
    try:
        initial_lcc = calculate_lcc_size(G, [])
        print(f"✅ 初始LCC: {initial_lcc}")

        # 测试移除一些节点后的LCC
        nodes_to_remove = list(G.nodes())[:min(3, G.number_of_nodes())]
        lcc_after_removal = calculate_lcc_size(G, nodes_to_remove)
        print(f"✅ 移除 {len(nodes_to_remove)} 个节点后LCC: {lcc_after_removal}")

    except Exception as e:
        print(f"❌ LCC计算失败: {e}")
        return False

    # 3. 测试网络预处理
    print("\n3️⃣ 测试网络预处理...")
    try:
        preprocessor = NetworkPreprocessor()
        G_processed, preprocess_info = preprocessor.preprocess_graph(G)

        print(f"✅ 预处理成功:")
        print(f"   原始: {preprocess_info['original_nodes']} 节点")
        print(f"   处理后: {preprocess_info['final_nodes']} 节点")
        print(f"   节点减少: {preprocess_info['node_reduction_ratio']:.2%}")

    except Exception as e:
        print(f"❌ 网络预处理失败: {e}")
        return False

    # 4. 测试基本配置
    print("\n4️⃣ 测试配置加载...")
    try:
        from config import EXPERIMENT_CONFIG, RL_TRAINING_CONFIG
        print(f"✅ 配置加载成功")
        print(f"   实验配置键: {list(EXPERIMENT_CONFIG.keys())[:5]}...")
        print(f"   RL配置键: {list(RL_TRAINING_CONFIG.keys())[:5]}...")

    except Exception as e:
        print(f"❌ 配置加载失败: {e}")
        return False

    print("\n✅ 所有基本功能测试通过!")
    print("\n🎯 可以运行完整实验:")
    print(f"python test_single_experiment.py --file_path {file_path}")

    return True


def list_available_files(data_dir: str = "data"):
    """列出可用的数据文件"""
    print(f"\n📁 {data_dir} 目录中的可用文件:")

    if not os.path.exists(data_dir):
        print(f"❌ 目录不存在: {data_dir}")
        return []

    graph_files = []
    extensions = ['.adjlist', '.edgelist', '.gml', '.txt']

    for filename in os.listdir(data_dir):
        if any(filename.endswith(ext) for ext in extensions):
            filepath = os.path.join(data_dir, filename)
            file_size = os.path.getsize(filepath)
            print(f"   📄 {filename} ({file_size} bytes)")
            graph_files.append(filepath)

    if not graph_files:
        print(f"   (无可用的图文件)")

    return graph_files


if __name__ == "__main__":
    # 列出可用文件
    available_files = list_available_files()

    # 选择测试文件
    if len(sys.argv) > 1:
        test_file = sys.argv[1]
    elif available_files:
        test_file = available_files[0]
        print(f"\n🎯 使用第一个可用文件进行测试: {test_file}")
    else:
        print(f"\n❌ 没有找到可用的图文件")
        print(f"请在 data/ 目录中放置以下格式的文件:")
        print(f"   - .adjlist (邻接列表)")
        print(f"   - .edgelist (边列表)")
        print(f"   - .gml (Graph Markup Language)")
        sys.exit(1)

    # 运行快速测试
    success = quick_test(test_file)
    sys.exit(0 if success else 1)
