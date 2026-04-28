"""
单网络RL增强拆解实验测试脚本
"""
import os
import sys
import time
import json
import argparse
import matplotlib.pyplot as plt
from datetime import datetime
from typing import Dict, Any, List

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils import load_graph  # 使用utils中的load_graph
from experiment_runner import RLEnhancedExperimentRunner
from config import EXPERIMENT_CONFIG, RL_TRAINING_CONFIG, LLM_CONFIG
from lcc_calculator import calculate_lcc_size
import networkx as nx


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='RL增强网络拆解单实验测试')

    parser.add_argument('--file_path', '-f', type=str,
                        default='data\\football.adjlist',
                        help='图文件路径 (例如: data/football.adjlist)')
    parser.add_argument('--budget_ratio', '-b', type=float, default=0.1,
                        help='移除预算比例 (默认: 0.1)')
    parser.add_argument('--budget_strategy', type=str, default='fixed',
                        choices=['fixed', 'dynamic', 'adaptive'],
                        help='预算策略: fixed(固定), dynamic(动态), adaptive(自适应)')
    parser.add_argument('--initial_budget_ratio', type=float, default=0.05,
                        help='初始轮次预算比例 (默认: 0.05)')
    parser.add_argument('--budget_decay', type=float, default=0.8,
                        help='预算衰减因子 (默认: 0.8)')
    parser.add_argument('--min_budget', type=int, default=5,
                        help='最小预算节点数 (默认: 1)')
    parser.add_argument('--max_rounds', '-r', type=int, default=15,
                        help='最大轮次数 (默认: 15)')
    parser.add_argument('--num_experiments', '-n', type=int, default=80,
                        help='实验次数 (默认: 10)')
    parser.add_argument('--enable_rl', action='store_true', default=True,
                        help='启用RL增强 (默认: True)')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='详细输出模式')
    parser.add_argument('--save_models', action='store_true', default=True,
                        help='保存RL模型')
    parser.add_argument('--plot_results', action='store_true', default=True,
                        help='绘制结果图表')
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                        help='RL学习率')
    parser.add_argument('--epsilon_start', type=float, default=0.9,
                        help='初始探索率')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='训练批次大小')
    parser.add_argument('--verify_sequence', type=str,
                        help='验证指定的拆解序列文件')
    parser.add_argument('--replay_best', action='store_true',
                        help='回放最佳拆解序列（需要结合--verify_sequence使用）')
    parser.add_argument('--save_best_only', action='store_true',
                        help='只保存最佳结果，不保存所有实验结果')

    parser.add_argument('--enable_fusion', action='store_true', default=True,
                        help='启用节点融合功能 (默认: True)')
    parser.add_argument('--disable_fusion', action='store_false', dest='enable_fusion',
                        help='禁用节点融合功能')
    return parser.parse_args()


def check_graph_file(file_path: str) -> bool:
    """检查图文件是否存在"""
    print(f"🔍 检查图文件: {file_path}")

    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")

        # 提供一些帮助信息
        dir_path = os.path.dirname(file_path)
        if os.path.exists(dir_path):
            print(f"📁 目录 {dir_path} 中的文件:")
            for f in os.listdir(dir_path):
                if f.endswith(('.adjlist', '.edgelist', '.gml', '.txt')):
                    print(f"   - {f}")
        else:
            print(f"📁 目录 {dir_path} 不存在")

        print(f"\n💡 请确保图文件存在，支持的格式:")
        print(f"   - .adjlist (邻接列表)")
        print(f"   - .edgelist (边列表)")
        print(f"   - .gml (Graph Markup Language)")

        return False

    file_size = os.path.getsize(file_path)
    print(f"✅ 文件存在: {file_path} ({file_size} bytes)")
    return True


def load_and_analyze_graph(file_path: str) -> nx.Graph:
    """加载并分析图"""
    print(f"\n🔍 加载网络图...")

    G = load_graph(file_path)
    if G is None:
        raise ValueError(f"无法加载图文件: {file_path}")

    # 确保节点标签为字符串
    if G.number_of_nodes() > 0:
        first_node = next(iter(G.nodes()))
        if not isinstance(first_node, str):
            mapping = {node: str(node) for node in G.nodes()}
            G = nx.relabel_nodes(G, mapping)

    # 基本清理
    if G.is_directed():
        G = G.to_undirected()
        print(f"🔄 转换为无向图")

    # 移除自环
    self_loops = list(nx.selfloop_edges(G))
    if self_loops:
        G.remove_edges_from(self_loops)
        print(f"🗑️ 移除了 {len(self_loops)} 个自环")

    # 移除孤立节点
    isolated = list(nx.isolates(G))
    if isolated:
        G.remove_nodes_from(isolated)
        print(f"🗑️ 移除了 {len(isolated)} 个孤立节点")

    # 确保连通性
    if not nx.is_connected(G):
        largest_cc = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest_cc).copy()
        print(f"📊 取最大连通分量")

    # 显示网络统计
    print(f"\n📊 网络统计:")
    print(f"   节点数: {G.number_of_nodes():,}")
    print(f"   边数: {G.number_of_edges():,}")

    if G.number_of_nodes() > 0:
        avg_degree = sum(dict(G.degree()).values()) / G.number_of_nodes()
        density = G.number_of_edges() / (G.number_of_nodes() * (G.number_of_nodes() - 1) / 2)
        print(f"   平均度数: {avg_degree:.2f}")
        print(f"   密度: {density:.4f}")

    print(f"   是否连通: {'✅ 是' if nx.is_connected(G) else '❌ 否'}")

    initial_lcc = calculate_lcc_size(G, [])
    print(f"   初始LCC: {initial_lcc:,}")

    return G


def print_experiment_info(args):
    """打印实验信息"""
    print("=" * 80)
    print("🚀 RL增强网络拆解实验")
    print("=" * 80)

    graph_name = os.path.splitext(os.path.basename(args.file_path))[0]
    print(f"📊 网络: {graph_name}")
    print(f"📁 文件路径: {args.file_path}")
    print(f"🎯 移除预算: {args.budget_ratio:.1%}")
    print(f"🔄 最大轮次: {args.max_rounds}")
    print(f"🧪 实验次数: {args.num_experiments}")
    print(f"🤖 RL增强: {'✅ 启用' if args.enable_rl else '❌ 禁用'}")
    print(f"💾 保存模型: {'✅ 是' if args.save_models else '❌ 否'}")
    print(f"📈 绘制图表: {'✅ 是' if args.plot_results else '❌ 否'}")

    if args.enable_rl:
        print(f"🎓 学习率: {args.learning_rate}")
        print(f"🎲 初始探索率: {args.epsilon_start}")
        print(f"📦 批次大小: {args.batch_size}")

    print("=" * 80)


def main():
    """主函数"""
    args = parse_arguments()

    try:
        # 打印实验信息
        print_experiment_info(args)

        # 检查图文件
        if not check_graph_file(args.file_path):
            return 1

        # 加载并分析网络
        G = load_and_analyze_graph(args.file_path)

        # 设置实验配置
        config = EXPERIMENT_CONFIG.copy()
        config.update({
            'removal_budget_ratio': args.budget_ratio,  # 总预算
            'max_iteration_rounds': args.max_rounds,
            'num_experiments': args.num_experiments,
            'enable_rl_training': args.enable_rl,
            'save_rl_models': args.save_models,

            # 🆕 添加动态预算配置
            'budget_config': {
                'strategy': getattr(args, 'budget_strategy', 'fixed'),
                'initial_ratio': getattr(args, 'initial_budget_ratio', 0.05),
                'decay_factor': getattr(args, 'budget_decay', 0.8),
                'min_budget': getattr(args, 'min_budget', 1),
                'total_budget_ratio': args.budget_ratio,  # 总预算限制
            }
        })

        # 创建实验运行器
        print(f"\n🔧 初始化实验运行器...")
        runner = RLEnhancedExperimentRunner(config)

        # 运行实验
        print(f"\n🎮 开始实验...")
        start_time = time.time()

        results = runner.run_complete_experiment(args.file_path)

        end_time = time.time()
        duration = end_time - start_time

        print(f"\n✅ 实验完成! 耗时: {duration:.1f}秒")

        # 显示结果摘要
        print_results_summary(results, args)

        # 保存结果
        save_results(results, args.file_path, duration)

        # 生成可视化
        if args.plot_results:
            create_visualization(results, args.file_path)

        print(f"\n🎉 测试完成!")
        return 0

    except KeyboardInterrupt:
        print(f"\n👋 测试被用户中断")
        return 1
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


def print_results_summary(results: Dict[str, Any], args):
    """打印结果摘要"""
    """打印结果摘要"""
    print(f"\n📈 实验结果摘要")
    print("=" * 60)

    # 基本性能指标
    perf = results.get('performance_metrics', {})
    print(f"🎯 性能指标:")
    print(f"   平均最终LCC: {perf.get('avg_final_lcc', 0):.1f} "
          f"(标准差: {perf.get('std_final_lcc', 0):.1f})")
    print(f"   最佳LCC: {perf.get('min_final_lcc', 0)}")
    print(f"   最差LCC: {perf.get('max_final_lcc', 0)}")
    print(f"   LCC减少率: {perf.get('avg_lcc_reduction_rate', 0):.2%}")
    print(f"   平均奖励: {perf.get('avg_reward', 0):.3f}")

    success_rate = perf.get('success_rate', 0)
    print(f"   成功率: {success_rate:.2%} (LCC < 10%原始大小)")

    # 🆕 最佳拆解结果
    best_result = results.get('best_dismantling_result', {})
    if best_result:
        print(f"\n🏆 最佳拆解结果:")
        print(f"   实验编号: {best_result.get('experiment_id', 0) + 1}")
        print(f"   最终LCC: {best_result.get('final_lcc', 0)}")
        print(f"   LCC减少率: {best_result.get('lcc_reduction_rate', 0):.2%}")
        print(f"   移除节点数: {best_result.get('total_removed', 0)}")
        print(f"   拆解效率: {best_result.get('dismantling_efficiency', 0):.2f}")

        # 显示前10个最有效的节点
        detailed_seq = best_result.get('detailed_removal_sequence', [])
        if detailed_seq:
            top_effective = sorted(detailed_seq, key=lambda x: x.get('lcc_reduction', 0), reverse=True)[:10]
            print(f"   最有效的前10个节点:")
            for i, node_info in enumerate(top_effective):
                print(f"     {i + 1:2d}. 节点 {node_info.get('node_id', 'N/A')}: "
                      f"LCC减少 {node_info.get('lcc_reduction', 0)}, "
                      f"移除顺序 {node_info.get('removal_order', 0)}")

    # 继续原有的其他分析...
    if success_rate > 0.8:
        print(f"   ✅ 拆解效果优秀")
    elif success_rate > 0.5:
        print(f"   🟡 拆解效果良好")
    else:
        print(f"   🔴 拆解效果一般，建议调整参数")

    # RL学习分析（如果启用了RL）
    if args.enable_rl:
        rl_analysis = results.get('rl_analysis', {})
        if rl_analysis.get('status') == 'success':
            print(f"\n🤖 RL学习分析:")
            learning_improvement = rl_analysis.get('learning_improvement', 0)
            print(f"   学习改进: {learning_improvement:.3f}")
            print(f"   早期性能: {rl_analysis.get('early_performance', 0):.3f}")
            print(f"   后期性能: {rl_analysis.get('late_performance', 0):.3f}")
            print(f"   稳定性评分: {rl_analysis.get('stability_score', 0):.3f}")

            converged = rl_analysis.get('converged', False)
            print(f"   收敛状态: {'✅ 已收敛' if converged else '🔄 仍在学习'}")

            if learning_improvement > 0.1:
                print(f"   🎓 RL学习效果显著")
            elif converged:
                print(f"   📈 RL已收敛，建议调整探索策略")
            else:
                print(f"   🔄 RL仍在学习中，建议增加训练轮次")

    # 策略分析
    strategy = results.get('strategy_analysis', {})
    if strategy:
        print(f"\n🎲 策略分析:")
        patterns = strategy.get('selection_patterns', {})
        if patterns:
            print(f"   节点选择多样性: {patterns.get('diversity_score', 0):.3f}")
            print(f"   平均每轮选择: {patterns.get('avg_selections_per_round', 0):.1f}")

        most_effective = strategy.get('most_effective_round')
        if most_effective:
            print(f"   最有效轮次: 第 {most_effective} 轮")

    # 收敛分析
    convergence = results.get('convergence_analysis', {})
    if convergence.get('status') == 'success':
        print(f"\n📊 收敛分析:")
        conv_status = '✅ 已收敛' if convergence.get('converged', False) else '❌ 未收敛'
        print(f"   收敛状态: {conv_status}")
        print(f"   近期方差: {convergence.get('recent_variance', 0):.4f}")

        if convergence.get('should_early_stop'):
            print(f"   💡 建议: 可考虑早停")

    # 详细实验信息（如果是详细模式）
    if args.verbose:
        experiment_results = results.get('experiment_results', [])
        if experiment_results:
            print(f"\n🔍 详细实验结果:")
            for i, exp in enumerate(experiment_results):
                exp_id = exp.get('experiment_id', i) + 1
                final_lcc = exp.get('final_lcc', 'N/A')
                final_reward = exp.get('final_reward', 0)
                rounds = exp.get('rounds_completed', 0)
                print(f"   实验 {exp_id}: LCC={final_lcc}, "
                      f"奖励={final_reward:.3f}, 轮次={rounds}")


def save_results(results: Dict[str, Any], file_path: str, duration: float):
    """保存实验结果"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    graph_name = os.path.splitext(os.path.basename(file_path))[0]

    # 确保results目录存在
    os.makedirs("results", exist_ok=True)

    # 🆕 创建增强的结果摘要
    best_result = results.get('best_dismantling_result', {})
    summary = {
        'experiment_info': {
            'graph_name': graph_name,
            'file_path': file_path,
            'timestamp': timestamp,
            'duration_seconds': duration,
        },
        'performance_metrics': results.get('performance_metrics', {}),
        'best_dismantling_result': best_result,  # 🆕 添加最佳结果
        'rl_analysis': results.get('rl_analysis', {}),
        'strategy_analysis': results.get('strategy_analysis', {}),
        'convergence_analysis': results.get('convergence_analysis', {}),
        'config_used': results.get('experiment_config', {})
    }

    # 保存JSON摘要
    summary_file = f"results/{graph_name}_test_summary_{timestamp}.json"
    try:
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"💾 结果摘要已保存: {summary_file}")
    except Exception as e:
        print(f"⚠️ 保存结果摘要失败: {e}")

    # 🆕 如果有最佳结果，单独保存最佳拆解序列
    if best_result:
        save_best_sequence_separately(best_result, graph_name, timestamp)

    # 保存完整结果（如果不太大）
    try:
        full_results_file = f"results/{graph_name}_full_results_{timestamp}.json"
        with open(full_results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"💾 完整结果已保存: {full_results_file}")
    except Exception as e:
        print(f"⚠️ 保存完整结果失败: {e}")


def save_best_sequence_separately(best_result: Dict[str, Any], graph_name: str, timestamp: str):
    """单独保存最佳拆解序列（从test_single_experiment.py调用）"""
    try:
        # 1. 保存最优节点序列（用于复现）
        best_sequence_file = f"results/{graph_name}_BEST_sequence_{timestamp}.txt"
        with open(best_sequence_file, 'w', encoding='utf-8') as f:
            f.write("# ========================================\n")
            f.write(f"# 🏆 最佳网络拆解节点序列\n")
            f.write("# ========================================\n")
            f.write(f"# 图名称: {graph_name}\n")
            f.write(f"# 生成时间: {timestamp}\n")
            f.write(f"# 实验ID: {best_result.get('experiment_id', 0) + 1}\n")
            f.write(f"# 最终LCC: {best_result.get('final_lcc', 0)}\n")
            f.write(f"# LCC减少率: {best_result.get('lcc_reduction_rate', 0):.4f}\n")
            f.write(f"# 拆解效率: {best_result.get('dismantling_efficiency', 0):.4f}\n")
            f.write(f"# 移除节点总数: {best_result.get('total_removed', 0)}\n")
            f.write("# ========================================\n\n")

            f.write("## 完整节点移除序列（按顺序执行）\n")
            sequence = best_result.get('removed_nodes_sequence', [])
            for i, node in enumerate(sequence):
                f.write(f"{i + 1:4d}: {node}\n")

            f.write(f"\n## 移除序列（一行格式，便于复制）\n")
            f.write('[' + ', '.join([f'"{node}"' for node in sequence]) + ']\n')

        # 2. 保存详细的拆解分析
        analysis_file = f"results/{graph_name}_dismantling_analysis_{timestamp}.json"
        analysis_data = {
            'summary': {
                'graph_name': graph_name,
                'experiment_id': best_result.get('experiment_id', 0),
                'final_lcc': best_result.get('final_lcc', 0),
                'lcc_reduction_rate': best_result.get('lcc_reduction_rate', 0),
                'dismantling_efficiency': best_result.get('dismantling_efficiency', 0),
                'total_removed_nodes': best_result.get('total_removed', 0)
            },
            'lcc_progression': best_result.get('lcc_history', []),
            'detailed_node_analysis': best_result.get('detailed_removal_sequence', []),
            'round_by_round_details': best_result.get('round_details', []),
            'dismantling_metrics': best_result.get('dismantling_metrics', {})
        }

        with open(analysis_file, 'w', encoding='utf-8') as f:
            json.dump(analysis_data, f, indent=2, ensure_ascii=False)

        # 3. 保存CSV格式的节点效果分析
        csv_analysis_file = f"results/{graph_name}_node_effectiveness_{timestamp}.csv"
        detailed_seq = best_result.get('detailed_removal_sequence', [])
        if detailed_seq:
            import csv
            with open(csv_analysis_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'removal_order', 'node_id', 'round', 'lcc_before', 'lcc_after',
                    'lcc_reduction', 'cumulative_reduction', 'removal_efficiency', 'rl_score'
                ])

                for item in detailed_seq:
                    writer.writerow([
                        item.get('removal_order', 0),
                        item.get('node_id', ''),
                        item.get('round', 0),
                        item.get('lcc_before', 0),
                        item.get('lcc_after', 0),
                        item.get('lcc_reduction', 0),
                        item.get('cumulative_lcc_reduction', 0),
                        item.get('removal_efficiency', 0),
                        item.get('rl_score', 0.0)
                    ])

        print(f"🎯 最佳拆解序列文件已保存:")
        print(f"   📝 序列文件: {best_sequence_file}")
        print(f"   📊 详细分析: {analysis_file}")
        print(f"   📈 CSV分析: {csv_analysis_file}")

    except Exception as e:
        print(f"⚠️ 最佳序列单独保存失败: {e}")

def create_visualization(results: Dict[str, Any], file_path: str):
    """创建可视化图表"""
    try:
        import matplotlib.pyplot as plt
        import numpy as np

        graph_name = os.path.splitext(os.path.basename(file_path))[0]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{graph_name} - RL增强拆解实验结果', fontsize=16, fontweight='bold')

        experiment_results = results.get('experiment_results', [])
        training_history = results.get('training_history', {})

        # 1. LCC变化曲线
        ax1 = axes[0, 0]
        if experiment_results:
            for i, exp in enumerate(experiment_results[-3:]):  # 显示最近3个实验
                lcc_history = exp.get('lcc_history', [])
                if lcc_history:
                    rounds = range(len(lcc_history))
                    exp_id = exp.get('experiment_id', i) + 1
                    ax1.plot(rounds, lcc_history, marker='o', linewidth=2,
                             markersize=4, label=f'实验 {exp_id}', alpha=0.8)

            ax1.set_xlabel('轮次')
            ax1.set_ylabel('LCC大小')
            ax1.set_title('LCC减少过程')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.set_ylim(bottom=0)

        # 2. 奖励学习曲线
        ax2 = axes[0, 1]
        rewards = training_history.get('rewards', [])
        if rewards and len(rewards) > 1:
            episodes = range(1, len(rewards) + 1)
            ax2.plot(episodes, rewards, 'b-', alpha=0.6, linewidth=1, label='Episode奖励')

            # 添加移动平均
            if len(rewards) >= 10:
                window = min(10, len(rewards) // 3)
                moving_avg = np.convolve(rewards, np.ones(window) / window, mode='valid')
                start_idx = window - 1
                ax2.plot(episodes[start_idx:], moving_avg, 'r-', linewidth=3,
                         label=f'移动平均(窗口={window})')

            ax2.set_xlabel('Episode')
            ax2.set_ylabel('奖励')
            ax2.set_title('RL学习曲线')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        else:
            ax2.text(0.5, 0.5, '无RL训练数据', ha='center', va='center',
                     transform=ax2.transAxes, fontsize=12)
            ax2.set_title('RL学习曲线')

        # 3. 实验性能对比
        ax3 = axes[1, 0]
        if experiment_results and len(experiment_results) > 1:
            exp_ids = [exp.get('experiment_id', i) + 1 for i, exp in enumerate(experiment_results)]
            final_lccs = [exp.get('final_lcc', 0) for exp in experiment_results]
            final_rewards = [exp.get('final_reward', 0) for exp in experiment_results]

            x_pos = np.arange(len(exp_ids))

            # 双y轴图
            ax3_twin = ax3.twinx()

            bars1 = ax3.bar(x_pos - 0.2, final_lccs, width=0.4, alpha=0.7,
                            color='skyblue', label='最终LCC')
            bars2 = ax3_twin.bar(x_pos + 0.2, final_rewards, width=0.4, alpha=0.7,
                                 color='lightcoral', label='最终奖励')

            ax3.set_xlabel('实验编号')
            ax3.set_ylabel('最终LCC', color='blue')
            ax3_twin.set_ylabel('最终奖励', color='red')
            ax3.set_title('各实验性能对比')
            ax3.set_xticks(x_pos)
            ax3.set_xticklabels([f'实验{i}' for i in exp_ids])
            ax3.tick_params(axis='y', labelcolor='blue')
            ax3_twin.tick_params(axis='y', labelcolor='red')

            # 添加数值标签
            for i, (lcc, reward) in enumerate(zip(final_lccs, final_rewards)):
                ax3.text(i - 0.2, lcc + max(final_lccs) * 0.02, f'{lcc}',
                         ha='center', va='bottom', fontsize=8)
                ax3_twin.text(i + 0.2, reward + max(final_rewards) * 0.02, f'{reward:.2f}',
                              ha='center', va='bottom', fontsize=8)
        else:
            ax3.text(0.5, 0.5, '实验数据不足', ha='center', va='center',
                     transform=ax3.transAxes, fontsize=12)
            ax3.set_title('各实验性能对比')

        # 4. 探索率变化或性能统计
        ax4 = axes[1, 1]
        epsilon_history = training_history.get('epsilon_history', [])
        if epsilon_history and len(epsilon_history) > 1:
            episodes = range(1, len(epsilon_history) + 1)
            ax4.plot(episodes, epsilon_history, 'g-', linewidth=2,
                     marker='o', markersize=3, alpha=0.8)
            ax4.set_xlabel('Episode')
            ax4.set_ylabel('探索率 (Epsilon)')
            ax4.set_title('探索率衰减曲线')
            ax4.grid(True, alpha=0.3)
            ax4.set_ylim(0, 1)
        else:
            # 显示性能统计饼图
            perf = results.get('performance_metrics', {})
            success_rate = perf.get('success_rate', 0)
            failure_rate = 1 - success_rate

            if success_rate > 0:
                labels = ['成功', '失败']
                sizes = [success_rate, failure_rate]
                colors = ['lightgreen', 'lightcoral']
                ax4.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                        startangle=90)
                ax4.set_title('实验成功率')
            else:
                ax4.text(0.5, 0.5, '无性能数据', ha='center', va='center',
                         transform=ax4.transAxes, fontsize=12)
                ax4.set_title('实验成功率')

        plt.tight_layout()

        # 保存图表
        os.makedirs("results", exist_ok=True)
        plot_file = f"results/{graph_name}_visualization_{timestamp}.png"
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"📊 可视化图表已保存: {plot_file}")

        # 显示图表（可选）
        # plt.show()  # 取消注释以显示图表
        plt.close()

    except Exception as e:
        print(f"⚠️ 创建可视化失败: {e}")


def suggest_parameter_tuning(results: Dict[str, Any], args):
    """根据结果建议参数调优"""
    print(f"\n💡 参数调优建议:")

    perf = results.get('performance_metrics', {})
    rl_analysis = results.get('rl_analysis', {})

    success_rate = perf.get('success_rate', 0)
    avg_reward = perf.get('avg_reward', 0)
    learning_improvement = rl_analysis.get('learning_improvement', 0)
    converged = rl_analysis.get('converged', False)

    suggestions = []

    # 基于成功率的建议
    if success_rate < 0.3:
        suggestions.append("🎯 成功率较低，建议:")
        suggestions.append("   - 增加移除预算比例 (--budget_ratio)")
        suggestions.append("   - 增加最大轮次数 (--max_rounds)")
        suggestions.append("   - 调整RL学习率 (--learning_rate 0.01)")
    elif success_rate > 0.9:
        suggestions.append("🎯 成功率很高，可以挑战更难的设置:")
        suggestions.append("   - 减少移除预算比例")
        suggestions.append("   - 减少最大轮次数")

    # 基于RL学习效果的建议
    if args.enable_rl:
        if learning_improvement < 0.05:
            suggestions.append("🤖 RL学习效果不明显，建议:")
            suggestions.append("   - 增加实验次数 (--num_experiments)")
            suggestions.append("   - 调整学习率 (--learning_rate)")
            suggestions.append("   - 增加初始探索率 (--epsilon_start)")

        if not converged:
            suggestions.append("📈 RL未收敛，建议:")
            suggestions.append("   - 增加实验次数以获得更多训练")
            suggestions.append("   - 调整批次大小 (--batch_size)")

        if avg_reward < 0:
            suggestions.append("🎲 平均奖励为负，建议:")
            suggestions.append("   - 检查奖励函数设计")
            suggestions.append("   - 调整探索策略")

    # 基于网络特性的建议
    if 'network_analysis' in results:
        network_info = results['network_analysis']
        density = network_info.get('density', 0)

        if density > 0.1:  # 高密度网络
            suggestions.append("🕸️ 网络密度较高，建议:")
            suggestions.append("   - 使用更激进的移除策略")
            suggestions.append("   - 增加预处理中的节点融合比例")
        elif density < 0.01:  # 低密度网络
            suggestions.append("🕸️ 网络密度较低，建议:")
            suggestions.append("   - 使用更保守的移除策略")
            suggestions.append("   - 减少移除预算")

    if suggestions:
        for suggestion in suggestions:
            print(suggestion)
    else:
        print("✅ 当前参数设置表现良好，无需调整")

    # 提供具体的命令行示例
    print(f"\n🔧 推荐的命令行参数:")

    if success_rate < 0.5:
        print(f"python test_single_experiment.py --file_path {args.file_path} \\")
        print(f"    --budget_ratio {min(0.3, args.budget_ratio * 1.5):.2f} \\")
        print(f"    --max_rounds {args.max_rounds + 5} \\")
        print(f"    --learning_rate {args.learning_rate * 2:.4f} \\")
        print(f"    --num_experiments {max(5, args.num_experiments + 2)}")
    elif not converged and args.enable_rl:
        print(f"python test_single_experiment.py --file_path {args.file_path} \\")
        print(f"    --num_experiments {args.num_experiments + 3} \\")
        print(f"    --batch_size {max(16, args.batch_size // 2)} \\")
        print(f"    --epsilon_start {min(0.95, args.epsilon_start + 0.1):.2f}")
    else:
        print(f"当前参数已经很好，可以尝试其他网络或调整预处理参数")


if __name__ == "__main__":
    exit_code = main()

    sys.exit(exit_code)