import networkx as nx
import os
import torch
import numpy as np
import networkx.algorithms.community as nx_comm
from visualizer import NetworkVisualizer
from llm_interface import LLMInterface
from config import EXPERIMENT_CONFIG, PATH_CONFIG
import random
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from tqdm import tqdm
import math


class ExperimentRunner:
    def __init__(self, config=None):
        self.config = EXPERIMENT_CONFIG.copy()
        if config:
            self.config.update(config)
        self.vis_config = PATH_CONFIG
        self.visualizer = NetworkVisualizer()
        self.llm = LLMInterface()
        self.initial_degrees = {}

        for dir_path in [self.vis_config['output_dir'],
                         self.vis_config['results_dir'],
                         self.vis_config['models_dir'],
                         self.vis_config['zoomed_dir']]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)

    def run_multi_network_pipeline(self, file_paths, pretrain_episodes=50):
        """控制多网络的流水线：一次预训练 -> 循环跑真实图 -> 画全局大图"""
        print("\n" + "=" * 50)
        print(f"🚀 STARTING MULTI-NETWORK PIPELINE (Golden Baseline)")
        print(f"Networks to process: {len(file_paths)}")
        print("=" * 50)

        # 1. 统一执行合成图预训练 (只需跑一次)
        if pretrain_episodes > 0:
            print("\n[PIPELINE] Phase 1: Global Synthetic Pre-training")
            # 为了严谨，确保预训练也是从一张白纸开始
            self.llm = LLMInterface()
            self.pretrain_rl_agent(None, pretrain_episodes=pretrain_episodes)

        all_results = {}

        # 2. 依次在各真实网络上评估
        print("\n[PIPELINE] Phase 2: Evaluation on Real Networks")
        for filepath in file_paths:
            if not os.path.exists(filepath):
                print(f"⚠️ [WARN] File not found, skipping: {filepath}")
                continue

            network_name = os.path.splitext(os.path.basename(filepath))[0]
            print(f"\n{'=' * 40}")
            print(f"[{network_name}] Loading & Processing...")
            print(f"{'=' * 40}")

            # ==========================================
            # 🌟 核心杀手锏：每次遇到新网络，强制生成全新的 Agent！
            # 这样会彻底清空上一个网络在 Replay Buffer 里的记忆，防止负迁移。
            # 而紧接着调用的 run_complete_experiment 会自动把
            # Phase 1 存好的 pretrained_finder_small_graphs.pth 灌进这个新大脑里。
            # ==========================================
            self.llm = LLMInterface()

            best_lcc, best_ncc = self.run_complete_experiment(filepath)

            if best_lcc and best_ncc:
                all_results[network_name] = {
                    'lcc': best_lcc,
                    'ncc': best_ncc
                }

        # 3. 输出全局对比大图
        print("\n[PIPELINE] Phase 3: Generating Global Comparison Plots")
        self._plot_global_results(all_results)
        print("\n🎉 All multi-network tasks completed successfully!")

    def pretrain_rl_agent(self, file_path, pretrain_episodes=50):
        if not self.llm.rl_scorer:
            print("[WARN] RL is not enabled, skipping pre-training.")
            return

        print(f"\n[PRE-TRAIN] 🚀 Starting Synthetic Training ({pretrain_episodes} episodes)...")
        original_epsilon = self.llm.rl_scorer.epsilon
        self.llm.rl_scorer.epsilon = 1.0
        pbar = tqdm(range(pretrain_episodes), desc="🚀 Synthetic RL")

        for epi in pbar:
            n_nodes = random.randint(400, 500)
            try:
                G_curr = nx.barabasi_albert_graph(n_nodes, 4)
            except:
                G_curr = nx.erdos_renyi_graph(n_nodes, 0.1)

            G_curr = nx.Graph(G_curr)
            G_curr.remove_edges_from(nx.selfloop_edges(G_curr))

            total_nodes = G_curr.number_of_nodes()
            target_count = int(total_nodes * 0.25)
            removed_nodes = []
            self.initial_degrees = dict(G_curr.degree())

            curr_top_k_sum = self._get_top_k_sum(G_curr, 5, total_nodes)
            curr_ncc = nx.number_connected_components(G_curr)

            try:
                comms = nx_comm.louvain_communities(G_curr, seed=42)
                comm_map = {n: i for i, c in enumerate(comms) for n in c}
            except:
                comm_map = {}

            step_count = 0
            while len(removed_nodes) < target_count and G_curr.number_of_nodes() > 0:
                candidates = list(G_curr.nodes())
                if len(candidates) > 50: candidates = random.sample(candidates, 50)
                stats = {'max_degree': 1}

                rl_scores, _ = self.llm.rl_scorer.predict_with_exploration(G_curr, candidates, removed_nodes, comm_map,
                                                                           stats)
                if not rl_scores: break

                best_node = max(rl_scores, key=rl_scores.get)
                feat_before = self.llm.rl_scorer.extract_node_features(G_curr, best_node, set(removed_nodes), comm_map,
                                                                       stats)

                nbr_comms_before = {comm_map.get(nbr, -1) for nbr in G_curr.neighbors(best_node)}
                node_degree_before = G_curr.degree(best_node)

                G_curr.remove_node(best_node)
                removed_nodes.append(best_node)

                if G_curr.number_of_nodes() > 0:
                    new_top_k = self._get_top_k_sum(G_curr, 5, total_nodes)
                    new_ncc = nx.number_connected_components(G_curr)
                else:
                    new_top_k = 0
                    new_ncc = curr_ncc

                delta_metric = curr_top_k_sum - new_top_k
                delta_ncc = new_ncc - curr_ncc

                # 预训练使用同样的奖励分配逻辑
                reward_lcc = delta_metric * 5.0
                reward_bridge = 0.0

                if delta_ncc == 0:
                    if len(nbr_comms_before) > 1:
                        reward_bridge = (len(nbr_comms_before) - 1) * 10.0
                        reward_bridge *= (1.0 / math.log(max(2, node_degree_before)))

                if delta_ncc > 0:
                    inflation_factor = 1.0 + (curr_ncc / total_nodes) * 10.0
                    reward_ncc = (100.0 + (delta_ncc ** 2) * 30.0) * inflation_factor
                else:
                    reward_ncc = 0.0

                reward = reward_lcc + reward_ncc + reward_bridge
                if reward <= 0: reward = -1.0
                reward = min(reward, 500.0)

                done = (len(removed_nodes) >= target_count)
                feat_next = np.zeros(self.llm.rl_scorer.state_dim)
                self.llm.rl_scorer.memory.push(feat_before, 0, reward, feat_next, done)

                loss = 0
                if step_count % 2 == 0:
                    loss = self.llm.rl_scorer.train_step()

                curr_top_k_sum = new_top_k
                curr_ncc = new_ncc
                step_count += 1

            pbar.set_postfix({'loss': f"{loss:.4f}", 'Size': n_nodes})

        if self.config['save_rl_models']:
            save_path = os.path.join(self.vis_config['models_dir'], "pretrained_finder_small_graphs.pth")
            torch.save(self.llm.rl_scorer.q_net.state_dict(), save_path)

        self.llm.rl_scorer.epsilon = 0.1
        print(f"\n[PRE-TRAIN] Completed.")

    def run_complete_experiment(self, file_path):
        total_episodes = self.config.get('num_experiments', 10)
        print(f"--- Starting Main Experiment on {file_path} (Episodes: {total_episodes}) ---")

        pretrained_path = os.path.join(self.vis_config['models_dir'], "pretrained_finder_small_graphs.pth")
        if self.llm.rl_scorer and os.path.exists(pretrained_path):
            try:
                state_dict = torch.load(pretrained_path, map_location=self.llm.rl_scorer.device)
                self.llm.rl_scorer.q_net.load_state_dict(state_dict)
                self.llm.rl_scorer.target_net.load_state_dict(state_dict)
                self.llm.rl_scorer.epsilon = 0.1
                print(f"[INIT] ✅ Loaded pretrained model.")
            except Exception as e:
                pass

        G_orig = self._load_data(file_path)
        if G_orig is None: return

        base_name = os.path.basename(file_path)
        network_name = os.path.splitext(base_name)[0]
        self.initial_degrees = dict(G_orig.degree())

        learning_history = {'episodes': [], 'final_lccs': [], 'curves': []}
        best_global_lcc = float('inf')
        best_global_seq = []
        best_global_lcc_curve = []
        best_global_ncc_curve = []

        for epi in range(total_episodes):
            print(f"\n>>> Episode {epi + 1}/{total_episodes}")

            lcc_curve, ncc_curve, removed_seq, overlap_history = self._run_single_episode(G_orig, epi, network_name)

            final_lcc = lcc_curve[-1] if lcc_curve else 1.0
            print(f">>> Episode Finished. Final LCC Ratio: {final_lcc:.4f}")

            learning_history['episodes'].append(epi + 1)
            learning_history['final_lccs'].append(final_lcc)
            learning_history['curves'].append(lcc_curve)

            res_subdir = os.path.join(self.vis_config['results_dir'], network_name)
            if not os.path.exists(res_subdir): os.makedirs(res_subdir)

            with open(os.path.join(res_subdir, f"removed_nodes_ep{epi}.txt"), 'w') as f:
                f.write(','.join(map(str, removed_seq)))

            if overlap_history:
                self._plot_overlap(overlap_history, epi, res_subdir)

            if final_lcc < best_global_lcc:
                best_global_lcc = final_lcc
                best_global_seq = removed_seq
                best_global_lcc_curve = lcc_curve
                best_global_ncc_curve = ncc_curve
                print(f"🌟 [New Record] Best LCC updated to {best_global_lcc:.4f}")

            if self.config['save_rl_models'] and self.llm.rl_scorer:
                model_subdir = os.path.join(self.vis_config['models_dir'], network_name)
                if not os.path.exists(model_subdir): os.makedirs(model_subdir)
                torch.save(self.llm.rl_scorer.q_net.state_dict(),
                           os.path.join(model_subdir, f"rl_model_ep{epi + 1}.pth"))

        print(f"\n=== Experiment Completed ===")
        print(f"🏆 Best Performance: LCC = {best_global_lcc:.4f}")

        self._plot_learning_process(learning_history, network_name)
        self._plot_network_best_curves(best_global_lcc_curve, best_global_ncc_curve, network_name)
        best_curves_txt = os.path.join(self.vis_config['results_dir'], network_name,
                                       f"{network_name}_dismantle_curves.txt")
        with open(best_curves_txt, 'w') as f:
            f.write("Step\tLCC_Ratio\tNCC_Ratio\n")
            for step, (l, n) in enumerate(zip(best_global_lcc_curve, best_global_ncc_curve)):
                f.write(f"{step}\t{l:.4f}\t{n:.4f}\n")
        print(f"💾 Curve data saved to {best_curves_txt}")

        best_file_path = os.path.join(self.vis_config['results_dir'], network_name,
                                      f"{network_name}_best_removed_nodes.txt")
        with open(best_file_path, 'w') as f:
            f.write(','.join(map(str, best_global_seq)))

        return best_global_lcc_curve, best_global_ncc_curve

    def _run_single_episode(self, G_orig, exp_idx, network_name):
        G_curr = G_orig.copy()
        total_nodes = G_orig.number_of_nodes()
        self.removed_nodes = []

        curr_lcc_size = len(max(nx.connected_components(G_curr), key=len)) if total_nodes > 0 else 0
        self.lcc_history = [curr_lcc_size]
        self.overlap_history = []

        TOP_K = 10
        curr_top_k_sum = self._get_top_k_sum(G_curr, TOP_K, total_nodes)
        curr_ncc = nx.number_connected_components(G_curr)

        self.ncc_history = [curr_ncc]
        ratio = self.config.get('removal_budget_ratio', 0.2)
        target_count = int(total_nodes * ratio)

        round_idx = 0
        prune_next_view = True
        img_save_dir = os.path.join(self.vis_config['output_dir'], network_name)
        if not os.path.exists(img_save_dir): os.makedirs(img_save_dir)

        zoom_save_dir = os.path.join(self.vis_config['zoomed_dir'], network_name)
        if not os.path.exists(zoom_save_dir): os.makedirs(zoom_save_dir)

        while len(self.removed_nodes) < target_count and G_curr.number_of_nodes() > 0:
            remaining_quota = target_count - len(self.removed_nodes)

            # 判定残局
            current_lcc_ratio = curr_lcc_size / total_nodes
            is_endgame = current_lcc_ratio < 0.1

            # --- 自适应步长 ---
            if current_lcc_ratio > 0.5:
                quota = max(1, int(target_count / 10))
            elif is_endgame:
                quota = max(1, int(target_count / 50))
            else:
                quota = max(1, int(target_count / 20))

            quota = min(quota, remaining_quota)
            if quota <= 0: break

            try:
                comms = nx_comm.louvain_communities(G_curr, seed=42)
                comm_map = {n: i for i, c in enumerate(comms) for n in c}
            except:
                comm_map = {}

            # --- 残局碎片屏蔽 (Size >= 3 Rule) ---
            valid_nodes_for_sampling = list(G_curr.nodes())
            if is_endgame:
                valid_nodes_for_sampling = []
                for component in nx.connected_components(G_curr):
                    if len(component) >= 3:
                        valid_nodes_for_sampling.extend(list(component))
                if not valid_nodes_for_sampling:
                    valid_nodes_for_sampling = list(G_curr.nodes())

            # --- X-Ray 采样：只看社团边界和 Top Degree ---
            candidates = valid_nodes_for_sampling
            if len(candidates) > 500:
                boundary_nodes = []
                if comm_map:
                    for n in candidates:
                        nbr_comms = {comm_map.get(nbr, -1) for nbr in G_curr.neighbors(n)}
                        if len(nbr_comms) > 1:
                            boundary_nodes.append(n)

                top_deg = sorted(candidates, key=lambda x: G_curr.degree(x), reverse=True)[:100]
                priority_set = set(boundary_nodes + top_deg)
                priority_list = list(priority_set)

                shortage = 500 - len(priority_list)
                if shortage > 0:
                    remaining = list(set(candidates) - priority_set)
                    priority_list += random.sample(remaining, min(shortage, len(remaining)))

                candidates = priority_list

            # 1. RL 预测 (纯辅助打分，仅提供 6 维基础特征)
            rl_scores = {}
            if self.llm.rl_scorer:
                stats = {'max_degree': max([d for n, d in G_curr.degree()], default=1)}
                rl_scores, _ = self.llm.rl_scorer.predict_with_exploration(
                    G_curr, candidates, self.removed_nodes, comm_map, stats
                )

            # 2. 可视化
            img_path = os.path.join(img_save_dir, f"ep{exp_idx}_round{round_idx}.png")
            if round_idx == 0: prune_next_view = False

            _, labeled_nodes, _ = self.visualizer.visualize_graph_for_rl(
                G_curr, img_path, rl_scores=rl_scores, removed_nodes=self.removed_nodes,
                title=f"Ep{exp_idx} R{round_idx}", target_count=target_count, prune_graph=prune_next_view, budget=quota
            )

            # 3. LLM 绝对决策权 (RL 的结果只作为参考供 LLM 挑选)
            selected, extra = self.llm.rl_enhanced_query(
                G_orig, G_curr, img_path, labeled_nodes, self.removed_nodes, quota, comm_map, is_endgame=is_endgame,visualizer = self.visualizer, zoom_dir = zoom_save_dir # <=== 传入专属文件夹路径
            )

            # ⚠️ 1-Step Lookahead 已彻底移除，LLM 视觉推理接管残局全局！

            self.overlap_history.append(extra.get('overlap_rate', 0.0))
            if extra.get('prune_requested'): prune_next_view = True

            removed_this_round = []
            prev_metric_val = curr_top_k_sum

            # 4. 执行拆解与计算黄金基线 Reward
            for node in selected:
                if node not in G_curr: continue

                feat_before = None
                if self.llm.rl_scorer:
                    feat_before = self.llm.rl_scorer.extract_node_features(
                        G_curr, node, set(self.removed_nodes), comm_map, {'max_degree': 1}
                    )
                node_degree_before = G_curr.degree(node)
                nbr_comms_before = {comm_map.get(nbr, -1) for nbr in G_curr.neighbors(node)}

                G_curr.remove_node(node)
                self.removed_nodes.append(node)
                removed_this_round.append(node)

                if G_curr.number_of_nodes() > 0:
                    new_top_k = self._get_top_k_sum(G_curr, TOP_K, total_nodes)
                    new_ncc = nx.number_connected_components(G_curr)
                else:
                    new_top_k = 0
                    new_ncc = curr_ncc

                # =================================================================
                # 🏆 Golden Dense Reward (LCC 回调至 5.0，激发 NCC 爆发)
                # =================================================================
                delta_metric = prev_metric_val - new_top_k
                delta_ncc = new_ncc - curr_ncc

                reward_lcc = delta_metric * 5.0  # <--- 已调回 5.0
                reward_bridge = 0.0

                if delta_ncc == 0:
                    if len(nbr_comms_before) > 1:
                        reward_bridge = (len(nbr_comms_before) - 1) * 10.0
                        reward_bridge *= (1.0 / math.log(max(2, node_degree_before)))

                if delta_ncc > 0:
                    inflation_factor = 1.0 + (curr_ncc / total_nodes) * 10.0
                    base_reward = 100.0 * inflation_factor
                    combo_reward = (delta_ncc ** 2) * 30.0 * inflation_factor
                    reward_ncc = base_reward + combo_reward

                    deg_removed = self.initial_degrees.get(node, 0)
                    if deg_removed < 3:
                        reward_ncc += 100.0  # 割点/残局微观狙击奖励
                else:
                    reward_ncc = 0.0

                reward = reward_lcc + reward_ncc + reward_bridge
                if reward <= 0:
                    reward = -0.1
                reward = min(reward, 500.0)

                prev_metric_val = new_top_k
                curr_ncc = new_ncc

                if self.llm.rl_scorer and feat_before is not None:
                    done = (len(self.removed_nodes) >= target_count)
                    feat_next = np.zeros(self.llm.rl_scorer.state_dim)
                    self.llm.rl_scorer.memory.push(feat_before, 0, reward, feat_next, done)

            curr_top_k_sum = prev_metric_val

            if G_curr.number_of_nodes() > 0:
                curr_lcc_size = len(max(nx.connected_components(G_curr), key=len))
            else:
                curr_lcc_size = 0

            self.lcc_history.append(curr_lcc_size)
            self.ncc_history.append(curr_ncc)

            print(
                f"[Ep{exp_idx} R{round_idx}] Removed {len(removed_this_round)}. LCC: {curr_lcc_size / total_nodes:.4f} NCC: {curr_ncc}")

            if self.llm.rl_scorer: self.llm.rl_scorer.train_step()
            round_idx += 1

        normalized_lcc_curve = [x / total_nodes for x in self.lcc_history]
        normalized_ncc_curve = [x / total_nodes for x in self.ncc_history]
        return normalized_lcc_curve, normalized_ncc_curve, self.removed_nodes, self.overlap_history

    def _plot_learning_process(self, history, network_name):
        save_dir = os.path.join(self.vis_config['results_dir'], network_name)
        if not os.path.exists(save_dir): os.makedirs(save_dir)

        plt.figure(figsize=(10, 6))
        episodes = history['episodes']
        final_lccs = history['final_lccs']

        plt.plot(episodes, final_lccs, marker='o', linestyle='-', linewidth=2, color='#d62728', label='Final LCC')
        if len(episodes) > 1:
            z = np.polyfit(episodes, final_lccs, 1)
            p = np.poly1d(z)
            plt.plot(episodes, p(episodes), "b--", alpha=0.5, label='Trend')

        plt.title(f"RL Fine-tuning Effect: LCC Decrease over Episodes\n({network_name})", fontsize=14)
        plt.xlabel("Episode (Training Round)", fontsize=12)
        plt.ylabel("Final Normalized LCC Size", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.legend()
        save_path1 = os.path.join(save_dir, f"{network_name}_learning_trend.png")
        plt.savefig(save_path1)
        plt.close()

        plt.figure(figsize=(10, 6))
        curves = history['curves']
        num_curves = len(curves)
        colors = cm.coolwarm(np.linspace(0, 1, num_curves))

        for i, curve in enumerate(curves):
            label = None
            if i == 0:
                label = f"Ep 1 (Initial)"
            elif i == num_curves - 1:
                label = f"Ep {num_curves} (Final)"

            x_axis = range(len(curve))
            alpha = 0.3 if (0 < i < num_curves - 1) else 1.0
            width = 1.0 if (0 < i < num_curves - 1) else 2.5
            plt.plot(x_axis, curve, color=colors[i], alpha=alpha, linewidth=width, label=label)

        plt.title(f"Dismantling Strategy Evolution\n(Darker Red = Later Episodes)", fontsize=14)
        plt.xlabel("Decision Steps", fontsize=12)
        plt.ylabel("Normalized LCC Size", fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.legend()
        save_path2 = os.path.join(save_dir, f"{network_name}_strategy_evolution.png")
        plt.savefig(save_path2)
        plt.close()

    def _plot_overlap(self, history, epi, save_dir):
        plt.figure(figsize=(10, 5))
        plt.plot(history, marker='o', linestyle='-', color='purple')
        plt.title(f"LLM-RL Alignment (Overlap Rate) - Ep {epi}")
        plt.xlabel("Decision Round")
        plt.ylabel("Overlap Rate (0.0 - 1.0)")
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1.1)
        save_path = os.path.join(save_dir, f"overlap_rate_ep{epi}.png")
        plt.savefig(save_path)
        plt.close()

    def _plot_network_best_curves(self, lcc_curve, ncc_curve, network_name):
        save_dir = os.path.join(self.vis_config['results_dir'], network_name)
        if not os.path.exists(save_dir): os.makedirs(save_dir)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.plot(lcc_curve, color='#d62728', linewidth=2, marker='o', markersize=4)
        ax1.set_title(f"LCC Decline ({network_name})", fontsize=12)
        ax1.set_xlabel("Removal Steps", fontsize=10)
        ax1.set_ylabel("Normalized LCC Size", fontsize=10)
        ax1.grid(True, alpha=0.3)

        ax2.plot(ncc_curve, color='#1f77b4', linewidth=2, marker='^', markersize=4)
        ax2.set_title(f"NCC Growth ({network_name})", fontsize=12)
        ax2.set_xlabel("Removal Steps", fontsize=10)
        ax2.set_ylabel("Normalized NCC (Components / Total Nodes)", fontsize=10)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(save_dir, f"{network_name}_best_performance.png")
        plt.savefig(save_path, dpi=200)
        plt.close()

    def _plot_global_results(self, all_results):
        if not all_results:
            return

        global_dir = os.path.join(self.vis_config['results_dir'], 'global_comparison')
        if not os.path.exists(global_dir):
            os.makedirs(global_dir)

        plt.figure(figsize=(12, 8))
        for net_name, data in all_results.items():
            plt.plot(data['lcc'], label=net_name, linewidth=2.5, alpha=0.8)
        plt.title("Global Comparison: LCC Decomposition Size", fontsize=16, weight='bold')
        plt.xlabel("Removal Steps", fontsize=14)
        plt.ylabel("Normalized LCC Size", fontsize=14)
        plt.legend(fontsize=12, bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(global_dir, "global_LCC_comparison.png"), dpi=300)
        plt.close()

        plt.figure(figsize=(12, 8))
        for net_name, data in all_results.items():
            plt.plot(data['ncc'], label=net_name, linewidth=2.5, alpha=0.8)
        plt.title("Global Comparison: NCC Growth Dynamics", fontsize=16, weight='bold')
        plt.xlabel("Removal Steps", fontsize=14)
        plt.ylabel("Normalized NCC Ratio", fontsize=14)
        plt.legend(fontsize=12, bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(global_dir, "global_NCC_comparison.png"), dpi=300)
        plt.close()

    def _load_data(self, file_path):
        try:
            G = nx.read_adjlist(file_path, comments='#', nodetype=int)
            G = G.to_undirected()
            G.remove_edges_from(nx.selfloop_edges(G))
            return G
        except:
            try:
                import scipy.sparse
                try:
                    adj = scipy.sparse.load_npz(file_path)
                    return nx.from_scipy_sparse_array(adj)
                except Exception:
                    data = np.load(file_path, allow_pickle=True)
                    adj = data['adj_matrix'] if 'adj_matrix' in data else data[data.files[0]]
                    if scipy.sparse.issparse(adj):
                        return nx.from_scipy_sparse_array(adj)
                    return nx.from_numpy_array(adj)
            except:
                return None

    def _get_top_k_sum(self, graph, k, n_total):
        if graph.number_of_nodes() == 0: return 0
        component_sizes = [len(c) for c in nx.connected_components(graph)]
        component_sizes.sort(reverse=True)
        return sum(component_sizes[:k]) / n_total


RLEnhancedExperimentRunner = ExperimentRunner
