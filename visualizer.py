import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import os
import math
import matplotlib.patheffects as path_effects
import networkx.algorithms.community as nx_comm
import gc  # [新增] 引入垃圾回收模块 (关键)


class NetworkVisualizer:
    def __init__(self):
        # 使用高对比度色板 'tab20'
        self.cmap_comm = plt.get_cmap('tab20')

    def _extract_focus_subgraph(self, G):
        """[强力剪枝] 只保留核心骨架，避免画图太乱"""
        vis_G = G.copy()
        if nx.is_directed(vis_G): vis_G = vis_G.to_undirected()

        # 1. k-core (k=2) 去除挂件
        try:
            if vis_G.number_of_nodes() > 50:
                vis_G = nx.k_core(vis_G, k=2)
        except:
            pass

        # 2. Top Degree 60% 保留大度节点
        if vis_G.number_of_nodes() > 2000:
            degrees = dict(vis_G.degree())
            sorted_nodes = sorted(degrees, key=degrees.get, reverse=True)
            keep_count = int(len(sorted_nodes) * 0.6)
            top_nodes = set(sorted_nodes[:keep_count])
            vis_G = vis_G.subgraph(top_nodes).copy()
            # 只取最大连通分量
            if vis_G.number_of_nodes() > 0:
                largest_cc = max(nx.connected_components(vis_G), key=len)
                vis_G = vis_G.subgraph(largest_cc).copy()

        if vis_G.number_of_nodes() == 0:
            vis_G = G.copy()

        return vis_G

    def save_zoomed_subgraph(self, G, target_node, save_path, radius=2, comm_map=None):
        """
        提取并保存目标节点的局部子图 (极致视觉纯净版：仅保留中心节点标签)
        """
        import matplotlib.pyplot as plt
        import networkx as nx

        if target_node not in G:
            return False

        # 提取 k-跳 局部子图
        ego_g = nx.ego_graph(G, target_node, radius=radius)
        num_nodes = len(ego_g)

        # 1. 动态画布大小 (基础 10x10，节点每多 10 个画布大 1 圈，上限 20)
        fig_size = min(20, max(10, int(num_nodes / 10) + 8))
        plt.figure(figsize=(fig_size, fig_size))

        # 2. 增强斥力 (k 值变大，把缩在一起的点强行推开)
        pos = nx.spring_layout(ego_g, k=0.8, iterations=100, seed=42)

        # 节点颜色与大小映射
        node_colors = []
        node_sizes = []
        for n in ego_g.nodes():
            if n == target_node:
                node_colors.append('#ff1493')  # 中心节点：醒目深粉色
                node_sizes.append(800)
            else:
                if comm_map and n in comm_map:
                    node_colors.append(plt.cm.tab20(comm_map[n] % 20))
                else:
                    node_colors.append('#cccccc')
                # 邻居节点尺寸再稍微调小一点，突出骨架连线
                node_sizes.append(150)

        # 绘制节点和边
        nx.draw_networkx_nodes(ego_g, pos, node_color=node_colors, node_size=node_sizes, edgecolors='white',
                               linewidths=1.0)
        nx.draw_networkx_edges(ego_g, pos, alpha=0.3, edge_color='#888888', width=1.0)

        # ==========================================
        # 🌟 3. 极致标签过滤：【只保留】中心目标节点的标签
        # ==========================================
        labels = {target_node: str(target_node)}

        # 4. 绘制中心节点标签（稍微调大字号，让其在画面中心一目了然）
        nx.draw_networkx_labels(
            ego_g, pos, labels,
            font_size=16,
            font_weight='bold',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=2.0)
        )

        plt.title(f"Zoomed View: Node {target_node} ({radius}-hop neighborhood)", fontsize=16, pad=20)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        return True
    def _identify_bridges(self, G, communities):
        node_to_comm = {n: i for i, c in enumerate(communities) for n in c}
        bridge_nodes = set()
        inter_edges = []
        intra_edges = []
        bridge_targets = {}

        for u, v in G.edges():
            c_u, c_v = node_to_comm.get(u), node_to_comm.get(v)
            if c_u is not None and c_v is not None and c_u != c_v:
                inter_edges.append((u, v))
                bridge_nodes.add(u)
                bridge_nodes.add(v)

                if u not in bridge_targets: bridge_targets[u] = set()
                bridge_targets[u].add(c_v)
                if v not in bridge_targets: bridge_targets[v] = set()
                bridge_targets[v].add(c_u)
            else:
                intra_edges.append((u, v))

        for bn in bridge_nodes:
            if bn in node_to_comm:
                if bn not in bridge_targets: bridge_targets[bn] = set()
                bridge_targets[bn].add(node_to_comm[bn])

        return bridge_nodes, inter_edges, intra_edges, node_to_comm, bridge_targets

    def _compute_bridge_physics_layout(self, bridge_nodes, bridge_targets, meta_pos):
        """[物理模拟] 利用斥力把桥节点炸开"""
        if not bridge_nodes: return {}

        physics_G = nx.Graph()
        fixed_nodes = []
        fixed_pos = {}
        for comm_id, coord in meta_pos.items():
            anchor_id = -1000 - comm_id
            physics_G.add_node(anchor_id)
            fixed_nodes.append(anchor_id)
            fixed_pos[anchor_id] = coord

        active_nodes = []
        for bn in bridge_nodes:
            physics_G.add_node(bn)
            active_nodes.append(bn)
            if bn in bridge_targets:
                for target_comm in bridge_targets[bn]:
                    anchor_id = -1000 - target_comm
                    if anchor_id in fixed_nodes:
                        physics_G.add_edge(bn, anchor_id, weight=0.1)

        try:
            phys_pos = nx.spring_layout(
                physics_G,
                pos=fixed_pos,
                fixed=fixed_nodes,
                k=20.0,
                iterations=300,
                weight='weight',
                seed=42
            )
        except:
            return {}

        return {n: phys_pos[n] for n in active_nodes if n in phys_pos}

    def _compute_fixed_ring_layout(self, G, communities, bridge_nodes, bridge_targets):
        """[布局核心] 环形社团 + 桥接爆炸"""
        pos = {}
        num_comms = len(communities)
        if num_comms == 0: return nx.spring_layout(G)

        comm_radii = {i: math.sqrt(len(c)) for i, c in enumerate(communities)}
        max_comm_r = max(comm_radii.values()) if comm_radii else 1.0

        gap_factor = 6.0
        ring_circumference = num_comms * (max_comm_r * 2 * gap_factor)
        ring_radius = ring_circumference / (2 * math.pi)
        ring_radius = max(ring_radius, max_comm_r * 10.0)

        meta_pos = {}
        sorted_indices = sorted(range(num_comms), key=lambda i: len(communities[i]), reverse=True)
        reordered = sorted_indices[::2] + sorted_indices[1::2]

        for idx, comm_id in enumerate(reordered):
            angle = 2 * math.pi * idx / num_comms
            meta_pos[comm_id] = np.array([
                ring_radius * math.cos(angle),
                ring_radius * math.sin(angle)
            ])

        bridge_pos_map = self._compute_bridge_physics_layout(bridge_nodes, bridge_targets, meta_pos)

        for i, comm_nodes in enumerate(communities):
            subg = G.subgraph(comm_nodes)
            center = meta_pos[i]
            limit_radius = comm_radii[i] * 0.9

            sub_pos = nx.spring_layout(subg, k=1.5 / math.sqrt(len(comm_nodes) + 1), seed=42)
            sub_coords = np.array(list(sub_pos.values()))
            if len(sub_coords) > 0:
                sub_coords -= sub_coords.mean(axis=0)
                max_d = np.max(np.linalg.norm(sub_coords, axis=1))
                if max_d > 0: sub_coords /= max_d

            for n_id, coord in zip(sub_pos.keys(), sub_coords):
                if n_id in bridge_nodes and n_id in bridge_pos_map:
                    pos[n_id] = bridge_pos_map[n_id]
                else:
                    dist = np.linalg.norm(coord)
                    direction = coord / dist if dist > 0 else np.array([1, 0])
                    deg = subg.degree(n_id)
                    r_factor = (0.5 + 0.5 * np.random.random()) if deg > 3 else (dist * 0.6)
                    pos[n_id] = center + direction * (r_factor * limit_radius)

        return pos

    def _normalize_positions(self, pos):
        if not pos: return pos
        coords = np.array(list(pos.values()))
        coords -= coords.mean(axis=0)
        max_val = np.max(np.abs(coords))
        if max_val == 0: return pos
        return {n: p / max_val for n, p in pos.items()}

    def visualize_graph_for_rl(self, G, save_path, mode="process", rl_scores=None, removed_nodes=None, title="",
                               target_count=None, prune_graph=True, budget=20):
        # [修改] 保持您要求的原始大小 (24, 24)
        plt.figure(figsize=(24, 24), dpi=100)

        if rl_scores is None: rl_scores = {}
        if removed_nodes is None: removed_nodes = []

        num_removed = len(removed_nodes)
        denominator = target_count if target_count is not None else max(1, num_removed)
        pct = (num_removed / denominator * 100) if denominator > 0 else 0
        progress_log = f"Progress: {num_removed}/{denominator} ({pct:.1f}%)"

        if prune_graph:
            vis_G = self._extract_focus_subgraph(G)
            prune_status = "[Pruned]"
        else:
            vis_G = G.copy()
            prune_status = "[Full]"

        if vis_G.number_of_nodes() == 0:
            plt.close('all')
            return [], [], {}

        # --- [逻辑修改：过滤掉微型社团] ---
        try:
            comms_raw = list(nx_comm.louvain_communities(vis_G, seed=42))
            valid_comms = [list(c) for c in comms_raw if len(c) >= 3]
            valid_nodes_set = set()
            for c in valid_comms:
                valid_nodes_set.update(c)

            if not valid_nodes_set:
                valid_comms = [list(vis_G.nodes())]
            else:
                vis_G = vis_G.subgraph(valid_nodes_set).copy()
        except:
            valid_comms = [list(vis_G.nodes())]
        # -------------------------------

        bridge_nodes, inter_edges, intra_edges, node_to_comm, bridge_targets = self._identify_bridges(vis_G,
                                                                                                      valid_comms)
        raw_pos = self._compute_fixed_ring_layout(vis_G, valid_comms, bridge_nodes, bridge_targets)

        for n in vis_G.nodes():
            if n not in raw_pos: raw_pos[n] = np.random.rand(2)

        pos = self._normalize_positions(raw_pos)

        vis_nodes = list(vis_G.nodes())
        candidates = []
        for n in vis_nodes:
            deg = vis_G.degree(n)
            rl_val = rl_scores.get(n, 0)
            score = deg * 10 + rl_val * 500
            if n in bridge_nodes: score += 1e9
            candidates.append((n, score))

        limit_k = int(budget * 2.0)
        limit_k = max(10, min(60, limit_k))

        sorted_candidates = sorted(candidates, key=lambda x: x[1], reverse=True)
        top_candidates = set([x[0] for x in sorted_candidates[:limit_k]])

        foreground_nodes = []
        background_nodes = []
        fg_colors, fg_sizes, fg_edge_colors, fg_lws = [], [], [], []
        bg_colors, bg_sizes = [], []
        UNIFORM_SIZE = 250

        for n in vis_nodes:
            cid = node_to_comm.get(n, 0)
            base_color = self.cmap_comm(cid % 20)

            if n in top_candidates:
                foreground_nodes.append(n)
                fg_colors.append(base_color)
                is_gold = (rl_scores.get(n, 0) > 0.6)
                if is_gold:
                    fg_sizes.append(UNIFORM_SIZE + 150)
                    fg_edge_colors.append('#FFD700')
                    fg_lws.append(5.0)
                else:
                    fg_sizes.append(UNIFORM_SIZE + 50)
                    fg_edge_colors.append('#333333')
                    fg_lws.append(2.0)
            else:
                background_nodes.append(n)
                bg_colors.append(base_color)
                bg_sizes.append(UNIFORM_SIZE)

        # 绘图
        if background_nodes:
            nx.draw_networkx_nodes(vis_G, pos, nodelist=background_nodes,
                                   node_color=bg_colors, node_size=bg_sizes,
                                   alpha=0.7, edgecolors='none')

        if inter_edges:
            nx.draw_networkx_edges(vis_G, pos, edgelist=inter_edges,
                                   alpha=0.3, edge_color='#AAAAAA', width=1.0)
        if intra_edges:
            nx.draw_networkx_edges(vis_G, pos, edgelist=intra_edges,
                                   alpha=0.05, edge_color='#DDDDDD', width=0.5)

        if foreground_nodes:
            nx.draw_networkx_nodes(vis_G, pos, nodelist=foreground_nodes,
                                   node_color=fg_colors, node_size=fg_sizes,
                                   edgecolors=fg_edge_colors, linewidths=fg_lws, alpha=1.0)

            final_labels_dict = {n: str(n) for n in foreground_nodes}
            text_items = nx.draw_networkx_labels(vis_G, pos, labels=final_labels_dict,
                                                 font_size=14, font_weight='bold', font_color='black')
            if text_items:
                for t in text_items.values():
                    t.set_path_effects([path_effects.withStroke(linewidth=3, foreground='white')])

        plt.title(f"{title} {prune_status} (Top {limit_k} Candidates)\n{progress_log}", fontsize=24, weight='bold',
                  pad=20)
        plt.axis('off')
        plt.tight_layout()

        if os.path.dirname(save_path): os.makedirs(os.path.dirname(save_path), exist_ok=True)

        plt.savefig(save_path, dpi=120, bbox_inches='tight')

        # === [核心修复] 彻底清理内存，解决 OOM ===
        plt.clf()  # 清除当前 Figure 的内容
        plt.close('all')  # 关闭所有 Figure 窗口
        gc.collect()  # 强制让 Python 立即回收内存
        # ========================================

        print(f"[VIS] Saved CLEAN layout to {save_path}")
        return list(vis_G.nodes()), list(foreground_nodes), pos