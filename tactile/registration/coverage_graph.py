"""覆盖图：记录哪些关键帧互相重叠，并把"被邻居完全盖住"的冗余关键帧设为不活跃。

从 GelSLAM core/coverage_graph.py 移植。去掉了只用于可视化的 create_visible_coverage_graph_msg。
两个 update 函数里"边遍历列表边删元素"的写法照抄原版（见报告"疑似 bug"），不改。
"""
from tactile.registration.keyframe import compute_overlap_weight, compute_revealed_weight


class CoverageNode:
    """覆盖图的一个节点（对应一个关键帧）。"""

    def __init__(self):
        self.is_active = True
        self.neighbor_kidxs = []

    def add_neighbor_kidx(self, neighbor_kidx):
        """加一个重叠邻居。"""
        self.neighbor_kidxs.append(neighbor_kidx)

    def remove_neighbor_kidx(self, neighbor_kidx):
        """删一个重叠邻居。"""
        self.neighbor_kidxs.remove(neighbor_kidx)

    def set_not_active(self):
        """设为不活跃（冗余），同时清空邻居。"""
        self.clear_neighbor_kidxs()
        self.is_active = False

    def clear_neighbor_kidxs(self):
        """清空邻居。"""
        self.neighbor_kidxs = []


class CoverageGraph:
    """覆盖图：coverage_graph[kidx] 是第 kidx 个关键帧的节点。"""

    def __init__(self, overlap_weight_threshold):
        """
        :param overlap_weight_threshold: 重叠量/露出量阈值（原版配置 coverage_graph_overlap_threshold，默认 50）。
        """
        self.overlap_weight_threshold = overlap_weight_threshold
        self.coverage_graph = []

    def __getitem__(self, kidx):
        return self.coverage_graph[kidx]

    def size(self):
        """节点数。"""
        return len(self.coverage_graph)

    def add_new_coverage_nodes(self, updated_size, targeted_size):
        """给新关键帧建节点。"""
        for _ in range(updated_size, targeted_size):
            self.coverage_graph.append(CoverageNode())

    def _prune_neighbors(self, kidx, keyframedb, pose_graph_solutions):
        """检查 kidx 的每个邻居，露出量不够的设为不活跃。原版第 171-186 / 238-253 行，写法原样。"""
        for neighbor_kidx in self.coverage_graph[kidx].neighbor_kidxs:
            revealed_weight = compute_revealed_weight(
                neighbor_kidx, self.coverage_graph[neighbor_kidx].neighbor_kidxs, keyframedb, pose_graph_solutions
            )
            if revealed_weight < self.overlap_weight_threshold:
                for neighbor_kidx_ in self.coverage_graph[neighbor_kidx].neighbor_kidxs:
                    self.coverage_graph[neighbor_kidx_].remove_neighbor_kidx(neighbor_kidx)
                self.coverage_graph[neighbor_kidx].set_not_active()

    def update_wrt_new_keyframes(self, tar_kidxs, keyframedb, pose_graph_solutions, parent_groups_info):
        """新关键帧和同组已有的活跃节点比重叠，然后剪掉冗余节点。coverage_graph.py 第 120 行。"""
        for tar_kidx in tar_kidxs:
            tar_parent_group = parent_groups_info.get_parent_group(tar_kidx, keyframedb)
            for ref_kidx in range(tar_kidx):
                ref_parent_group = parent_groups_info.get_parent_group(ref_kidx, keyframedb)
                if ref_parent_group != tar_parent_group:
                    continue
                if not self.coverage_graph[ref_kidx].is_active:
                    continue
                overlap_weight = compute_overlap_weight(tar_kidx, ref_kidx, keyframedb, pose_graph_solutions)
                if overlap_weight > self.overlap_weight_threshold:
                    self.coverage_graph[ref_kidx].add_neighbor_kidx(tar_kidx)
                    self.coverage_graph[tar_kidx].add_neighbor_kidx(ref_kidx)
            revealed_weight = compute_revealed_weight(
                tar_kidx, self.coverage_graph[tar_kidx].neighbor_kidxs, keyframedb, pose_graph_solutions
            )
            if revealed_weight < self.overlap_weight_threshold:
                for neighbor_kidx in self.coverage_graph[tar_kidx].neighbor_kidxs:
                    self.coverage_graph[neighbor_kidx].remove_neighbor_kidx(tar_kidx)
                self.coverage_graph[tar_kidx].set_not_active()
                continue
            self._prune_neighbors(tar_kidx, keyframedb, pose_graph_solutions)

    def update_wrt_loop_closure(self, original_member_kidxs, new_member_kidxs, keyframedb, pose_graph_solutions):
        """回环合并后，新并进来的关键帧和原组成员重新比重叠，再剪冗余。coverage_graph.py 第 188 行。"""
        for new_kidx in new_member_kidxs:
            if not self.coverage_graph[new_kidx].is_active:
                continue
            self.coverage_graph[new_kidx].clear_neighbor_kidxs()
            for member_kidx in original_member_kidxs:
                if not self.coverage_graph[member_kidx].is_active:
                    continue
                overlap_weight = compute_overlap_weight(new_kidx, member_kidx, keyframedb, pose_graph_solutions)
                if overlap_weight > self.overlap_weight_threshold:
                    self.coverage_graph[member_kidx].add_neighbor_kidx(new_kidx)
                    self.coverage_graph[new_kidx].add_neighbor_kidx(member_kidx)
            revealed_weight = compute_revealed_weight(
                new_kidx, self.coverage_graph[new_kidx].neighbor_kidxs, keyframedb, pose_graph_solutions
            )
            if revealed_weight < self.overlap_weight_threshold:
                for neighbor_kidx in self.coverage_graph[new_kidx].neighbor_kidxs:
                    self.coverage_graph[neighbor_kidx].remove_neighbor_kidx(new_kidx)
                self.coverage_graph[new_kidx].set_not_active()
                continue
            self._prune_neighbors(new_kidx, keyframedb, pose_graph_solutions)
