"""位姿图：里程计边、回环检测（SIFT+RANSAC 粗配，NormalFlow 精配验收）、GTSAM 优化。

从 GelSLAM core/pose_graph.py 移植。改动：
- 噪声 sigma、RANSAC 参数从配置读（默认值和原版一样）。
- 记录每条边（含被 NormalFlow 拒掉的回环候选），写 edges.csv 用。
- 去掉 g2o/pickle 存盘。
单位：GTSAM 里平移是毫米，PoseGraphSolutions 里是米（和原版一致）。
"""
import logging

import cv2
import gtsam
import numpy as np
from normalflow.registration import LoseTrackError, normalflow

from tactile.registration.geometry import M2T, matrix_in_m, matrix_in_mm

logger = logging.getLogger("tactile.registration")


class PoseGraph:
    """位姿图。节点下标就是关键帧库下标 kidx。"""

    def __init__(self, pose_graph_config):
        """
        :param pose_graph_config: 配置 registration.pose_graph 一节。
        """
        self.cfg = pose_graph_config
        sigmas = np.array(list(pose_graph_config["noise_sigma_rot"]) + list(pose_graph_config["noise_sigma_trans_mm"]),
                          dtype=np.float64)
        self.noise = gtsam.noiseModel.Diagonal.Sigmas(sigmas)
        self.graph = gtsam.NonlinearFactorGraph()
        self.graph_init = gtsam.Values()
        self.graph_result = None
        # 每个跟踪段一个先验因子，这里记它在图里的下标；被合并掉的段记 -1
        self.prior_factor_idxs = []
        # 给 edges.csv 用的边记录：(kidx_a, kidx_b, type, accepted)
        self.edge_records = []

    def add_odometry_factors(self, keyframedb, updated_size, targeted_size):
        """给新关键帧加里程计边（同一段内相邻关键帧）或新段先验，并设优化初值。pose_graph.py 第 32 行。"""
        if self.graph_result is not None:
            self.graph_init = gtsam.Values(self.graph_result)
            start_T_ref = matrix_in_m(self.graph_result.atPose3(updated_size - 1).matrix()).astype(np.float32)
        for kidx in range(updated_size, targeted_size):
            keyframe = keyframedb[kidx]
            if keyframe.is_new_trial():
                prior_mean = gtsam.Pose3(np.eye(4))
                self.graph.add(gtsam.PriorFactorPose3(kidx, prior_mean, self.noise))
                self.prior_factor_idxs.append(self.graph.size() - 1)
                self.graph_init.insert(kidx, prior_mean)
                start_T_ref = np.eye(4, dtype=np.float32)
            else:
                odometry = gtsam.Pose3(matrix_in_mm(keyframe.ref_T_curr))
                self.graph.add(gtsam.BetweenFactorPose3(kidx - 1, kidx, odometry, self.noise))
                self.edge_records.append((kidx - 1, kidx, "odometry", 1))
                start_T_curr = start_T_ref @ keyframe.ref_T_curr
                self.graph_init.insert(kidx, gtsam.Pose3(matrix_in_mm(start_T_curr)))

    def detect_and_add_loops(self, keyframedb, tar_kidx, coverage_graph):
        """拿目标关键帧和之前所有（覆盖集里活跃的）关键帧找回环，找到就加回环边。pose_graph.py 第 64 行。

        :return: 回环成功的关键帧下标列表。
        """
        tar_keyframe = keyframedb[tar_kidx]
        tar_group = tar_keyframe.trial_group
        matched_kidxs = []
        for ref_kidx in range(tar_kidx):
            ref_keyframe = keyframedb[ref_kidx]
            ref_group = ref_keyframe.trial_group
            # 同一段里紧挨着的上一个关键帧已经有里程计边，跳过
            if ref_group == tar_group and ref_kidx == tar_kidx - 1:
                continue
            if len(ref_keyframe.kp) == 0 or len(tar_keyframe.kp) == 0:
                continue
            if ref_kidx < coverage_graph.size():
                if not coverage_graph[ref_kidx].is_active:
                    continue
            # SIFT 匹配 + RANSAC 求 2D 相似变换
            bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
            matches = bf.match(ref_keyframe.des, tar_keyframe.des)
            M, inliers = cv2.estimateAffinePartial2D(
                np.float32([ref_keyframe.kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2),
                np.float32([tar_keyframe.kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2),
                maxIters=self.cfg["ransac_max_iters"],
                ransacReprojThreshold=self.cfg["ransac_reproj_threshold"],
            )
            if inliers is None or M is None:
                continue
            lcsift_tar_T_ref = M2T(M, tar_keyframe.L.shape[1], tar_keyframe.L.shape[0], tar_keyframe.ppmm)
            lcsift_score = np.sum(inliers)
            if lcsift_score < self.cfg["min_sift_inliers"]:
                continue
            # NormalFlow 精配，同时用 SCR/CCS 验收
            try:
                lcnf_tar_T_ref = normalflow(
                    ref_keyframe.N, ref_keyframe.C, ref_keyframe.H, ref_keyframe.L,
                    tar_keyframe.N, tar_keyframe.C, tar_keyframe.H, tar_keyframe.L,
                    lcsift_tar_T_ref,
                    tar_keyframe.ppmm,
                    scr_threshold=self.cfg["scr_threshold"],
                    ccs_threshold=self.cfg["ccs_threshold"],
                )
            except LoseTrackError:
                self.edge_records.append((ref_kidx, tar_kidx, "loop", 0))
                logger.debug("回环候选被 NormalFlow 拒绝：%d - %d（SIFT 内点 %d）", ref_kidx, tar_kidx, lcsift_score)
                continue
            matched_kidxs.append(ref_kidx)
            self.edge_records.append((ref_kidx, tar_kidx, "loop", 1))
            odometry = gtsam.Pose3(matrix_in_mm(np.linalg.inv(lcnf_tar_T_ref)))
            self.graph.add(gtsam.BetweenFactorPose3(ref_kidx, tar_kidx, odometry, self.noise))
        return matched_kidxs

    def remove_prior_factors(self, removed_trial_groups):
        """删掉被合并的跟踪段的先验因子。pose_graph.py 第 143 行。"""
        for trial_group in removed_trial_groups:
            self.graph.remove(self.prior_factor_idxs[trial_group])
            self.prior_factor_idxs[trial_group] = -1

    def solve(self):
        """Levenberg-Marquardt 优化，返回每个关键帧的位姿（米）。pose_graph.py 第 153 行。"""
        optimizer = gtsam.LevenbergMarquardtOptimizer(self.graph, self.graph_init)
        self.graph_result = optimizer.optimize()
        solved = []
        for kidx in range(self.graph_result.size()):
            solved.append(matrix_in_m(self.graph_result.atPose3(kidx).matrix()).astype(np.float32))
        return PoseGraphSolutions(solved)


class PoseGraphSolutions:
    """位姿图优化结果：第 kidx 个元素是 start_T_kf（关键帧 → 它所在组的"起点"坐标系，平移单位米）。"""

    def __init__(self, solved_start_T_currs=None):
        self.solved_start_T_currs = solved_start_T_currs if solved_start_T_currs is not None else []

    def __getitem__(self, idx):
        return self.solved_start_T_currs[idx]

    def size(self):
        """有多少个关键帧的位姿。"""
        return len(self.solved_start_T_currs)
