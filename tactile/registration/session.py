"""离线配准总流程：把 GelSLAM gelslam_offline.py 的主循环（第 111-276 行）包成一个类。

用法：
    session = RegistrationSession(mm_per_px, registration_config)
    for 每个 Frame:  session.process_frame(frame, video_fid)
    result = session.finalize()

finalize 返回的位姿和网格已经换成接口约定的世界坐标系（被保留的最大组里第一个关键帧）、单位 mm。
另外 finalize 还返回三种只用于跟踪评测的位姿（接口约定 v0.5，都在位姿图起点系、不做世界系变换）：
poses_odometry（每个关键帧只靠跟踪链）、frame_poses（每帧，优化后）、frame_poses_odometry（每帧，只靠跟踪链）。
"""
import logging

import numpy as np

from tactile.registration.coverage_graph import CoverageGraph
from tactile.registration.geometry import pointcloud2mesh
from tactile.registration.keyframe import KeyFrameDB, compute_adjusted_pointcloud
from tactile.registration.parent_groups_info import ParentGroupsInfo
from tactile.registration.pose_graph import PoseGraph, PoseGraphSolutions
from tactile.registration.tracker import Tracker

logger = logging.getLogger("tactile.registration")


def _to_mm(T_m):
    """4×4 位姿平移部分 米 → 毫米，返回 float64。"""
    T = np.array(T_m, dtype=np.float64)
    T[:3, 3] *= 1000.0
    return T


class RegistrationSession:
    """一次扫描的配准：跟踪 → 关键帧入库 → 回环 → 位姿图优化 → 覆盖图，最后拼网格。"""

    def __init__(self, mm_per_px, registration_config):
        """
        :param mm_per_px: 每像素多少毫米。
        :param registration_config: 配置文件 registration: 一节。
        """
        self.cfg = registration_config
        self.mm_per_px = mm_per_px
        self.tracker = Tracker(mm_per_px, registration_config["track"])
        self.keyframedb = KeyFrameDB(mm_per_px, registration_config["sift"])
        self.pose_graph = PoseGraph(registration_config["pose_graph"])
        self.pose_graph_solutions = PoseGraphSolutions()
        self.parent_groups_info = ParentGroupsInfo()
        self.overlap_threshold = registration_config["pose_graph"]["coverage_graph_overlap_threshold"]
        self.coverage_graph = CoverageGraph(self.overlap_threshold)
        # 每个跟踪成功的帧记一条：视频帧号 → (参考关键帧 kid, ref_T_curr 米)。只用于输出逐帧位姿，不影响算法
        self.frame_tracks = {}

    def process_frame(self, frame, video_fid):
        """处理一帧（sensor 模块算好的 Frame）。没接触的帧直接跳过。"""
        out = self.tracker.track(frame, video_fid)
        if out is None:
            return
        frame_result, new_kfs = out
        self.frame_tracks[video_fid] = (int(frame_result.ref_kid),
                                        np.array(frame_result.ref_T_curr, dtype=np.float64))
        for new_kf in new_kfs:
            self._insert_and_close_loops(new_kf)

    def _insert_and_close_loops(self, new_kf):
        """新关键帧入库并做一轮回环 + 优化 + 覆盖图更新。对应 gelslam_offline.py 第 119-181 行，顺序不变。"""
        kdb, pg, pgi, cg = self.keyframedb, self.pose_graph, self.parent_groups_info, self.coverage_graph
        kdb.insert(new_kf)
        targeted_size = kdb.size()
        updated_size = self.pose_graph_solutions.size()
        pg.add_odometry_factors(kdb, updated_size, targeted_size)
        tar_kidx = targeted_size - 1
        matched_kidxs = pg.detect_and_add_loops(kdb, tar_kidx, cg)
        if matched_kidxs:
            logger.info("回环：关键帧 %d 与 %s 匹配成功", tar_kidx, matched_kidxs)
        pgi.update_wrt_new_keyframes(kdb, updated_size, targeted_size)
        original_member_kidxs, new_member_kidxs, other_kidxs, removed_trial_groups = pgi.update_wrt_loop_closure(
            kdb, tar_kidx, matched_kidxs, updated_size
        )
        pg.remove_prior_factors(removed_trial_groups)
        self.pose_graph_solutions = pg.solve()
        cg.add_new_coverage_nodes(updated_size, targeted_size)
        cg.update_wrt_new_keyframes(other_kidxs, kdb, self.pose_graph_solutions, pgi)
        cg.update_wrt_loop_closure(original_member_kidxs, new_member_kidxs, kdb, self.pose_graph_solutions)
        logger.info("回环轮结束：独立组数 %d，最大组关键帧 %d/%d",
                    np.unique(pgi.parent_groups).size, np.max(pgi.parent_group_sizes),
                    np.sum(pgi.parent_group_sizes))

    def finalize(self, progress_callback=None):
        """扫描结束后拼网格、整理位姿。对应 gelslam_offline.py 第 237-276 行。

        :return: 字典
            keyframes: [{kid, fid, trial, n_contact}]
            poses: [{kid, group, kept, T(4×4, mm, 世界系或本组系)}]
            edges: [{kid_a, kid_b, type, accepted}]
            vertices_mm, faces: 网格（世界系，mm）
            T_world_start: 4×4（mm）。位姿图"起点"坐标系 → 世界系；GelSLAM 原版网格就在起点系里
        """
        kdb, pgi, sols = self.keyframedb, self.parent_groups_info, self.pose_graph_solutions
        n = sols.size()
        if n == 0:
            raise RuntimeError("整段视频没有产生任何关键帧（可能一直没接触），无法拼网格")
        active_parent_group = pgi.get_largest_parent_group()
        active_kidxs = [k for k in range(n) if pgi.get_parent_group(k, kdb) == active_parent_group]
        # 重新建一个干净的覆盖图，只含最大组
        coverage_graph = CoverageGraph(self.overlap_threshold)
        coverage_graph.add_new_coverage_nodes(0, n)
        coverage_graph.update_wrt_new_keyframes(active_kidxs, kdb, sols, pgi)
        if progress_callback:
            progress_callback("registration", 1.0, "配准与覆盖图已完成")
            progress_callback("meshing", 0.0, "开始网格融合")
        # 拼网格（米，起点系）。顶点和面的顺序与 open3d 的 mesh += 一样
        dist_threshold = self.cfg["mesh"]["backproj_dist_threshold_m"]
        all_v, all_f, offset, n_used = [], [], 0, 0
        for index, kidx in enumerate(active_kidxs):
            if progress_callback:
                progress_callback("meshing", index / len(active_kidxs) * .85, "融合关键帧 {}/{}".format(index + 1, len(active_kidxs)))
            if not coverage_graph[kidx].is_active:
                continue
            pc = compute_adjusted_pointcloud(kidx, coverage_graph[kidx].neighbor_kidxs, kdb, sols, dist_threshold)
            v, f = pointcloud2mesh(pc, kdb[kidx].C)
            all_v.append(v)
            all_f.append(f + offset)
            offset += len(v)
            n_used += 1
        vertices_m = np.concatenate(all_v, axis=0).astype(np.float64)
        faces = np.concatenate(all_f, axis=0)
        logger.info("最大组 %d：%d 个关键帧，其中 %d 个在覆盖图里活跃并参与拼网格",
                    active_parent_group, len(active_kidxs), n_used)

        # 世界系 = 最大组里第一个关键帧
        world_kidx = active_kidxs[0]
        T_world_start = np.linalg.inv(_to_mm(sols[world_kidx]))
        rot_deg = np.degrees(np.arccos(np.clip((np.trace(T_world_start[:3, :3]) - 1) / 2, -1, 1)))
        logger.info("世界系 = 关键帧 %d；它在位姿图起点系里偏离单位阵：转角 %.4f°，平移 %.4f mm",
                    kdb[world_kidx].kid, rot_deg, np.linalg.norm(T_world_start[:3, 3]))
        vertices_mm = vertices_m * 1000.0
        vertices_mm = vertices_mm @ T_world_start[:3, :3].T + T_world_start[:3, 3]

        # 每组各自的参考关键帧（组里第一个），kept=0 的组位姿相对它
        group_of = [int(pgi.get_parent_group(k, kdb)) for k in range(n)]
        first_of_group = {}
        for k in range(n):
            first_of_group.setdefault(group_of[k], k)
        poses = []
        for k in range(n):
            T_ref_start = np.linalg.inv(_to_mm(sols[first_of_group[group_of[k]]]))
            poses.append({"kid": kdb[k].kid, "group": group_of[k],
                          "kept": int(group_of[k] == active_parent_group),
                          "T": T_ref_start @ _to_mm(sols[k])})
        edges = [{"kid_a": kdb[a].kid, "kid_b": kdb[b].kid, "type": t, "accepted": acc}
                 for a, b, t, acc in self.pose_graph.edge_records]
        keyframes = [{"kid": kf.kid, "fid": kf.fid, "trial": kf.trial_group, "n_contact": int(np.sum(kf.C))}
                     for kf in kdb.keyframes]
        n_loop = sum(1 for e in edges if e["type"] == "loop" and e["accepted"])
        n_rej = sum(1 for e in edges if e["type"] == "loop" and not e["accepted"])
        logger.info("关键帧共 %d 个，跟踪段 %d 个，回环 %d 条（另有 %d 个候选被 NormalFlow 拒绝）",
                    n, kdb.curr_trial_group + 1, n_loop, n_rej)
        poses_odometry, frame_poses, frame_poses_odometry = self._tracking_poses(group_of, active_parent_group)
        return {"keyframes": keyframes, "poses": poses, "edges": edges,
                "vertices_mm": vertices_mm, "faces": faces, "T_world_start": T_world_start,
                "poses_odometry": poses_odometry, "frame_poses": frame_poses,
                "frame_poses_odometry": frame_poses_odometry}

    def _tracking_poses(self, group_of, active_parent_group):
        """整理跟踪评测用的三种位姿（单位 mm，位姿图起点系，不做世界系变换）。

        - 关键帧里程计位姿：同一跟踪段内把 ref_T_curr 连乘，新段开头重新从单位阵开始（没有回环、没有优化，
          就是论文里 NF-KF 的结果）。
        - 逐帧优化位姿 = 参考关键帧的优化位姿 × 这一帧相对参考关键帧的跟踪结果。
        - 逐帧里程计位姿 = 参考关键帧的里程计位姿 × 同一个跟踪结果。
        本身是关键帧的帧，直接用这个关键帧自己的位姿（kid_ref 写它自己）。

        :param group_of: 每个关键帧所在的组号（finalize 里算好的）。
        :param active_parent_group: 被保留的最大组的组号。
        :return: (poses_odometry, frame_poses, frame_poses_odometry)
            poses_odometry: [{kid, group(=跟踪段号), kept(=1), T}]
            frame_poses / frame_poses_odometry: [{fid, kid_ref, group, kept, valid, T}]，跟踪成功的帧才有；
            没接触的帧由 pipeline 按视频总帧数补成 valid=0。
        """
        kdb, sols = self.keyframedb, self.pose_graph_solutions
        n = sols.size()
        # 关键帧里程计位姿（米）
        odo_m = []
        for k in range(n):
            kf = kdb[k]
            if kf.is_new_trial():
                odo_m.append(np.eye(4))
            else:
                odo_m.append(odo_m[k - 1] @ np.array(kf.ref_T_curr, dtype=np.float64))
        poses_odometry = [{"kid": kdb[k].kid, "group": int(kdb[k].trial_group), "kept": 1, "T": _to_mm(odo_m[k])}
                          for k in range(n)]

        kidx_of_kid = {kdb[k].kid: k for k in range(n)}
        kidx_of_fid = {kdb[k].fid: k for k in range(n)}
        frame_poses, frame_poses_odometry = [], []
        for fid in sorted(self.frame_tracks):
            if fid in kidx_of_fid:
                k = kidx_of_fid[fid]
                ref_T_curr = np.eye(4)
            else:
                ref_kid, ref_T_curr = self.frame_tracks[fid]
                k = kidx_of_kid[ref_kid]
            kept = int(group_of[k] == active_parent_group)
            T_opt = np.array(sols[k], dtype=np.float64) @ ref_T_curr
            T_odo = odo_m[k] @ ref_T_curr
            frame_poses.append({"fid": fid, "kid_ref": kdb[k].kid, "group": group_of[k], "kept": kept,
                                "valid": 1, "T": _to_mm(T_opt)})
            frame_poses_odometry.append({"fid": fid, "kid_ref": kdb[k].kid, "group": int(kdb[k].trial_group),
                                         "kept": 1, "valid": 1, "T": _to_mm(T_odo)})
        return poses_odometry, frame_poses, frame_poses_odometry
