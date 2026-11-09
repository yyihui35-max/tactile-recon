"""关键帧和关键帧库。从 GelSLAM core/keyframe.py 移植。

改动：
- ROS 消息 KeyFrameMsg 换成普通对象 NewKeyFrame（见 tracker.py），不再经过 CvBridge。
- 去掉只用于可视化的降采样（downsampled_*、viz_level），拼网格只用全分辨率。
- 去掉 pickle 存盘（save/load），我们按接口约定写 npz。
- 关键帧多存一份梯度 G（接口约定要求写进 local/），算法里不用它。
- SIFT 参数从配置读（默认值和原版一样）。
"""
import logging

import cv2
import numpy as np
from normalflow.utils import height2pointcloud

from tactile.registration.geometry import (
    get_backproj_weights,
    get_backproj_weights_and_pointcloud,
    get_sift_features,
    mask2weight,
)

logger = logging.getLogger("tactile.registration")


def compute_overlap_weight(tar_kidx, ref_kidx, keyframedb, pose_graph_solutions):
    """两个关键帧的重叠量：把参考帧点云投到目标帧，累加目标帧权重。keyframe.py 第 55 行。

    两帧按压方向（z 轴）夹角超过 90° 时直接认为不重叠。
    """
    start_T_tar = pose_graph_solutions[tar_kidx]
    tar_keyframe = keyframedb[tar_kidx]
    start_T_ref = pose_graph_solutions[ref_kidx]
    ref_keyframe = keyframedb[ref_kidx]
    cos_angle = start_T_ref[:3, 2] @ start_T_tar[:3, 2]
    if cos_angle < 0:
        return 0.0
    tar_T_ref = np.linalg.inv(start_T_tar) @ start_T_ref
    W_backproj = get_backproj_weights(tar_keyframe.W, ref_keyframe.pointcloud, tar_T_ref, tar_keyframe.ppmm)
    return np.sum(W_backproj)


def compute_revealed_weight(tar_kidx, neighbor_kidxs, keyframedb, pose_graph_solutions):
    """目标关键帧里没被邻居盖住的权重之和（"露出来"的量）。keyframe.py 第 82 行。"""
    tar_keyframe = keyframedb[tar_kidx]
    start_T_tar = pose_graph_solutions[tar_kidx]
    if len(neighbor_kidxs) == 0:
        return np.sum(tar_keyframe.W[tar_keyframe.C])
    W_tar_backprojs = []
    for neighbor_kidx in neighbor_kidxs:
        neighbor_keyframe = keyframedb[neighbor_kidx]
        start_T_neighbor = pose_graph_solutions[neighbor_kidx]
        neighbor_T_tar = np.linalg.inv(start_T_neighbor) @ start_T_tar
        W_tar_backprojs.append(
            get_backproj_weights(neighbor_keyframe.W, tar_keyframe.pointcloud, neighbor_T_tar, tar_keyframe.ppmm)
        )
    W_tar_coverage = np.max(W_tar_backprojs, axis=0)
    revealed_weight = np.sum(
        tar_keyframe.W[tar_keyframe.C] - np.min([tar_keyframe.W[tar_keyframe.C], W_tar_coverage], axis=0)
    )
    return revealed_weight


def compute_adjusted_pointcloud(tar_kidx, neighbor_kidxs, keyframedb, pose_graph_solutions, dist_threshold):
    """目标关键帧和邻居按权重平均后的点云，变换到位姿图坐标系（米）。keyframe.py 第 117 行（viz_level=0）。

    :param dist_threshold: 邻居高度和自己相差超过这么多（米）就不参与平均，原版默认 3e-3。
    """
    tar_keyframe = keyframedb[tar_kidx]
    start_T_tar = pose_graph_solutions[tar_kidx]
    weights_total = np.ones((tar_keyframe.pointcloud.shape[0], 1), dtype=np.float32) * 1e-8 + \
        tar_keyframe.W[tar_keyframe.C].reshape(-1, 1)
    weighted_pointcloud_total = tar_keyframe.pointcloud * weights_total
    for neighbor_kidx in neighbor_kidxs:
        neighbor_keyframe = keyframedb[neighbor_kidx]
        start_T_neighbor = pose_graph_solutions[neighbor_kidx]
        neighbor_T_tar = np.linalg.inv(start_T_neighbor) @ start_T_tar
        weights_backproj, pointcloud_backproj = get_backproj_weights_and_pointcloud(
            neighbor_keyframe.H,
            neighbor_keyframe.W,
            tar_keyframe.pointcloud,
            neighbor_T_tar,
            tar_keyframe.ppmm,
            dist_threshold,
        )
        weights_total += weights_backproj
        weighted_pointcloud_total += weights_backproj * pointcloud_backproj
    pointcloud = weighted_pointcloud_total / weights_total
    pointcloud = np.dot(start_T_tar[:3, :3], pointcloud.T).T + start_T_tar[:3, 3]
    return pointcloud


class KeyFrame:
    """一个关键帧：形貌数组 + 编号 + 相对上一关键帧的位姿 + SIFT 特征。

    属性：H（像素）、C、N、L、G、W（权重图）、pointcloud（接触点点云，米）、ppmm（每像素毫米）、
    kid（关键帧编号）、fid（视频帧号）、trial_group（跟踪段号）、new_trial_flag（是否新段开头）、
    ref_T_curr（本帧 → 上一关键帧，米；新段开头为单位阵）、kp/des（SIFT）。
    """

    def __init__(self, H, C, N, L, G, kid, fid, trial_group, new_trial_flag, ref_T_curr, ppmm, sift_config):
        self.H = H
        self.C = C
        self.N = N
        self.L = L
        self.G = G
        self.W = mask2weight(self.C)
        self.pointcloud = height2pointcloud(self.H, self.C, ppmm)
        self.ppmm = ppmm
        self.kid = kid
        self.fid = fid
        self.trial_group = trial_group
        self.new_trial_flag = new_trial_flag
        self.ref_T_curr = ref_T_curr
        sift = cv2.SIFT_create(contrastThreshold=sift_config["contrast_threshold"],
                               nOctaveLayers=sift_config["n_octave_layers"])
        self.kp, self.des = get_sift_features(self.L, self.C, sift)

    def is_new_trial(self):
        """是否是一个新跟踪段的第一个关键帧。"""
        return self.new_trial_flag


class KeyFrameDB:
    """关键帧库：按插入顺序存关键帧。kidx 是库里的下标；离线单线程时 kidx 和 kid 相同。"""

    def __init__(self, ppmm, sift_config):
        self.ppmm = ppmm
        self.sift_config = sift_config
        self.curr_trial_group = -1
        self.keyframes = []

    def __getitem__(self, idx):
        return self.keyframes[idx]

    def size(self):
        """库里有多少个关键帧。"""
        return len(self.keyframes)

    def insert(self, new_kf):
        """把 tracker 产生的 NewKeyFrame 变成 KeyFrame 存进库。keyframe.py 第 364 行。

        如果 kid 不连续（多线程时可能丢关键帧），强制当作新段开头。离线版不会发生。
        """
        new_trial_flag = new_kf.is_new_trial
        if new_kf.kid != 0:
            if len(self.keyframes) == 0 or self.keyframes[-1].kid != new_kf.kid - 1:
                logger.warning("检测到关键帧丢失，kid=%d 强制作为新段开头", new_kf.kid)
                new_trial_flag = True
        if new_trial_flag:
            self.curr_trial_group += 1
        frame = new_kf.frame
        # 原版经 ROS 消息往返：ref_T_curr 被展开成 Python 列表再变回数组，成了 float64；新段开头重置为 float32 单位阵
        ref_T_curr = np.array(new_kf.ref_T_curr, dtype=np.float64).reshape(4, 4)
        if new_trial_flag:
            ref_T_curr = np.eye(4, dtype=np.float32)
        keyframe = KeyFrame(
            frame.H, frame.C.astype(bool), frame.N, frame.L, frame.G,
            new_kf.kid, new_kf.fid, self.curr_trial_group, new_trial_flag, ref_T_curr,
            self.ppmm, self.sift_config,
        )
        logger.info("关键帧入库：kid=%d，视频帧=%d，跟踪段=%d，SIFT 特征 %d 个",
                    new_kf.kid, new_kf.fid, self.curr_trial_group, len(keyframe.kp))
        self.keyframes.append(keyframe)
