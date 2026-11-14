"""跟踪精度评测：估计位姿和动捕真值比，算 6 自由度平均绝对误差（MAE），复现 GelSLAM 论文表 IV。

约定（任务卡 10 / 论文第 III-A 节）：
- 位姿都是"传感器在第 0 帧传感器系里的位姿"start_T_curr，第 0 帧是单位阵，平移单位 mm。
- 6DoF 误差：估计和真值各自转成欧拉角 (θx, θy, θz)（scipy 的 "xyz"，度）和平移 (x, y, z)，
  逐分量取绝对差，再对帧求平均。角度差折回 [-180°, 180°] 再取绝对值。
- 另外报两个不依赖欧拉角的量：相对旋转角 |log(R_gt^T R_est)|（度）和平移误差的模（mm）。

手眼变换 X（动捕刚体系 ← 传感器系，固定不变）：真值 ≈ X · 估计 · X⁻¹。
推导：设刚体位姿 B_i、传感器位姿 S_i = B_i · X，则 B_0⁻¹ B_i = X · (S_0⁻¹ S_i) · X⁻¹。
"""
import logging

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

logger = logging.getLogger("tactile.metrics")

# 拟合手眼变换时旋转残差的权重：1 弧度算作多少 mm（10 mm/rad ≈ 0.17 mm/度），让旋转和平移量级相当
HAND_EYE_ROT_WEIGHT_MM = 10.0

# 论文表 IV（20 个物体去掉 Ball、Cylinder 的平均），用来并列对照
PAPER_TABLE_IV = {
    "NF-KF": [6.55, 7.39, 7.11, 1.26, 1.24, 0.90],
    "GS-Offline": [3.98, 4.29, 3.41, 0.98, 0.94, 0.71],
}
ERROR_KEYS = ["rx_deg", "ry_deg", "rz_deg", "x_mm", "y_mm", "z_mm"]


def make_pose(rotvec, t):
    """旋转向量（弧度）+ 平移 → 4×4 位姿。"""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    T[:3, 3] = t
    return T


def relative_to(T_ref, T_list):
    """把一串位姿都换成相对 T_ref 的：inv(T_ref) @ T。"""
    T_ref_inv = np.linalg.inv(T_ref)
    return [T_ref_inv @ T for T in T_list]


def frame_errors(est_list, gt_list):
    """逐帧误差。

    :param est_list: 估计位姿列表（4×4，mm，相对第 0 帧）。
    :param gt_list: 真值位姿列表（同上），和 est_list 一一对应。
    :return: 字典，每个键是 (帧数,) 数组：rx_deg、ry_deg、rz_deg、x_mm、y_mm、z_mm（各分量绝对差），
             rot_deg（相对旋转角）、trans_mm（平移误差的模）。
    """
    est = np.asarray(est_list, dtype=np.float64).reshape(-1, 4, 4)
    gt = np.asarray(gt_list, dtype=np.float64).reshape(-1, 4, 4)
    eul_est = Rotation.from_matrix(est[:, :3, :3]).as_euler("xyz", degrees=True)
    eul_gt = Rotation.from_matrix(gt[:, :3, :3]).as_euler("xyz", degrees=True)
    d_eul = (eul_est - eul_gt + 180.0) % 360.0 - 180.0
    d_t = est[:, :3, 3] - gt[:, :3, 3]
    R_rel = np.einsum("nji,njk->nik", gt[:, :3, :3], est[:, :3, :3])   # R_gt^T R_est
    rot = np.degrees(Rotation.from_matrix(R_rel).magnitude())
    out = {
        "rx_deg": np.abs(d_eul[:, 0]), "ry_deg": np.abs(d_eul[:, 1]), "rz_deg": np.abs(d_eul[:, 2]),
        "x_mm": np.abs(d_t[:, 0]), "y_mm": np.abs(d_t[:, 1]), "z_mm": np.abs(d_t[:, 2]),
        "rot_deg": rot, "trans_mm": np.linalg.norm(d_t, axis=1),
    }
    return out


def mean_errors(errors):
    """frame_errors 的结果对帧求平均，返回 {键: 平均值}。没有帧时全是 NaN。"""
    return {k: (float(np.mean(v)) if len(v) else float("nan")) for k, v in errors.items()}


def apply_hand_eye(X, est_list):
    """把估计位姿换到动捕刚体系：X · est · X⁻¹。"""
    X_inv = np.linalg.inv(X)
    return [X @ np.asarray(T, dtype=np.float64) @ X_inv for T in est_list]


def _hand_eye_residuals(params, est, gt, rot_weight_mm):
    """最小二乘残差：每帧 inv(gt) · X · est · X⁻¹ 的旋转向量（乘权重）和平移。"""
    X = make_pose(params[:3], params[3:])
    X_inv = np.linalg.inv(X)
    M = np.linalg.inv(gt) @ X @ est @ X_inv
    r_rot = Rotation.from_matrix(M[:, :3, :3]).as_rotvec() * rot_weight_mm
    r_t = M[:, :3, 3]
    return np.concatenate([r_rot, r_t], axis=1).ravel()


def fit_hand_eye(est_list, gt_list, rot_weight_mm=HAND_EYE_ROT_WEIGHT_MM, n_restarts=8, seed=0):
    """拟合固定的手眼变换 X，使 X · est · X⁻¹ ≈ gt（最小二乘）。

    用多个随机初值（平移 ±30 mm）各跑一次 scipy least_squares，取代价最小的，避免落进局部极小。

    :return: (X 4×4, 信息字典 {rot_deg, trans_mm, rotvec_deg, t_mm, cost})。
    """
    est = np.asarray(est_list, dtype=np.float64).reshape(-1, 4, 4)
    gt = np.asarray(gt_list, dtype=np.float64).reshape(-1, 4, 4)
    rng = np.random.default_rng(seed)
    inits = [np.zeros(6)] + [np.concatenate([rng.normal(0, 0.2, 3), rng.normal(0, 30, 3)])
                              for _ in range(n_restarts)]
    best = None
    for p0 in inits:
        sol = least_squares(_hand_eye_residuals, p0, args=(est, gt, rot_weight_mm))
        if best is None or sol.cost < best.cost:
            best = sol
    X = make_pose(best.x[:3], best.x[3:])
    info = {
        "rot_deg": float(np.degrees(np.linalg.norm(best.x[:3]))),
        "trans_mm": float(np.linalg.norm(best.x[3:])),
        "rotvec_deg": [float(v) for v in np.degrees(best.x[:3])],
        "t_mm": [float(v) for v in best.x[3:]],
        "cost": float(best.cost),
    }
    return X, info


def chain_segments(rows):
    """把"每个跟踪段从单位阵重新开始"的逐帧里程计位姿接成一条连续轨迹。

    新段的第一帧假设和上一个有效帧位置相同（跟踪失败那一下没动），后面的帧接在它后面。
    只用于 NF-KF：它没有回环，没法把不同段联系起来，这是唯一能让它覆盖整段的办法。

    :param rows: read_frame_poses_csv 的结果（按 fid 排好）。
    :return: {fid: 4×4}，只含 valid=1 的帧。
    """
    out = {}
    offset = np.eye(4)
    prev_group = None
    prev_T = None
    for r in rows:
        if not r["valid"]:
            continue
        if prev_group is not None and r["group"] != prev_group:
            offset = prev_T @ np.linalg.inv(r["T"])
        T = offset @ r["T"]
        out[r["fid"]] = T
        prev_group, prev_T = r["group"], T
    return out


def select_frames(est_by_fid, gt_all):
    """挑出要评测的帧，并统一换成"相对参考帧"。

    参考帧 = 有估计的帧里帧号最小的（正常就是第 0 帧）。如果不是第 0 帧，真值也换成相对这一帧。

    :param est_by_fid: {fid: 4×4 估计位姿（mm）}。
    :param gt_all: (帧数, 4, 4) 真值，mm。
    :return: (fids, est_list, gt_list)。
    """
    fids = sorted(f for f in est_by_fid if f < len(gt_all))
    if not fids:
        return [], [], []
    ref = fids[0]
    if ref != 0:
        logger.warning("第 0 帧没有估计位姿，改用第 %d 帧做参考", ref)
    est_list = relative_to(est_by_fid[ref], [est_by_fid[f] for f in fids])
    gt_list = relative_to(gt_all[ref], [gt_all[f] for f in fids])
    return fids, est_list, gt_list


def load_ground_truth_mm(path):
    """读 true_start_T_currs.npy（单位米）→ (帧数, 4, 4) 平移换成 mm。"""
    T = np.load(path).astype(np.float64)
    T[:, :3, 3] *= 1000.0
    return T
