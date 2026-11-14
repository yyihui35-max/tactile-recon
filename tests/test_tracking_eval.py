"""tracking_eval 的自动检查：MAE 函数、手眼拟合、跟踪段拼接，以及逐帧位姿文件读写。

运行：在 tactile-recon 文件夹里 `python -m pytest tests/test_tracking_eval.py -q`
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tactile.io import project as proj_io
from tactile.metrics import tracking_eval as te


def _random_trajectory(n=60, seed=0):
    """造一条随机但平滑的轨迹（相对第 0 帧，mm）：转角几十度、平移几毫米。"""
    rng = np.random.default_rng(seed)
    rotvecs = np.cumsum(rng.normal(0, 0.02, (n, 3)), axis=0)
    ts = np.cumsum(rng.normal(0, 0.3, (n, 3)), axis=0)
    rotvecs[0] = 0
    ts[0] = 0
    return [te.make_pose(r, t) for r, t in zip(rotvecs, ts)]


def test_identical_is_zero():
    """估计和真值完全相同 → 所有误差都是 0。"""
    traj = _random_trajectory()
    mean = te.mean_errors(te.frame_errors(traj, traj))
    for k, v in mean.items():
        assert v == pytest.approx(0.0, abs=1e-9), k


def test_known_translation_offset():
    """每帧都多平移 (0.3, -0.2, 0.1) mm → x/y/z 误差正好是这三个数，模是它们的长度。"""
    traj = _random_trajectory()
    d = np.array([0.3, -0.2, 0.1])
    est = []
    for T in traj:
        E = T.copy()
        E[:3, 3] += d
        est.append(E)
    mean = te.mean_errors(te.frame_errors(est, traj))
    assert mean["x_mm"] == pytest.approx(0.3)
    assert mean["y_mm"] == pytest.approx(0.2)
    assert mean["z_mm"] == pytest.approx(0.1)
    assert mean["trans_mm"] == pytest.approx(np.linalg.norm(d))
    assert mean["rot_deg"] == pytest.approx(0.0, abs=1e-9)


def test_known_rotation_offset():
    """真值是单位阵，估计每帧都绕 z 转 5° → θz 误差 5°，相对转角 5°，θx/θy 为 0。"""
    n = 20
    gt = [np.eye(4)] * n
    est = [te.make_pose([0, 0, np.radians(5.0)], [0, 0, 0])] * n
    mean = te.mean_errors(te.frame_errors(est, gt))
    assert mean["rz_deg"] == pytest.approx(5.0)
    assert mean["rx_deg"] == pytest.approx(0.0, abs=1e-9)
    assert mean["ry_deg"] == pytest.approx(0.0, abs=1e-9)
    assert mean["rot_deg"] == pytest.approx(5.0)


def test_euler_wraparound():
    """欧拉角 179° 和 -179° 只差 2°，不能算成 358°。"""
    gt = [te.make_pose([0, 0, np.radians(179.0)], [0, 0, 0])]
    est = [te.make_pose([0, 0, np.radians(-179.0)], [0, 0, 0])]
    mean = te.mean_errors(te.frame_errors(est, gt))
    assert mean["rz_deg"] == pytest.approx(2.0, abs=1e-6)


def test_fit_hand_eye_recovers_known_X():
    """真值 = X · 估计 · X⁻¹，用拟合能还原 X（转角 3°、平移 (-1.7, -0.6, 0.2) mm），对齐后误差 ≈ 0。"""
    est = _random_trajectory(n=80, seed=1)
    X_true = te.make_pose(np.radians([0.5, -2.5, -0.8]), [-1.7, -0.6, 0.2])
    gt = te.apply_hand_eye(X_true, est)
    X_fit, info = te.fit_hand_eye(est, gt)
    assert np.allclose(X_fit, X_true, atol=1e-5)
    aligned = te.mean_errors(te.frame_errors(te.apply_hand_eye(X_fit, est), gt))
    assert aligned["trans_mm"] < 1e-5
    assert aligned["rot_deg"] < 1e-5
    raw = te.mean_errors(te.frame_errors(est, gt))
    assert raw["trans_mm"] > 0.05   # 不对齐时确实有误差，说明测试不是空转


def test_select_frames_relative_to_first():
    """第 0 帧没有估计时，用第一个有估计的帧做参考，真值也换成相对它。"""
    gt = np.array(_random_trajectory(n=10, seed=2))
    est = {f: gt[f] for f in range(3, 10)}
    fids, est_list, gt_list = te.select_frames(est, gt)
    assert fids[0] == 3
    assert np.allclose(est_list[0], np.eye(4))
    assert np.allclose(gt_list[0], np.eye(4))
    mean = te.mean_errors(te.frame_errors(est_list, gt_list))
    assert mean["trans_mm"] == pytest.approx(0.0, abs=1e-9)


def test_chain_segments():
    """两个跟踪段：第二段从单位阵重新开始，拼接后应和原始连续轨迹相同（断点处假设没动）。"""
    traj = _random_trajectory(n=20, seed=3)
    # 第 10 帧开新段（断点处"没动"：第 10 帧位姿 = 第 9 帧位姿）
    traj[10] = traj[9].copy()
    base = traj[10]
    rows = []
    for fid, T in enumerate(traj):
        if fid < 10:
            rows.append({"fid": fid, "group": 0, "valid": 1, "T": T})
        else:
            rows.append({"fid": fid, "group": 1, "valid": 1, "T": np.linalg.inv(base) @ T})
    out = te.chain_segments(rows)
    for fid, T in enumerate(traj):
        assert np.allclose(out[fid], T, atol=1e-9)


def test_frame_poses_csv_roundtrip(tmp_path):
    """逐帧位姿文件：写出再读回，跟踪成功的帧位姿不变，缺的帧补成 valid=0。"""
    T = te.make_pose(np.radians([10, -5, 30]), [1.5, -2.0, 0.3])
    rows = [{"fid": 1, "kid_ref": 0, "group": 0, "kept": 1, "valid": 1, "T": T},
            {"fid": 3, "kid_ref": 2, "group": 1, "kept": 0, "valid": 1, "T": np.eye(4)}]
    path = tmp_path / "frame_poses.csv"
    proj_io.write_frame_poses_csv(str(path), rows, n_frames=5)
    back = proj_io.read_frame_poses_csv(str(path))
    assert [r["fid"] for r in back] == [0, 1, 2, 3, 4]
    assert [r["valid"] for r in back] == [0, 1, 0, 1, 0]
    assert back[1]["kid_ref"] == 0 and back[3]["group"] == 1 and back[3]["kept"] == 0
    assert np.allclose(back[1]["T"], T, atol=1e-12)
    assert back[0]["kid_ref"] == -1


def test_ground_truth_units(tmp_path):
    """真值文件是米，读进来要变成 mm。"""
    T = np.tile(np.eye(4), (2, 1, 1))
    T[1, :3, 3] = [0.001, -0.002, 0.0005]
    path = tmp_path / "true_start_T_currs.npy"
    np.save(path, T)
    gt = te.load_ground_truth_mm(str(path))
    assert np.allclose(gt[1, :3, 3], [1.0, -2.0, 0.5])
    assert np.allclose(Rotation.from_matrix(gt[1, :3, :3]).magnitude(), 0.0)
