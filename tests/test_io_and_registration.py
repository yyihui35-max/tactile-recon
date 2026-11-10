"""快速检查：文件读写、位姿矩阵合法、建面逻辑、配置齐全。全部用小的人造数据，几秒内跑完。

运行：在 tactile-recon 文件夹里 `python -m pytest tests -q`
"""
import os

import numpy as np
import pytest

from tactile import pipeline
from tactile.io import project as proj_io
from tactile.io.paths import data_root
from tactile.registration.geometry import M2T, mask2weight, pointcloud2faces


def _random_rotation(rng):
    """随机旋转矩阵（QR 分解，保证行列式为 +1）。"""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def _assert_valid_rotation(R, tol=1e-6):
    """检查 R 是合法旋转矩阵：R^T R = I，det(R) = 1。"""
    assert np.allclose(R.T @ R, np.eye(3), atol=tol), "R^T R 不是单位阵"
    assert abs(np.linalg.det(R) - 1.0) < tol, "行列式不是 1"


def test_keyframe_npz_roundtrip(tmp_path):
    """写一个关键帧 npz 再读回来，内容和类型都不变。"""
    rng = np.random.default_rng(0)
    h, w = 24, 32
    arrays = {
        "H_mm": rng.normal(size=(h, w)).astype(np.float32),
        "G": rng.normal(size=(h, w, 2)).astype(np.float32),
        "N": rng.normal(size=(h, w, 3)).astype(np.float32),
        "L": rng.normal(size=(h, w)).astype(np.float32),
        "C": rng.random((h, w)) > 0.5,
    }
    path = tmp_path / "kf_0003.npz"
    proj_io.write_keyframe_npz(str(path), **arrays)
    back = proj_io.read_keyframe_npz(str(path))
    assert np.array_equal(back["H"], arrays["H_mm"]) and back["H"].dtype == np.float32
    for k in ["G", "N", "L"]:
        assert np.array_equal(back[k], arrays[k]) and back[k].dtype == np.float32
    assert np.array_equal(back["C"], arrays["C"]) and back["C"].dtype == bool
    assert proj_io.keyframe_npz_path("p", 3).endswith(os.path.join("local", "kf_0003.npz"))


def test_poses_csv_roundtrip_is_valid_rotation(tmp_path):
    """poses.csv 写了再读回来，旋转矩阵仍然合法，数值不变。"""
    rng = np.random.default_rng(1)
    poses = []
    for kid in range(5):
        T = np.eye(4)
        T[:3, :3] = _random_rotation(rng)
        T[:3, 3] = rng.normal(scale=5.0, size=3)
        poses.append({"kid": kid, "group": kid // 3, "kept": int(kid < 3), "T": T})
    path = tmp_path / "poses.csv"
    proj_io.write_poses_csv(str(path), poses)
    back = proj_io.read_poses_csv(str(path))
    assert len(back) == 5
    for p, q in zip(poses, back):
        assert (p["kid"], p["group"], p["kept"]) == (q["kid"], q["group"], q["kept"])
        assert np.allclose(p["T"], q["T"], atol=1e-7)
        assert np.array_equal(q["T"][3], [0, 0, 0, 1])
        _assert_valid_rotation(q["T"][:3, :3])


def test_real_project_poses_if_present():
    """如果已经跑过 bodhi_seed_v0，检查它的 poses.csv：旋转合法，kept=1 的组第一个关键帧是单位阵。

    容差用 1e-4：NormalFlow 里程计是 float32 连乘，旋转矩阵本身带约 1e-5 的不正交，
    GTSAM 的 Pose3 原样保留（GelSLAM 原版也一样），我们照原样输出、不做正交化。
    """
    path = os.path.join(data_root(), "projects", "bodhi_seed_v0", "registration", "poses.csv")
    if not os.path.isfile(path):
        pytest.skip("还没跑过 bodhi_seed_v0")
    poses = proj_io.read_poses_csv(path)
    for p in poses:
        _assert_valid_rotation(p["T"][:3, :3], tol=1e-4)
    first_kept = next(p for p in poses if p["kept"] == 1)
    assert np.allclose(first_kept["T"], np.eye(4), atol=1e-5)


def test_edges_and_keyframes_csv_roundtrip(tmp_path):
    """edges.csv 和 keyframes.csv 写了再读回来一致。"""
    edges = [{"kid_a": 0, "kid_b": 1, "type": "odometry", "accepted": 1},
             {"kid_a": 0, "kid_b": 5, "type": "loop", "accepted": 0}]
    proj_io.write_edges_csv(str(tmp_path / "edges.csv"), edges)
    assert proj_io.read_edges_csv(str(tmp_path / "edges.csv")) == edges
    kfs = [{"kid": 0, "fid": 105, "trial": 0, "n_contact": 819}]
    proj_io.write_keyframes_csv(str(tmp_path / "keyframes.csv"), kfs)
    assert proj_io.read_keyframes_csv(str(tmp_path / "keyframes.csv")) == kfs


def test_pointcloud2faces_counts():
    """建面逻辑：n×m 全接触的格子应有 2(n-1)(m-1) 个三角形；一个孤立像素没有三角形。"""
    assert len(pointcloud2faces(np.ones((3, 4), dtype=bool))) == 2 * 2 * 3
    C = np.zeros((5, 5), dtype=bool)
    C[2, 2] = True
    assert len(pointcloud2faces(C)) == 0
    faces = pointcloud2faces(np.ones((2, 2), dtype=bool))
    assert sorted(map(tuple, faces)) == [(0, 2, 1), (2, 3, 1)]


def test_mesh_ply_roundtrip(tmp_path):
    """写出的 PLY 顶点和面原样保留（不合并、不删）。"""
    import trimesh
    C = np.ones((3, 3), dtype=bool)
    v = np.stack(np.meshgrid(np.arange(3.0), np.arange(3.0), indexing="ij"), -1).reshape(-1, 2)
    v = np.column_stack([v, np.zeros(9)])
    f = pointcloud2faces(C)
    proj_io.write_mesh_ply(str(tmp_path / "m.ply"), v, f)
    m = trimesh.load(str(tmp_path / "m.ply"), process=False)
    assert np.allclose(m.vertices, v) and np.array_equal(m.faces, f)


def test_m2t_identity_and_weight_range():
    """M2T：2D 单位变换 → 3D 单位阵；mask2weight 在 [0,1] 内且掩码外为 0。"""
    M = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    assert np.allclose(M2T(M, 320, 240, 0.0634), np.eye(4))
    C = np.zeros((60, 80), dtype=bool)
    C[10:50, 10:70] = True
    W = mask2weight(C)
    assert W.min() >= 0 and W.max() <= 1 and np.all(W[~C] == 0)


def test_default_config_has_required_keys():
    """默认参数文件能读，且有 sensor 和 registration 两节的关键参数。"""
    cfg = pipeline.load_config()
    for k in ["background_frames", "color_dist_threshold", "height_threshold", "contact_threshold"]:
        assert k in cfg["sensor"]
    reg = cfg["registration"]
    assert {"scr_threshold", "ccs_threshold"} <= set(reg["track"])
    assert {"coverage_graph_overlap_threshold", "min_sift_inliers"} <= set(reg["pose_graph"])


def test_orthonormalize_rotation():
    """带 1e-5 噪声的 30° 旋转矩阵，正交化后是严格旋转，且和原矩阵很接近。"""
    theta = np.deg2rad(30.0)
    R = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    rng = np.random.default_rng(20261109)
    R_noisy = R + rng.normal(scale=1e-5, size=(3, 3))

    R_fixed = proj_io.orthonormalize_rotation(R_noisy)

    assert np.max(np.abs(R_fixed.T @ R_fixed - np.eye(3))) < 1e-12
    assert abs(np.linalg.det(R_fixed) - 1.0) < 1e-12
    assert np.max(np.abs(R_fixed - R)) < 1e-4


def test_write_poses_csv_is_orthonormal(tmp_path):
    """write_poses_csv 写出的旋转部分是严格旋转，平移部分保持不变。"""
    theta = np.deg2rad(30.0)
    R = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    rng = np.random.default_rng(20261109)
    R_noisy = R + rng.normal(scale=1e-5, size=(3, 3))

    T = np.eye(4)
    T[:3, :3] = R_noisy
    T[:3, 3] = [1.5, -2.0, 0.3]

    path = tmp_path / "poses.csv"
    proj_io.write_poses_csv(str(path), [{"kid": 0, "group": 0, "kept": 1, "T": T}])

    poses = proj_io.read_poses_csv(str(path))
    assert len(poses) == 1
    T_back = poses[0]["T"]
    R_back = T_back[:3, :3]

    assert np.max(np.abs(R_back.T @ R_back - np.eye(3))) < 1e-12
    assert abs(np.linalg.det(R_back) - 1.0) < 1e-12
    assert np.max(np.abs(T_back[:3, 3] - T[:3, 3])) < 1e-6
