"""合成数据生成器的自动检查。

运行：在仓库根目录执行 `pytest tests/test_synthetic.py -q`
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.interpolate import RegularGridInterpolator

# 把仓库根目录加进 sys.path，这样能 import tactile 包
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tactile.synthetic import generator

CONFIG_PATH = REPO_ROOT / "configs" / "synthetic.yaml"


def read_config():
    """读默认参数。"""
    return generator.load_config(CONFIG_PATH)


def read_csv_rows(path):
    """把 CSV 读成字典列表。"""
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_poses(path):
    """把位姿 CSV 读成 {kid: 4x4 矩阵}。"""
    poses = {}
    for row in read_csv_rows(path):
        matrix = np.eye(4)
        for r in range(3):
            for c in range(4):
                matrix[r, c] = float(row["t{}{}".format(r, c)])
        poses[int(row["kid"])] = matrix
    return poses


def padded_interpolator(xs, ys, values):
    """在真值网格外侧补一圈后再做双线性插值。

    真值网格的第 0 行第 0 列中心在 (res/2, res/2)，所以物体左边和下边
    各有不到半格宽（< 0.032 mm）落在网格之外，而接触掩码允许像素中心
    一直取到物体边界 0。这里用线性外推补上一圈，让这些边缘像素也能查表；
    补出来的只有物体边界处的半格，不影响网格本身的约定。
    """

    padded = np.empty(
        (values.shape[0] + 1, values.shape[1] + 1), dtype=np.float64
    )
    padded[1:, 1:] = values
    padded[1:, 0] = 2.0 * values[:, 0] - values[:, 1]
    padded[0, 1:] = 2.0 * values[0, :] - values[1, :]
    padded[0, 0] = 2.0 * padded[0, 1] - padded[0, 2]

    res = xs[1] - xs[0]
    padded_xs = np.concatenate([[xs[0] - res], xs])
    padded_ys = np.concatenate([[ys[0] - res], ys])
    return RegularGridInterpolator(
        (padded_ys, padded_xs), padded, bounds_error=False, fill_value=np.nan
    )


def world_coords(pose, local_x, local_y):
    """用位姿把局部像素坐标变到世界坐标。"""
    world_x = pose[0, 0] * local_x + pose[0, 1] * local_y + pose[0, 3]
    world_y = pose[1, 0] * local_x + pose[1, 1] * local_y + pose[1, 3]
    return world_x, world_y


def load_grid(project_dir):
    """读真值网格说明，并算出每一行每一列的坐标。"""
    with open(project_dir / "truth" / "surface_grid.yaml", "r", encoding="utf-8") as f:
        grid = yaml.safe_load(f)
    xs = grid["x0_mm"] + np.arange(grid["cols"]) * grid["res_mm"]
    ys = grid["y0_mm"] + np.arange(grid["rows"]) * grid["res_mm"]
    return grid, xs, ys


# ---------------------------------------------------------------------------
# 三个只生成一次的项目，供各测试共用，保证总耗时短
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def clean_project(tmp_path_factory):
    """关掉所有误差生成的项目。"""
    config = read_config()
    config["errors"]["enable_height_errors"] = False
    config["errors"]["enable_pose_errors"] = False
    out_dir = tmp_path_factory.mktemp("synthetic_clean")
    summary = generator.generate_project(out_dir, config, seed=0)
    return {"dir": out_dir, "config": config, "seed": 0, "summary": summary}


@pytest.fixture(scope="session")
def repeat_project(clean_project, tmp_path_factory):
    """用同样的参文件和 seed 再生成一次，用来检查可复现。"""
    out_dir = tmp_path_factory.mktemp("synthetic_repeat")
    generator.generate_project(out_dir, clean_project["config"], seed=0)
    return out_dir


@pytest.fixture(scope="session")
def error_project(tmp_path_factory):
    """按默认参数（开高度误差）生成的项目。"""
    config = read_config()
    out_dir = tmp_path_factory.mktemp("synthetic_errors")
    summary = generator.generate_project(out_dir, config, seed=0)
    return {"dir": out_dir, "config": config, "seed": 0, "summary": summary}


# ---------------------------------------------------------------------------
# 1. 可复现
# ---------------------------------------------------------------------------


def test_reproducible(clean_project, repeat_project):
    """同一个 seed 生成两次，所有 npz 数组完全相等。"""
    first_dir = clean_project["dir"] / "local"
    second_dir = repeat_project / "local"

    files_first = sorted(first_dir.glob("kf_*.npz"))
    files_second = sorted(second_dir.glob("kf_*.npz"))
    assert len(files_first) > 0
    assert [p.name for p in files_first] == [p.name for p in files_second]

    for path_a, path_b in zip(files_first, files_second):
        with np.load(path_a) as data_a, np.load(path_b) as data_b:
            assert sorted(data_a.files) == sorted(data_b.files)
            for name in data_a.files:
                np.testing.assert_array_equal(data_a[name], data_b[name])

    # 真值也应该一样
    surface_a = np.load(clean_project["dir"] / "truth" / "surface_true.npy")
    surface_b = np.load(repeat_project / "truth" / "surface_true.npy")
    np.testing.assert_array_equal(surface_a, surface_b)


# ---------------------------------------------------------------------------
# 2. 划痕长度
# ---------------------------------------------------------------------------


def test_scratch_length(clean_project):
    """scratches_true.json 里的长度等于折线各段长度之和。"""
    path = clean_project["dir"] / "truth" / "scratches_true.json"
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert len(data["scratches"]) == 1
    scratch = data["scratches"][0]
    points = scratch["polyline_mm"]

    expected = 0.0
    for (ax, ay), (bx, by) in zip(points[:-1], points[1:]):
        expected += float(np.hypot(bx - ax, by - ay))

    assert abs(scratch["length_mm"] - expected) < 1e-6
    assert scratch["max_depth_mm"] == pytest.approx(
        clean_project["config"]["object"]["scratch_depth"], abs=1e-12
    )


# ---------------------------------------------------------------------------
# 3. 位姿合法
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("csv_name", ["poses.csv", "poses_true.csv"])
def test_poses_are_rigid(clean_project, csv_name):
    """每个位姿的旋转部分 R 满足 R R^T = I，且行列式为 1。"""
    path = clean_project["dir"] / "registration" / csv_name
    if csv_name == "poses_true.csv":
        path = clean_project["dir"] / "truth" / csv_name

    poses = read_poses(path)
    assert len(poses) > 0
    for kid, pose in poses.items():
        rotation = pose[:3, :3]
        np.testing.assert_allclose(
            rotation @ rotation.T, np.eye(3), atol=1e-6, err_msg="kid={}".format(kid)
        )
        assert abs(np.linalg.det(rotation) - 1.0) < 1e-6
        # 只做平面运动，第三行必须是 0 0 0 1
        np.testing.assert_allclose(pose[2], np.array([0.0, 0.0, 1.0, 0.0]), atol=1e-12)


# ---------------------------------------------------------------------------
# 4. 放回原处一致（检查像素坐标和网格约定）
# ---------------------------------------------------------------------------


def test_roundtrip_matches_truth_grid(clean_project):
    """关掉误差时，C 以内每块的 h_sign * H 和真值网格的双线性插值一致。"""
    project_dir = clean_project["dir"]
    config = clean_project["config"]
    h_sign = float(config["sensor"]["h_sign"])

    grid, xs, ys = load_grid(project_dir)
    surface_true = np.load(project_dir / "truth" / "surface_true.npy")
    assert surface_true.shape == (grid["rows"], grid["cols"])

    # RegularGridInterpolator 的坐标顺序是 (y, x)；边缘半格用线性外推补上
    interpolator = padded_interpolator(
        xs, ys, surface_true.astype(np.float64)
    )
    poses = read_poses(project_dir / "truth" / "poses_true.csv")
    local_x, local_y = generator.local_pixel_grid(config)

    max_difference = 0.0
    n_checked = 0
    for kid, pose in poses.items():
        with np.load(project_dir / "local" / "kf_{:04d}.npz".format(kid)) as data:
            height = data["H"]
            contact = data["C"]
        world_x, world_y = world_coords(pose, local_x, local_y)
        values = interpolator(np.column_stack([world_y[contact], world_x[contact]]))
        assert np.all(np.isfinite(values)), "kid={} 的接触像素超出了真值网格".format(kid)
        difference = np.abs(h_sign * height[contact].astype(np.float64) - values)
        max_difference = max(max_difference, float(difference.max()))
        n_checked += int(contact.sum())

    assert n_checked > 0
    assert max_difference < 0.005, "最大偏差 {:.5f} mm".format(max_difference)


# ---------------------------------------------------------------------------
# 5. 误差确实加上了
# ---------------------------------------------------------------------------


def test_height_errors_are_recorded_and_recoverable(error_project):
    """从 H 里最小二乘拟合平面，得到的 b、ax、ay 和记录值一致。"""
    project_dir = error_project["dir"]
    config = error_project["config"]
    h_sign = float(config["sensor"]["h_sign"])

    # 用同一个 seed 重新造出同一个表面函数
    surface = generator.make_surface(config, np.random.default_rng(error_project["seed"]))
    local_x, local_y = generator.local_pixel_grid(config)
    poses = read_poses(project_dir / "truth" / "poses_true.csv")

    recorded = {}
    for row in read_csv_rows(project_dir / "truth" / "height_errors.csv"):
        recorded[int(row["kid"])] = (
            float(row["b"]),
            float(row["ax"]),
            float(row["ay"]),
        )
    assert len(recorded) == len(poses)

    noise_std = float(config["errors"]["noise_std"])
    for kid, pose in poses.items():
        with np.load(project_dir / "local" / "kf_{:04d}.npz".format(kid)) as data:
            height = data["H"].astype(np.float64)
            contact = data["C"]

        world_x, world_y = world_coords(pose, local_x, local_y)
        residual = height - h_sign * surface(world_x, world_y)

        design = np.column_stack(
            [
                np.ones(int(contact.sum())),
                local_x[contact],
                local_y[contact],
            ]
        )
        coefficients, _, _, _ = np.linalg.lstsq(design, residual[contact], rcond=None)

        b, ax, ay = recorded[kid]
        # 噪声平均下来很小；这里给的是"噪声允许范围"内的宽松阈值
        assert abs(coefficients[0] - b) < 1e-3, "kid={} 的 b".format(kid)
        assert abs(coefficients[1] - ax) < 1e-4, "kid={} 的 ax".format(kid)
        assert abs(coefficients[2] - ay) < 1e-4, "kid={} 的 ay".format(kid)
        assert noise_std > 0.0


# ---------------------------------------------------------------------------
# 6. 覆盖
# ---------------------------------------------------------------------------


def test_coverage(clean_project):
    """所有块接触区合并后，覆盖物体矩形的比例大于 0.9。"""
    project_dir = clean_project["dir"]
    config = clean_project["config"]
    object_w = float(config["object"]["object_w"])
    object_h = float(config["object"]["object_h"])

    grid, xs, ys = load_grid(project_dir)
    covered = np.zeros((grid["rows"], grid["cols"]), dtype=bool)
    poses = read_poses(project_dir / "truth" / "poses_true.csv")
    local_x, local_y = generator.local_pixel_grid(config)

    for kid, pose in poses.items():
        with np.load(project_dir / "local" / "kf_{:04d}.npz".format(kid)) as data:
            contact = data["C"]
        world_x, world_y = world_coords(pose, local_x, local_y)
        col = np.rint((world_x[contact] - grid["x0_mm"]) / grid["res_mm"]).astype(int)
        row = np.rint((world_y[contact] - grid["y0_mm"]) / grid["res_mm"]).astype(int)
        inside = (row >= 0) & (row < grid["rows"]) & (col >= 0) & (col < grid["cols"])
        covered[row[inside], col[inside]] = True

    # 只统计落在物体矩形里的格子
    grid_x, grid_y = np.meshgrid(xs, ys)
    in_object = (grid_x >= 0.0) & (grid_x <= object_w) & (grid_y >= 0.0) & (grid_y <= object_h)
    assert in_object.sum() > 0

    ratio = float(covered[in_object].sum()) / float(in_object.sum())
    assert ratio > 0.9, "覆盖率只有 {:.3f}".format(ratio)
