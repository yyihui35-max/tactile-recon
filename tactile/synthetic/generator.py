"""合成测试数据生成器。

先在数学上造一个已知的大物体表面（上面有一条已知长度的划痕），
再按蛇形路线用传感器把它切成一块块有重叠的局部视野，每块的位置已知，
并按需加上高度误差和位姿误差。生成的结果是一个"项目文件夹"，
格式见仓库 docs/接口约定.md。

全部长度单位是毫米（mm）。所有参数从 YAML 参数文件读入，
代码里不写死这些数字。
"""

import copy
import csv
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from tactile.io.project import git_short_hash

logger = logging.getLogger("tactile.synthetic")

# 计算高斯鼓包时，如果某个鼓包的中心离数组边界超过这么多倍 sigma，
# 它对数组里所有点的影响都小于 exp(-18) ≈ 1.5e-8，可以整个跳过。
# 这不是可调参数，只是省时间的近似，误差远小于 float32 的精度。
_GAUSS_SKIP_SIGMA = 6.0


# ---------------------------------------------------------------------------
# 读参数、算像素坐标
# ---------------------------------------------------------------------------


def load_config(path):
    """读入 YAML 参数文件，返回一个字典。"""
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def local_pixel_grid(config):
    """返回传感器坐标系下每个像素中心的坐标。

    返回两个形状为 (height, width) 的数组 (x, y)，单位 mm。
    原点在图像中心，x 沿列向右，y 沿行向下：
        x = (c - width / 2 + 0.5) * mm_per_px
        y = (r - height / 2 + 0.5) * mm_per_px
    """
    sensor = config["sensor"]
    width = int(sensor["width"])
    height = int(sensor["height"])
    mm_per_px = float(sensor["mm_per_px"])

    cols = np.arange(width, dtype=np.float64)
    rows = np.arange(height, dtype=np.float64)
    x = (cols - width / 2.0 + 0.5) * mm_per_px
    y = (rows - height / 2.0 + 0.5) * mm_per_px
    # meshgrid 返回的两个数组形状都是 (height, width)
    return np.meshgrid(x, y)


def pose_matrix(theta_rad, tx, ty):
    """按约定写出 4x4 位姿矩阵 T_world_kf。

    本任务里传感器只做平面内的平移和绕 z 轴的旋转，所以旋转部分只有
    右上角的 cos/sin，z 方向不平移也不旋转。
    """
    c = float(np.cos(theta_rad))
    s = float(np.sin(theta_rad))
    return np.array(
        [
            [c, -s, 0.0, float(tx)],
            [s, c, 0.0, float(ty)],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# 真实表面 surface(x, y)
# ---------------------------------------------------------------------------


def _sum_gaussians(x, y, items):
    """把若干个二维高斯叠加起来。

    items 里每一项是 (高度, sigma, cx, cy)。x、y 是两个同形状的数组。
    中心离数组包围盒太远的项直接跳过，结果几乎不变但快很多。
    """
    result = np.zeros_like(x, dtype=np.float64)
    x_min = float(x.min())
    x_max = float(x.max())
    y_min = float(y.min())
    y_max = float(y.max())

    for height, sigma, cx, cy in items:
        pad = _GAUSS_SKIP_SIGMA * sigma
        if cx < x_min - pad or cx > x_max + pad:
            continue
        if cy < y_min - pad or cy > y_max + pad:
            continue
        distance2 = (x - cx) ** 2 + (y - cy) ** 2
        result = result + height * np.exp(-distance2 / (2.0 * sigma * sigma))

    return result


def _distance_to_polyline(x, y, points):
    """求每个点到折线的最短距离。

    points 是折线的顶点列表 [(x0, y0), (x1, y1), ...]。
    对每一段线段算点到线段的距离，最后取所有段里的最小值。
    """
    distance = np.full(x.shape, np.inf, dtype=np.float64)

    for (ax, ay), (bx, by) in zip(points[:-1], points[1:]):
        dx = bx - ax
        dy = by - ay
        length2 = dx * dx + dy * dy
        if length2 == 0.0:
            # 两个顶点重合，按点算
            t = np.zeros_like(x)
        else:
            # 把点投到线段所在直线上，再夹到 [0, 1] 之间，得到线段上的最近点
            t = ((x - ax) * dx + (y - ay) * dy) / length2
            t = np.clip(t, 0.0, 1.0)
        nearest_x = ax + t * dx
        nearest_y = ay + t * dy
        distance = np.minimum(distance, np.hypot(x - nearest_x, y - nearest_y))

    return distance


def make_surface(config, rng):
    """按参数造物体表面函数 surface(x, y)。

    返回的 surface 接受两个同形状的数组，返回同形状的高度数组（mm），
    凸起为正、划痕为负，可以在任意坐标上直接求值。表面由四部分相加：

    1. 大起伏：A * sin(2πx / Lx) * cos(2πy / Ly)
    2. n_bumps 个高斯鼓包，高度和 sigma 在参数范围内随机，中心在物体内随机
    3. n_texture 个很小的正负高斯，作为细纹理
    4. 一条折线划痕，减去 scratch_depth * exp(-(d / scratch_halfwidth)^2)

    随机量从 rng 按固定顺序取：先所有鼓包，再所有纹理。
    所以 rng 状态相同（比如都用 numpy.random.default_rng(seed)）时，
    造出的表面完全相同。测试就靠这一点重新造出同一个表面。
    """
    obj = config["object"]

    # 鼓包：每个取 4 个数（高度、sigma、中心 x、中心 y）
    bumps = []
    for _ in range(int(obj["n_bumps"])):
        height = rng.uniform(float(obj["bump_h_min"]), float(obj["bump_h_max"]))
        sigma = rng.uniform(float(obj["bump_sigma_min"]), float(obj["bump_sigma_max"]))
        cx = rng.uniform(0.0, float(obj["object_w"]))
        cy = rng.uniform(0.0, float(obj["object_h"]))
        bumps.append((height, sigma, cx, cy))

    # 细纹理：高度只有正负两种取值，sigma 固定
    texture_sigma = float(obj["texture_sigma"])
    texture_h = float(obj["texture_h"])
    textures = []
    for _ in range(int(obj["n_texture"])):
        sign = float(rng.choice([-1.0, 1.0]))
        cx = rng.uniform(0.0, float(obj["object_w"]))
        cy = rng.uniform(0.0, float(obj["object_h"]))
        textures.append((sign * texture_h, texture_sigma, cx, cy))

    amplitude = float(obj["A"])
    wavelength_x = float(obj["Lx"])
    wavelength_y = float(obj["Ly"])
    scratch_points = [
        (float(px), float(py)) for px, py in obj["scratch_polyline"]
    ]
    scratch_depth = float(obj["scratch_depth"])
    scratch_halfwidth = float(obj["scratch_halfwidth"])

    def surface(x, y):
        """在给定坐标上求表面高度（mm）。x、y 是两个同形状的数组。"""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        z = amplitude * np.sin(2.0 * np.pi * x / wavelength_x) * np.cos(
            2.0 * np.pi * y / wavelength_y
        )
        z = z + _sum_gaussians(x, y, bumps)
        z = z + _sum_gaussians(x, y, textures)

        distance = _distance_to_polyline(x, y, scratch_points)
        z = z - scratch_depth * np.exp(-((distance / scratch_halfwidth) ** 2))
        return z

    return surface


# ---------------------------------------------------------------------------
# 扫描规划
# ---------------------------------------------------------------------------


def _axis_centers(block_size, step, object_size, margin):
    """算一个方向上的块中心坐标。

    第一个中心在 block_size / 2 - margin（比贴边再向外 margin），
    之后每隔 step 加一个，直到块的远边盖住物体为止。
    """
    centers = []
    center = block_size / 2.0 - margin
    while True:
        centers.append(float(center))
        if center + block_size / 2.0 >= object_size:
            break
        center += step
    return centers


def plan_scan(config, rng):
    """规划蛇形扫描路线，返回每一块的列表。

    每一块是一个字典：
        kid       块编号，从 0 连续编号
        tx, ty    真实中心位置（mm）
        theta_rad 真实旋转角（弧度）
        T_true    真实 4x4 位姿矩阵 T_world_kf

    蛇形规则：第一行从左到右，第二行从右到左，依此类推。
    每块的随机量按固定顺序取：先旋转角，再中心位置的 x、y 抖动。
    """
    sensor = config["sensor"]
    obj = config["object"]
    scan = config["scan"]

    mm_per_px = float(sensor["mm_per_px"])
    block_w = float(sensor["width"]) * mm_per_px
    block_h = float(sensor["height"]) * mm_per_px
    overlap = float(scan["overlap"])
    margin = float(scan["margin"])
    step_x = block_w * (1.0 - overlap)
    step_y = block_h * (1.0 - overlap)
    if step_x <= 0.0 or step_y <= 0.0:
        raise ValueError("overlap 必须小于 1，否则相邻块之间没有间隔")

    xs = _axis_centers(block_w, step_x, float(obj["object_w"]), margin)
    ys = _axis_centers(block_h, step_y, float(obj["object_h"]), margin)

    yaw_max_deg = float(scan["yaw_max_deg"])
    jitter_mm = float(scan["jitter_mm"])

    blocks = []
    kid = 0
    for row_index, center_y in enumerate(ys):
        # 偶数行从左到右，奇数行从右到左
        row_xs = xs if row_index % 2 == 0 else list(reversed(xs))
        for center_x in row_xs:
            theta_deg = rng.uniform(-yaw_max_deg, yaw_max_deg)
            tx = center_x + rng.uniform(-jitter_mm, jitter_mm)
            ty = center_y + rng.uniform(-jitter_mm, jitter_mm)
            theta_rad = float(np.deg2rad(theta_deg))
            blocks.append(
                {
                    "kid": kid,
                    "tx": float(tx),
                    "ty": float(ty),
                    "theta_rad": theta_rad,
                    "T_true": pose_matrix(theta_rad, tx, ty),
                }
            )
            kid += 1

    logger.info(
        "扫描规划：x 方向 %d 个中心，y 方向 %d 个中心，共 %d 块（%d 行 × %d 列）",
        len(xs),
        len(ys),
        len(blocks),
        len(ys),
        len(xs),
    )
    return blocks


def _draw_contact_jitter(config, count, rng):
    """为每一块抽接触椭圆中心的随机偏移，单位是像素。"""
    jitter_px = float(config["scan"]["contact_jitter_px"])
    return [
        (rng.uniform(-jitter_px, jitter_px), rng.uniform(-jitter_px, jitter_px))
        for _ in range(count)
    ]


def _draw_height_errors(config, count, rng):
    """为每一块抽高度误差 (b, ax, ay)。

    b 是常数偏移（mm），ax、ay 是倾斜（mm/mm）。
    关掉高度误差时不随机、全部填 0。
    """
    errors = config["errors"]
    if not errors["enable_height_errors"]:
        return [(0.0, 0.0, 0.0) for _ in range(count)]

    offset_max = float(errors["offset_max"])
    tilt_max = float(errors["tilt_max"])
    result = []
    for _ in range(count):
        b = rng.uniform(-offset_max, offset_max)
        ax = rng.uniform(-tilt_max, tilt_max)
        ay = rng.uniform(-tilt_max, tilt_max)
        result.append((float(b), float(ax), float(ay)))
    return result


def _draw_pose_errors(config, blocks, rng):
    """按参数给每块的真实位姿加误差，返回写进 poses.csv 的位姿列表。

    关掉位姿误差时就是真实位姿的副本。
    平移误差加在 tx、ty 上，旋转误差加在角度上，z 方向仍然不动。
    """
    errors = config["errors"]
    if not errors["enable_pose_errors"]:
        return [block["T_true"].copy() for block in blocks]

    noise_t = float(errors["pose_noise_t_mm"])
    noise_deg = float(errors["pose_noise_deg"])

    poses = []
    for block in blocks:
        dx, dy = rng.normal(0.0, noise_t, size=2)
        d_theta = np.deg2rad(rng.normal(0.0, noise_deg))
        poses.append(
            pose_matrix(
                block["theta_rad"] + d_theta,
                block["tx"] + dx,
                block["ty"] + dy,
            )
        )
    return poses


# ---------------------------------------------------------------------------
# 单块局部数据
# ---------------------------------------------------------------------------


def make_contact_mask(config, local_x, local_y, world_x, world_y, jitter_px):
    """算接触掩码 C。

    椭圆的两个半轴是图像半宽、半高乘以 contact_ratio，
    椭圆中心在图像中心，再加上 jitter_px 个像素的随机偏移。
    最后和"世界坐标落在物体矩形内"取交集。
    """
    sensor = config["sensor"]
    obj = config["object"]
    scan = config["scan"]

    mm_per_px = float(sensor["mm_per_px"])
    semi_x = float(sensor["width"]) / 2.0 * float(scan["contact_ratio"]) * mm_per_px
    semi_y = float(sensor["height"]) / 2.0 * float(scan["contact_ratio"]) * mm_per_px
    center_x = float(jitter_px[0]) * mm_per_px
    center_y = float(jitter_px[1]) * mm_per_px

    inside_ellipse = ((local_x - center_x) / semi_x) ** 2 + (
        (local_y - center_y) / semi_y
    ) ** 2 <= 1.0
    inside_object = (
        (world_x >= 0.0)
        & (world_x <= float(obj["object_w"]))
        & (world_y >= 0.0)
        & (world_y <= float(obj["object_h"]))
    )
    return inside_ellipse & inside_object


def make_block_arrays(config, surface, block, local_x, local_y, height_error, rng):
    """生成一块的局部数据，返回 H、G、N、L、C 五个数组。

    H 是局部高度图（mm）；G 是 (h, w, 2) 的梯度；N 是 (h, w, 3) 的单位法向；
    L 是曲率图；C 是接触掩码。C 以外的像素也照常算，只有 L 会被置 0。
    """
    sensor = config["sensor"]
    errors = config["errors"]

    mm_per_px = float(sensor["mm_per_px"])
    h_sign = float(sensor["h_sign"])

    cos_t = np.cos(block["theta_rad"])
    sin_t = np.sin(block["theta_rad"])
    world_x = cos_t * local_x - sin_t * local_y + block["tx"]
    world_y = sin_t * local_x + cos_t * local_y + block["ty"]

    height = h_sign * surface(world_x, world_y)

    b, ax, ay = height_error
    if errors["enable_height_errors"]:
        height = height + b + ax * local_x + ay * local_y
        noise_std = float(errors["noise_std"])
        height = height + rng.normal(0.0, noise_std, size=height.shape)

    height = height.astype(np.float32)

    # 梯度：单位是 mm/mm，np.gradient 的间距参数用 mm_per_px
    gradient = np.empty(height.shape + (2,), dtype=np.float32)
    gradient[:, :, 0] = np.gradient(height, mm_per_px, axis=1)
    gradient[:, :, 1] = np.gradient(height, mm_per_px, axis=0)

    # 法向：叠成 [-dz/dx, -dz/dy, 1] 再逐像素归一化
    normals = np.stack(
        [-gradient[:, :, 0], -gradient[:, :, 1], np.ones_like(gradient[:, :, 0])],
        axis=2,
    )
    normals = normals / np.linalg.norm(normals, axis=2, keepdims=True)

    # 曲率：这里 np.gradient 不带间距参数，和约定完全一致
    laplacian = np.gradient(gradient[:, :, 0], axis=1) + np.gradient(
        gradient[:, :, 1], axis=0
    )
    laplacian = cv2.GaussianBlur(np.ascontiguousarray(laplacian), (5, 5), 0)

    contact = make_contact_mask(
        config,
        local_x,
        local_y,
        world_x,
        world_y,
        block["contact_jitter"],
    )
    laplacian[~contact] = 0.0
    laplacian = np.clip(laplacian, -0.7, 0.7)

    return {
        "H": height,
        "G": gradient.astype(np.float32),
        "N": normals.astype(np.float32),
        "L": laplacian.astype(np.float32),
        "C": contact,
    }


# ---------------------------------------------------------------------------
# 真实表面网格、预览图
# ---------------------------------------------------------------------------


def make_truth_grid(config, surface):
    """在规则网格上采样真实表面。

    网格间隔是 mm_per_px，第 0 行第 0 列的中心在 (res/2, res/2)，
    行向 +y、列向 +x，覆盖整个物体矩形（边缘可能多出不到一个格子）。
    返回 (surface_true, grid)，grid 里是 x0_mm、y0_mm、res_mm、rows、cols。
    """
    sensor = config["sensor"]
    obj = config["object"]

    res = float(sensor["mm_per_px"])
    x0 = res / 2.0
    y0 = res / 2.0
    # 加 1 是因为要含第 0 列；ceil 保证最后一个格子越过物体边界
    cols = int(np.ceil((float(obj["object_w"]) - x0) / res)) + 1
    rows = int(np.ceil((float(obj["object_h"]) - y0) / res)) + 1

    xs = x0 + np.arange(cols, dtype=np.float64) * res
    ys = y0 + np.arange(rows, dtype=np.float64) * res
    grid_x, grid_y = np.meshgrid(xs, ys)
    surface_true = surface(grid_x, grid_y).astype(np.float32)

    grid = {
        "x0_mm": float(x0),
        "y0_mm": float(y0),
        "res_mm": float(res),
        "rows": int(rows),
        "cols": int(cols),
    }
    return surface_true, grid


def write_preview(path, config, surface_true, grid, blocks):
    """画预览图：高度图 + 每块的真实矩形轮廓和编号 + 红色划痕折线。"""
    sensor = config["sensor"]
    obj = config["object"]

    res = float(grid["res_mm"])
    x0 = float(grid["x0_mm"])
    y0 = float(grid["y0_mm"])
    rows = int(grid["rows"])
    cols = int(grid["cols"])

    # imshow 的 extent 给的是像素边界，而 x0、y0 是像素中心，所以各向外让半格
    extent = (
        x0 - res / 2.0,
        x0 + (cols - 0.5) * res,
        y0 - res / 2.0,
        y0 + (rows - 0.5) * res,
    )

    fig, ax = plt.subplots(figsize=(12.0, 5.0))
    image = ax.imshow(
        surface_true, origin="lower", extent=extent, cmap="viridis", aspect="equal"
    )
    fig.colorbar(image, ax=ax, label="surface height (mm)")

    block_w = float(sensor["width"]) * res
    block_h = float(sensor["height"]) * res
    # 单位方块的四个角，乘上半宽半高就是传感器视野的矩形
    unit_corners = np.array(
        [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]]
    )
    corners = unit_corners * np.array([block_w / 2.0, block_h / 2.0])

    for block in blocks:
        pose = block["T_true"]
        world_corners = corners @ pose[:2, :2].T + pose[:2, 3]
        ax.plot(world_corners[:, 0], world_corners[:, 1], color="white", linewidth=0.6)
        ax.text(
            pose[0, 3],
            pose[1, 3],
            str(block["kid"]),
            color="black",
            fontsize=5,
            ha="center",
            va="center",
        )

    scratch = np.array(
        [(float(px), float(py)) for px, py in obj["scratch_polyline"]], dtype=float
    )
    ax.plot(scratch[:, 0], scratch[:, 1], color="red", linewidth=2.0)

    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(
        "Synthetic surface and scan blocks ({} keyframes)".format(len(blocks))
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 写文件
# ---------------------------------------------------------------------------


def _write_poses_csv(path, blocks, poses):
    """写位姿表，表头是 kid,group,kept 加上 T_world_kf 前三行的 12 个数。"""
    header = ["kid", "group", "kept"]
    for row in range(3):
        for col in range(4):
            header.append("t{}{}".format(row, col))

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for block, pose in zip(blocks, poses):
            line = [block["kid"], 0, 1]
            for row in range(3):
                for col in range(4):
                    line.append("{:.10f}".format(float(pose[row, col])))
            writer.writerow(line)


def _write_keyframes_csv(path, rows):
    """写局部关键帧表：kid,fid,trial,n_contact。"""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["kid", "fid", "trial", "n_contact"])
        for kid, n_contact in rows:
            writer.writerow([kid, kid * 10, 0, n_contact])


def _write_edges_csv(path, count):
    """写位姿图边表：相邻编号之间一条 odometry，accepted=1。"""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["kid_a", "kid_b", "type", "accepted"])
        for kid in range(count - 1):
            writer.writerow([kid, kid + 1, "odometry", 1])


def _write_height_errors_csv(path, blocks, height_errors):
    """写每块人为加的高度误差：kid,b,ax,ay。"""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["kid", "b", "ax", "ay"])
        for block, (b, ax, ay) in zip(blocks, height_errors):
            writer.writerow(
                [block["kid"], "{:.10f}".format(b), "{:.10f}".format(ax), "{:.10f}".format(ay)]
            )


def _write_project_yaml(path, config, created):
    """写 project.yaml，说明这是合成数据。"""
    sensor = config["sensor"]
    info = {
        "raw": None,
        "synthetic": True,
        "created": created,
        "code_version": git_short_hash(),
        "mm_per_px": float(sensor["mm_per_px"]),
        "width": int(sensor["width"]),
        "height": int(sensor["height"]),
    }
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(info, f, sort_keys=False, allow_unicode=True)


def _write_config_used(path, config, seed):
    """把本次实际用的全部参数连同 seed 原样写下来。"""
    used = copy.deepcopy(config)
    used["seed"] = int(seed)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(used, f, sort_keys=False, allow_unicode=True)


def _write_scratches_json(path, config):
    """写真实划痕：编号、折线、总长、最大深度。"""
    points = [[float(px), float(py)] for px, py in config["object"]["scratch_polyline"]]
    length = 0.0
    for (ax, ay), (bx, by) in zip(points[:-1], points[1:]):
        length += float(np.hypot(bx - ax, by - ay))

    data = {
        "scratches": [
            {
                "id": 0,
                "polyline_mm": points,
                "length_mm": length,
                "max_depth_mm": float(config["object"]["scratch_depth"]),
            }
        ]
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 总入口
# ---------------------------------------------------------------------------


def generate_project(out_dir, config, seed=0):
    """生成一个完整的合成项目文件夹。

    out_dir 是项目文件夹路径（不存在就新建），config 是参数字典，
    seed 是随机种子。返回一个摘要字典，供命令行打印。

    随机数的取用顺序是固定的：先造表面，再规划扫描，再抽接触掩码的抖动、
    高度误差、位姿误差，最后在逐块生成时抽高度噪声。
    所以同一个 seed、同一份参数，结果完全相同。
    """
    start_time = time.perf_counter()
    out_dir = Path(out_dir)
    (out_dir / "local").mkdir(parents=True, exist_ok=True)
    (out_dir / "registration").mkdir(parents=True, exist_ok=True)
    (out_dir / "truth").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    # 1. 真实表面
    surface = make_surface(config, rng)
    logger.info(
        "表面参数：%d 个鼓包，%d 个细纹理，划痕折线 %d 个顶点",
        int(config["object"]["n_bumps"]),
        int(config["object"]["n_texture"]),
        len(config["object"]["scratch_polyline"]),
    )

    # 2. 扫描规划
    blocks = plan_scan(config, rng)

    # 3. 其余随机量：接触抖动、高度误差、位姿误差
    contact_jitters = _draw_contact_jitter(config, len(blocks), rng)
    height_errors = _draw_height_errors(config, len(blocks), rng)
    poses_used = _draw_pose_errors(config, blocks, rng)
    for block, jitter in zip(blocks, contact_jitters):
        block["contact_jitter"] = jitter

    # 4. 逐块生成局部数据
    local_x, local_y = local_pixel_grid(config)
    keyframe_rows = []
    for block in blocks:
        arrays = make_block_arrays(
            config,
            surface,
            block,
            local_x,
            local_y,
            height_errors[block["kid"]],
            rng,
        )
        np.savez_compressed(
            out_dir / "local" / "kf_{:04d}.npz".format(block["kid"]),
            H=arrays["H"],
            G=arrays["G"],
            N=arrays["N"],
            L=arrays["L"],
            C=arrays["C"],
        )
        keyframe_rows.append((block["kid"], int(arrays["C"].sum())))
        logger.debug(
            "关键帧 %d/%d：接触像素 %d",
            block["kid"] + 1,
            len(blocks),
            keyframe_rows[-1][1],
        )

    # 5. 写表和真值
    created = datetime.now().isoformat(timespec="seconds")
    _write_project_yaml(out_dir / "project.yaml", config, created)
    _write_config_used(out_dir / "config_used.yaml", config, seed)
    _write_keyframes_csv(out_dir / "local" / "keyframes.csv", keyframe_rows)
    _write_poses_csv(out_dir / "registration" / "poses.csv", blocks, poses_used)
    _write_edges_csv(out_dir / "registration" / "edges.csv", len(blocks))
    _write_poses_csv(
        out_dir / "truth" / "poses_true.csv", blocks, [b["T_true"] for b in blocks]
    )
    _write_height_errors_csv(
        out_dir / "truth" / "height_errors.csv", blocks, height_errors
    )

    surface_true, grid = make_truth_grid(config, surface)
    np.save(out_dir / "truth" / "surface_true.npy", surface_true)
    with open(out_dir / "truth" / "surface_grid.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(grid, f, sort_keys=False)

    _write_scratches_json(out_dir / "truth" / "scratches_true.json", config)
    write_preview(out_dir / "preview.png", config, surface_true, grid, blocks)

    elapsed = time.perf_counter() - start_time
    logger.info(
        "项目已写出：%s（%d 块，表面网格 %d 行 × %d 列，耗时 %.2f 秒）",
        out_dir,
        len(blocks),
        int(grid["rows"]),
        int(grid["cols"]),
        elapsed,
    )

    return {
        "out_dir": str(out_dir),
        "n_keyframes": len(blocks),
        "seed": int(seed),
        "surface_rows": int(grid["rows"]),
        "surface_cols": int(grid["cols"]),
        "elapsed_s": elapsed,
    }
