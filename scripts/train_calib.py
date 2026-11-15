"""读钢球标定帧，训练 GelSight 的 BGRXYMLPNet，输出 nnmodel.pth。

用法（在 tactile-recon 文件夹里）：

    python scripts/train_calib.py \
        --data-root ../TactileData \
        --calib-name gelsight_mini_r0b_20261115 \
        --epochs 50

训练数据的来源：
- collect_calib_frames.py 生成的 catalog.csv（每帧的路径、球直径、圆心、像素半径）。
- 已知球半径 R，接触圆内每个像素相对圆心的偏移 (dx, dy) 决定真实梯度：
      gx = dx / sqrt(R² - dx² - dy²)，gy = dy / sqrt(R² - dx² - dy²)
  再取 arctan 得到训练目标 θx、θy。
- 输入特征是 gs_sdk 的 image2bgrxys：B/255、G/255、R/255、x、y。
- 只取球面倾角 ≤ --max-label-angle-deg（默认 45°）的像素。接触圆最外圈坡度很大，
  GelSight 的 RGB 响应在那里接近饱和，标签和颜色不再一一对应；用全圆训练时 loss 卡在
  0.03 左右，验证深度还会发散。外圈留给以后有更好的数据再说。

接触深度 d 只用 gs_sdk 的 Poisson 重建粗估（借 reference 里的旧标定），用来算球面高度 h；
梯度标签本身和 d 无关。d 会被钳制到 [-2.0, -0.3] mm。
"""
import argparse
import csv
import glob
import logging
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tactile  # noqa: E402,F401  确保 third_party 已加入搜索路径
from gs_sdk.gs_reconstruct import BGRXYMLPNet, Reconstructor, image2bgrxys  # noqa: E402
from tactile.io.paths import data_root  # noqa: E402

logger = logging.getLogger("tactile.calibration")

DEPTH_MIN_MM = -2.0
DEPTH_MAX_MM = -0.3


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="用钢球压痕训练 GelSight 标定模型")
    parser.add_argument("--data-root", default=None,
                        help="数据根目录，默认 ../TactileData（也可以用环境变量 TACTILE_DATA）")
    parser.add_argument("--calib-name", default="gelsight_mini_r0b_20261115",
                        help="collect_calib_frames.py 的 --output-name")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数（默认 50）")
    parser.add_argument("--batch-size", type=int, default=4096, help="每批像素数（默认 4096）")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam 学习率（默认 1e-3）")
    parser.add_argument("--seed", type=int, default=0, help="随机种子（默认 0）")
    parser.add_argument("--depth-calib", default=None,
                        help="粗估接触深度用的旧标定文件夹，默认 reference/gelslam_dataset/"
                             "gelsight_calibrations/gelsight1；没有就用球冠公式兜底")
    parser.add_argument("--mm-per-px", type=float, default=None,
                        help="每像素多少毫米；不填就从 raw/ 下钢球视频的 meta.yaml 读，默认 0.0634")
    parser.add_argument("--max-label-angle-deg", type=float, default=45.0,
                        help="只用球面倾角不超过这个值的像素训练（默认 45°；外圈颜色饱和，标签不可靠）")
    return parser.parse_args()


def resolve_model_path(path):
    """标定文件夹 → model/nnmodel.pth；直接给 .pth 文件就原样返回。"""
    if os.path.isdir(path):
        return os.path.join(path, "model", "nnmodel.pth")
    return path


def find_mm_per_px(root):
    """从 raw/ 下钢球视频的 meta.yaml 读 mm_per_px；读不到就用 0.0634。"""
    clips = sorted(glob.glob(os.path.join(root, "raw", "20261115_steel_ball_5mm_*", "meta.yaml")))
    if clips:
        with open(clips[0], "r") as f:
            return float(yaml.safe_load(f)["mm_per_px"])
    return 0.0634


def read_catalog(calib_dir):
    """读 catalog.csv，返回字典列表（数值列转成 float）。"""
    path = os.path.join(calib_dir, "catalog.csv")
    with open(path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("diameter", "cx_px", "cy_px", "r_px"):
            row[key] = float(row[key])
    return rows


def estimate_depth_mm(recon, image, mm_per_px, cx, cy, r_px, radius_mm):
    """粗估接触深度（mm，负数）：旧标定做 Poisson 重建，取接触圆内高度的第 5 百分位。

    :param recon: 载入背景后的 gs_sdk.Reconstructor；None 时用球冠公式兜底。
    :return: 钳制到 [-2.0, -0.3] 的深度（mm）。
    """
    if recon is not None:
        _, height_px, _ = recon.get_surface_info(image, mm_per_px)
        h, w = height_px.shape
        ys, xs = np.mgrid[0:h, 0:w]
        circle = (xs - cx) ** 2 + (ys - cy) ** 2 <= r_px ** 2
        if circle.any():
            depth_mm = float(np.percentile(height_px[circle], 5)) * mm_per_px
        else:
            depth_mm = 0.0
    else:
        # 球冠几何：接触圆半径 r 和压深 d 满足 r² ≈ 2 R |d|
        r_mm = r_px * mm_per_px
        depth_mm = -(r_mm ** 2) / (2.0 * radius_mm)
    return float(np.clip(depth_mm, DEPTH_MIN_MM, DEPTH_MAX_MM))


def build_dataset(calib_dir, background, mm_per_px, recon, max_label_angle_deg):
    """逐帧构造训练样本，返回 (features, targets, 统计信息)。

    接触圆内球的坡度是 r / sqrt(R²-r²)，越靠外圈越陡。超过 max_label_angle_deg 的像素
    只参与"接触检测"，不参与训练：那里颜色响应饱和，标签和颜色对不上。
    """
    rows = read_catalog(calib_dir)
    if not rows:
        raise SystemExit("catalog.csv 是空的，先跑 collect_calib_frames.py")

    features_list = []
    targets_list = []
    depths = []
    radii = []
    above_plane = 0
    total = 0
    dropped_by_angle = 0

    for i, row in enumerate(rows):
        image_path = os.path.join(calib_dir, row["experiment_reldir"], "gelsight.png")
        image = cv2.imread(image_path)
        if image is None:
            raise IOError("读不了图像 {}".format(image_path))

        diameter = float(row["diameter"])
        radius_mm = diameter / 2.0
        cx, cy, r_px = row["cx_px"], row["cy_px"], row["r_px"]

        depth_mm = estimate_depth_mm(recon, image, mm_per_px, cx, cy, r_px, radius_mm)
        depths.append(depth_mm)
        radii.append(r_px * mm_per_px)

        h, w = image.shape[:2]
        ys, xs = np.mgrid[0:h, 0:w]
        dx = (xs - cx) * mm_per_px
        dy = (ys - cy) * mm_per_px
        rr = dx * dx + dy * dy

        inside = (xs - cx) ** 2 + (ys - cy) ** 2 <= r_px ** 2
        valid = inside & (rr < radius_mm * radius_mm)
        if not valid.any():
            logger.warning("[%d/%d] %s 没有有效像素，跳过", i + 1, len(rows), row["experiment_reldir"])
            continue

        root = np.sqrt(np.maximum(radius_mm ** 2 - rr[valid], 1e-12))
        true_gx = dx[valid] / root
        true_gy = dy[valid] / root
        angles = np.column_stack([np.arctan(true_gx), np.arctan(true_gy)]).astype(np.float32)

        # 坡度太大的外圈不参与训练（颜色饱和，标签不可靠）。
        # 这里用球面总倾角 arctan(r / sqrt(R²-r²))，不是单个轴的 arctan(gx)。
        tilt_deg = np.degrees(np.arctan(np.hypot(true_gx, true_gy)))
        keep = tilt_deg <= max_label_angle_deg
        dropped_by_angle += int((~keep).sum())
        angles = angles[keep]
        if len(angles) == 0:
            logger.warning("[%d/%d] %s 的像素全部超过 %d°，跳过", i + 1, len(rows),
                           row["experiment_reldir"], max_label_angle_deg)
            continue

        # 球面高度 h 只用来做诊断：h > 0 的像素在接触平面以上，说明检测圆比真实接触区偏大
        zc = depth_mm + radius_mm
        height = zc - root
        above_plane += int((height > 0).sum())
        total += int(valid.sum())

        bgrxys = image2bgrxys(image).reshape(-1, 5)
        features = bgrxys[valid.reshape(-1)]
        features_list.append(features[keep])
        targets_list.append(angles)

        if (i + 1) % 20 == 0:
            logger.info("已处理 %d/%d 帧", i + 1, len(rows))

    if not features_list:
        raise SystemExit("没有构造出任何训练样本")

    features = np.concatenate(features_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    stats = {
        "n_rows": len(rows),
        "n_samples": int(len(features)),
        "depth_min": float(np.min(depths)),
        "depth_median": float(np.median(depths)),
        "depth_max": float(np.max(depths)),
        "radius_min": float(np.min(radii)),
        "radius_median": float(np.median(radii)),
        "radius_max": float(np.max(radii)),
        "above_plane_ratio": (above_plane / total) if total else 0.0,
        "dropped_by_angle": dropped_by_angle,
    }
    return features, targets, stats


def train(features, targets, epochs, batch_size, lr, seed):
    """训练 BGRXYMLPNet，返回 (模型, 每轮 loss 列表)。"""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = BGRXYMLPNet()
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    x_all = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))
    y_all = torch.from_numpy(np.ascontiguousarray(targets, dtype=np.float32))
    n = len(x_all)
    losses = []

    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            pred = model(x_all[idx])
            loss = loss_fn(pred, y_all[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(idx)
        mean_loss = total_loss / n
        losses.append(mean_loss)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            logger.info("epoch %d/%d  loss %.6f", epoch, epochs, mean_loss)
    return model, losses


def main():
    """读数据、训练、保存 nnmodel.pth。"""
    args = parse_args()
    root = os.path.abspath(args.data_root or data_root())
    calib_dir = os.path.join(root, "calibration", args.calib_name)
    catalog_path = os.path.join(calib_dir, "catalog.csv")
    background_path = os.path.join(calib_dir, "background.png")
    if not os.path.isfile(catalog_path):
        raise SystemExit("找不到 {}，先跑 collect_calib_frames.py".format(catalog_path))

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger.info("标定目录 %s", calib_dir)

    background = cv2.imread(background_path)
    if background is None:
        raise SystemExit("读不了背景图 {}".format(background_path))

    mm_per_px = args.mm_per_px if args.mm_per_px is not None else find_mm_per_px(root)
    logger.info("mm_per_px=%.4f", mm_per_px)

    # 粗估接触深度用的旧标定（只在训练阶段用来算 h，不参与标签）
    depth_calib = args.depth_calib or os.path.join(
        root, "reference", "gelslam_dataset", "gelsight_calibrations", "gelsight1")
    depth_model_path = resolve_model_path(depth_calib)
    recon = None
    if os.path.isfile(depth_model_path):
        recon = Reconstructor(depth_model_path, contact_mode="standard", device="cpu")
        recon.load_bg(background)
        logger.info("深度粗估用旧标定 %s", depth_model_path)
    else:
        logger.warning("找不到旧标定 %s，接触深度改用球冠公式兜底", depth_model_path)

    t0 = time.time()
    features, targets, stats = build_dataset(
        calib_dir, background, mm_per_px, recon, args.max_label_angle_deg)
    logger.info("训练样本：%d 帧 catalog，%d 个像素（倾角 > %d° 丢掉 %d 个）",
                stats["n_rows"], stats["n_samples"], args.max_label_angle_deg, stats["dropped_by_angle"])
    logger.info("接触深度 mm：最小 %.3f，中位 %.3f，最大 %.3f",
                stats["depth_min"], stats["depth_median"], stats["depth_max"])
    logger.info("接触圆半径 mm：最小 %.2f，中位 %.2f，最大 %.2f",
                stats["radius_min"], stats["radius_median"], stats["radius_max"])
    logger.info("接触圆内 h>0 的像素占比 %.1f%%（只作诊断）", 100 * stats["above_plane_ratio"])

    model, losses = train(features, targets, args.epochs, args.batch_size, args.lr, args.seed)

    model_path = os.path.join(calib_dir, "model", "nnmodel.pth")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(model.state_dict(), model_path)
    n_up = sum(1 for a, b in zip(losses, losses[1:]) if b > a)
    logger.info("loss 单调下降：%s（回升 %d 次）", "是" if n_up == 0 else "否", n_up)
    logger.info("训练完成：%d 轮，最终 loss %.6f，用时 %.1f 秒",
                args.epochs, losses[-1], time.time() - t0)
    logger.info("模型已保存 %s", model_path)


if __name__ == "__main__":
    main()
