"""用同一帧分别跑旧、新标定模型，比较高度图，检查新模型有没有把深度带偏。

用法（在 tactile-recon 文件夹里）：

    python scripts/compare_calib.py \
        --input ../TactileData/raw/20261112_orange01 \
        --frame 118 \
        --old-calib ../TactileData/reference/gelslam_dataset/gelsight_calibrations/gelsight1 \
        --new-calib ../TactileData/calibration/gelsight_mini_r0b_20261115 \
        --output ../TactileData/checks/calib_compare_20261115/

做法：同一段视频、同一帧、同一个背景（开头 background_frames 帧求平均），
分别用两个 Reconstructor 出高度图 H（像素），乘 mm_per_px 换成毫米。
接触区用和背景的颜色差（阈值 15，和 gs_sdk standard 模式一致）单独算一次，
两个模型共用这个掩码，避免"各自的接触掩码不同"影响比较。

输出：height_old.png、height_new.png、compare.txt，并在终端打一行深度对比。
深度 = -H（压下去为正），报接触区内的均值和最大值。
"""
import argparse
import logging
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tactile  # noqa: E402,F401  确保 third_party 已加入搜索路径
from gs_sdk.gs_reconstruct import Reconstructor  # noqa: E402

logger = logging.getLogger("tactile.calibration")


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="比较新旧标定模型的高度图")
    parser.add_argument("--input", required=True, help="raw/<扫描名>/ 或 GelSLAM 数据集文件夹")
    parser.add_argument("--frame", type=int, default=118, help="用哪一帧（默认 118）")
    parser.add_argument("--old-calib", required=True, help="旧标定文件夹（里面有 model/nnmodel.pth）")
    parser.add_argument("--new-calib", required=True, help="新标定文件夹（里面有 model/nnmodel.pth）")
    parser.add_argument("--output", required=True, help="输出文件夹")
    parser.add_argument("--color-threshold", type=float, default=15.0,
                        help="接触掩码的颜色差阈值（默认 15，和 gs_sdk standard 一致）")
    return parser.parse_args()


def resolve_model_path(path):
    """标定文件夹 → model/nnmodel.pth；直接给 .pth 文件就原样返回。"""
    if os.path.isdir(path):
        return os.path.join(path, "model", "nnmodel.pth")
    return path


def read_meta(scan_dir):
    """读 raw 的 meta.yaml；没有就返回默认值（mm_per_px 0.0634、背景 10 帧）。"""
    meta_path = os.path.join(scan_dir, "meta.yaml")
    if os.path.isfile(meta_path):
        with open(meta_path, "r") as f:
            meta = yaml.safe_load(f)
        return float(meta["mm_per_px"]), int(meta.get("background_frames", 10))
    return 0.0634, 10


def read_background_and_frame(video_path, frame_index, n_background):
    """读开头 n_background 帧求平均当背景，再读第 frame_index 帧。

    :return: (background float32, image uint8)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError("打不开视频 {}".format(video_path))
    bg_frames = []
    target = None
    fid = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if fid < n_background:
                bg_frames.append(image.astype(np.float32))
            if fid == frame_index:
                target = image
                break
            fid += 1
    finally:
        cap.release()
    if target is None:
        raise SystemExit("视频里没有第 {} 帧".format(frame_index))
    if not bg_frames:
        raise SystemExit("没读到背景帧（background_frames={}）".format(n_background))
    background = np.mean(bg_frames, axis=0).astype(np.float32)
    return background, target


def contact_mask(image, background, threshold):
    """接触掩码：颜色差 > 阈值，再做和 gs_sdk standard 一样的膨胀、腐蚀。"""
    diff = image.astype(np.float32) - background
    mask = np.linalg.norm(diff, axis=2) > threshold
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8))
    mask = cv2.erode(mask, np.ones((15, 15), np.uint8))
    return mask.astype(bool)


def height_map(model_path, background, image, mm_per_px):
    """用一个标定模型出高度图，返回 mm 单位的 H。"""
    recon = Reconstructor(model_path, contact_mode="standard", device="cpu")
    recon.load_bg(background)
    _, height_px, _ = recon.get_surface_info(image, mm_per_px)
    return height_px.astype(np.float32) * mm_per_px


def save_height_png(path, height_mm, mask, title, vmin, vmax):
    """把高度图存成 PNG（只画接触区附近，背景留白）。"""
    h, w = height_mm.shape
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise SystemExit("接触掩码是空的，换一帧试试")
    x0, x1 = max(0, xs.min() - 20), min(w, xs.max() + 21)
    y0, y1 = max(0, ys.min() - 20), min(h, ys.max() + 21)

    fig, ax = plt.subplots(figsize=(5, 4), dpi=150)
    im = ax.imshow(height_mm[y0:y1, x0:x1], cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("u (px)")
    ax.set_ylabel("v (px)")
    fig.colorbar(im, ax=ax, label="H (mm)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    """跑两个模型、比较深度、存图和一行结论。"""
    args = parse_args()
    input_dir = os.path.abspath(args.input)
    video_path = os.path.join(input_dir, "video.avi")
    if not os.path.isfile(video_path):
        raise SystemExit("找不到视频 {}".format(video_path))
    os.makedirs(args.output, exist_ok=True)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    mm_per_px, n_background = read_meta(input_dir)
    background, image = read_background_and_frame(video_path, args.frame, n_background)
    logger.info("输入 %s，第 %d 帧，mm_per_px=%.4f，背景 %d 帧",
                video_path, args.frame, mm_per_px, n_background)

    old_model = resolve_model_path(args.old_calib)
    new_model = resolve_model_path(args.new_calib)
    for path in (old_model, new_model):
        if not os.path.isfile(path):
            raise SystemExit("找不到标定模型 {}".format(path))

    height_old = height_map(old_model, background, image, mm_per_px)
    height_new = height_map(new_model, background, image, mm_per_px)

    mask = contact_mask(image, background, args.color_threshold)
    logger.info("接触掩码像素数 %d", int(mask.sum()))

    # 深度 = -H，压进去为正
    depth_old = -height_old[mask]
    depth_new = -height_new[mask]
    mean_old, max_old = float(depth_old.mean()), float(depth_old.max())
    mean_new, max_new = float(depth_new.mean()), float(depth_new.max())
    mean_diff = abs(mean_old - mean_new)
    max_diff = abs(max_old - max_new)

    vmin = float(min(height_old.min(), height_new.min()))
    vmax = float(max(height_old.max(), height_new.max()))
    save_height_png(os.path.join(args.output, "height_old.png"), height_old, mask,
                    "old: {}".format(os.path.basename(os.path.normpath(args.old_calib))), vmin, vmax)
    save_height_png(os.path.join(args.output, "height_new.png"), height_new, mask,
                    "new: {}".format(os.path.basename(os.path.normpath(args.new_calib))), vmin, vmax)

    line = ("接触区深度：旧 均值 {:.3f} / 最大 {:.3f} mm；新 均值 {:.3f} / 最大 {:.3f} mm；"
            "绝对差 均值 {:.3f} / 最大 {:.3f} mm").format(
                mean_old, max_old, mean_new, max_new, mean_diff, max_diff)
    logger.info(line)
    with open(os.path.join(args.output, "compare.txt"), "w", encoding="utf-8") as f:
        f.write("输入：{}\n".format(video_path))
        f.write("帧：{}\n".format(args.frame))
        f.write("旧标定：{}\n".format(old_model))
        f.write("新标定：{}\n".format(new_model))
        f.write("接触掩码像素数：{}\n".format(int(mask.sum())))
        f.write(line + "\n")


if __name__ == "__main__":
    main()
