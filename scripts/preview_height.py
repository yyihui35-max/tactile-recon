"""对一段扫描出一张高度图预览：原图、高度图（mm）、接触掩码三幅并排。

用法（在仓库根目录）：
    python scripts/preview_height.py --input ../TactileData/checks/replay_bodhi01
    python scripts/preview_height.py --input <扫描文件夹> --frame 120 --max-frames 300

没给 --frame 时，自动挑接触像素最多的那一帧。结果写到 数据根目录/checks/<时间戳>/。
"""

import argparse
import datetime
import logging
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tactile import pipeline  # noqa: E402
from tactile.io.paths import data_root  # noqa: E402
from tactile.io.scan import iter_video_frames, read_scan  # noqa: E402
from tactile.sensor import LocalShapeEstimator  # noqa: E402

logger = logging.getLogger("tactile.capture")


def make_check_dir():
    """在 checks/ 下新建带时间戳的文件夹；同一秒已存在就加 _01、_02。"""
    base = os.path.join(data_root(), "checks", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder = base
    index = 1
    while os.path.exists(folder):
        folder = "{}_{:02d}".format(base, index)
        index += 1
    os.makedirs(folder)
    return folder


def main():
    """读扫描、逐帧算局部形貌、挑一帧存图。"""
    parser = argparse.ArgumentParser(description="出一张高度图预览")
    parser.add_argument("--input", required=True, help="扫描文件夹（raw/<扫描名>/ 或 GelSLAM 数据集）")
    parser.add_argument("--frame", type=int, default=None,
                        help="指定帧号；不填就挑接触像素最多的帧")
    parser.add_argument("--max-frames", type=int, default=300,
                        help="最多处理多少帧（默认 300）")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    config = pipeline.load_config()
    scan = read_scan(args.input)
    estimator = LocalShapeEstimator(
        scan.calibration_path, scan.mm_per_px, config["sensor"], scan.background_frames
    )

    # 给了 --frame 就一定要处理到那一帧；没给就最多处理 max_frames 帧
    limit = args.max_frames if args.frame is None else max(args.max_frames, args.frame + 1)

    best_frame = None
    best_image = None
    best_fid = None
    best_contact = -1

    for fid, image in iter_video_frames(scan):
        if fid >= limit:
            break
        frame = estimator.process(image)
        if frame is None:
            continue

        contact_count = int(frame.C.sum())
        if args.frame is not None:
            if fid == args.frame:
                best_frame, best_image, best_fid, best_contact = frame, image, fid, contact_count
                break
            continue

        if contact_count == 0:
            # 没接触的帧不参与“接触像素最多”的挑选
            continue

        if contact_count > best_contact:
            best_frame, best_image, best_fid, best_contact = frame, image, fid, contact_count

    if best_frame is None:
        if args.frame is not None:
            raise RuntimeError("指定的帧 {} 不存在，或者是前 background_frames 帧（还在估背景）"
                               .format(args.frame))
        raise RuntimeError("前 {} 帧里没有任何一帧有接触".format(limit))

    logger.info("使用帧 %d，接触像素 %d", best_fid, best_contact)

    # 高度换算成 mm；接触区以外设成 NaN，画出来就是空白
    height_mm = best_frame.H.astype(np.float64) * float(scan.mm_per_px)
    masked_height = np.where(best_frame.C, height_mm, np.nan)
    values = height_mm[best_frame.C]
    if values.size == 0:
        logger.warning("这一帧没有接触像素，高度统计跳过")
    else:
        logger.info("接触区内高度：最小 %.4f mm，最大 %.4f mm，中位数 %.4f mm",
                    float(values.min()), float(values.max()), float(np.median(values)))

    check_dir = make_check_dir()
    scan_name = os.path.basename(os.path.normpath(scan.input_dir))

    # 三幅并排
    rgb = cv2.cvtColor(best_image, cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    axes[0].imshow(rgb)
    axes[0].set_title("frame {}".format(best_fid))
    axes[0].axis("off")

    image = axes[1].imshow(masked_height, cmap="viridis")
    axes[1].set_title("height (mm), contact only")
    fig.colorbar(image, ax=axes[1], fraction=0.046)

    axes[2].imshow(best_frame.C, cmap="gray")
    axes[2].set_title("contact mask")

    fig.suptitle("{}  frame {}  mm_per_px={:.4f}".format(
        scan_name, best_fid, scan.mm_per_px))
    fig.tight_layout()
    preview_path = os.path.join(
        check_dir, "height_{}_f{}.png".format(scan_name, best_fid))
    fig.savefig(preview_path, dpi=130)
    plt.close(fig)
    logger.info("高度图预览：%s", preview_path)

    # 原始帧单独存一份，给 measure_px.py 用
    frame_path = os.path.join(check_dir, "frame_{}.png".format(best_fid))
    cv2.imwrite(frame_path, best_image)
    logger.info("原始帧：%s（%d×%d）", frame_path, best_image.shape[1], best_image.shape[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
