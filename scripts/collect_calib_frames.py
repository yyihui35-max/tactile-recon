"""从钢球压痕视频里提取标定帧，整理成 gs_sdk 训练用的格式。

用法（在 tactile-recon 文件夹里）：

    python scripts/collect_calib_frames.py \
        --data-root ../TactileData \
        --output-name gelsight_mini_r0b_20261115

做的事：
1. 从第一段视频的第 0 帧取背景图（录制开始时传感器没有接触）。
2. 对每段视频，用和背景的像素差找出接触帧，均匀采样最多 --max-frames-per-clip 帧。
3. 每帧用背景差分图找最大连通区域，拟合最小外接圆，得到圆心和像素半径；
   半径换算成毫米后不在 [2.0, 4.5] 范围内的帧跳过。
4. 保存成 数据根目录/calibration/<名字>/：
       background.png
       catalog.csv          每行：experiment_reldir,diameter,cx_px,cy_px,r_px
       6.000mm/<n>/gelsight.png
       model/               空目录，train_calib.py 把 nnmodel.pth 写到这里

球是 6 mm 直径（半径 3 mm）；录制时 --object 写成 steel_ball_5mm 是笔误，这里按 6 mm 处理。
"""
import argparse
import csv
import glob
import logging
import os
import shutil
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tactile.io.paths import data_root  # noqa: E402

logger = logging.getLogger("tactile.calibration")

CLIP_GLOB = "20261115_steel_ball_5mm_*"
CATALOG_HEADER = ["experiment_reldir", "diameter", "cx_px", "cy_px", "r_px"]


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="从钢球视频提取 GelSight 标定帧")
    parser.add_argument("--data-root", default=None,
                        help="数据根目录，默认 ../TactileData（也可以用环境变量 TACTILE_DATA）")
    parser.add_argument("--output-name", default="gelsight_mini_r0b_20261115",
                        help="输出到 数据根目录/calibration/<这个名字>/")
    parser.add_argument("--clip-pattern", default=CLIP_GLOB,
                        help="raw/ 下的视频文件夹名模式，默认 {}".format(CLIP_GLOB))
    parser.add_argument("--diameter-mm", type=float, default=6.0, help="钢球直径，默认 6.0 mm")
    parser.add_argument("--max-frames-per-clip", type=int, default=10,
                        help="每段视频最多取多少帧（默认 10）")
    parser.add_argument("--contact-threshold", type=float, default=8.0,
                        help="判定接触帧的阈值：和背景的 L2 差均值超过它（默认 8.0）")
    parser.add_argument("--mask-threshold", type=float, default=30.0,
                        help="检测接触圆的二值化阈值：背景差 L2 超过它（默认 30.0）")
    parser.add_argument("--min-radius-mm", type=float, default=2.0,
                        help="接触圆半径下限，小于它的帧跳过（默认 2.0 mm）")
    parser.add_argument("--max-radius-mm", type=float, default=4.5,
                        help="接触圆半径上限，大于它的帧跳过（默认 4.5 mm）")
    return parser.parse_args()


def read_frames(video_path):
    """把整段视频读成 BGR 图像列表。视频很小（320×240、约 95 帧），可以直接放内存。"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError("打不开视频 {}".format(video_path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise IOError("视频里没有帧：{}".format(video_path))
    return frames


def color_diff(frame, background):
    """逐像素和背景的 BGR 差的 L2 范数，返回 (h, w) float32。"""
    diff = frame.astype(np.float32) - background.astype(np.float32)
    return np.linalg.norm(diff, axis=2)


def contact_score(frame, background):
    """这一帧"离背景多远"：全图 L2 差的平均值。用来判断有没有接触。"""
    return float(color_diff(frame, background).mean())


def detect_contact_circle(frame, background, args):
    """找接触圆：背景差 → 二值化 → 最大连通区域 → 最小外接圆。

    :return: (cx_px, cy_px, r_px)；找不到合适的圆时返回 None。
    """
    diff = color_diff(frame, background)
    mask = (diff > args.mask_threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_labels <= 1:
        return None
    # 第 0 个标签是背景，从 1 开始找面积最大的
    areas = stats[1:, cv2.CC_STAT_AREA]
    label = 1 + int(np.argmax(areas))
    if stats[label, cv2.CC_STAT_AREA] < 200:
        return None

    ys, xs = np.where(labels == label)
    points = np.column_stack([xs, ys]).astype(np.float32)
    (cx, cy), r_px = cv2.minEnclosingCircle(points)
    return float(cx), float(cy), float(r_px)


def reset_output(out_dir, frames_dir_name):
    """清掉上次生成的 catalog 和帧目录，保留 model/ 等其它内容。"""
    catalog_path = os.path.join(out_dir, "catalog.csv")
    frames_dir = os.path.join(out_dir, frames_dir_name)
    if os.path.isfile(catalog_path):
        os.remove(catalog_path)
    if os.path.isdir(frames_dir):
        shutil.rmtree(frames_dir)
    os.makedirs(frames_dir)
    os.makedirs(os.path.join(out_dir, "model"), exist_ok=True)
    return catalog_path, frames_dir


def read_mm_per_px(clip_dir):
    """从 raw/<扫描名>/meta.yaml 读 mm_per_px。"""
    meta_path = os.path.join(clip_dir, "meta.yaml")
    with open(meta_path, "r") as f:
        meta = yaml.safe_load(f)
    return float(meta["mm_per_px"])


def sample_indices(contact_indices, max_frames):
    """从接触帧下标里均匀取最多 max_frames 个（保留首尾）。"""
    if len(contact_indices) <= max_frames:
        return list(contact_indices)
    picked = np.linspace(0, len(contact_indices) - 1, max_frames)
    picked = np.round(picked).astype(int)
    return [contact_indices[i] for i in sorted(set(picked))]


def main():
    """主流程：读视频、挑帧、检测圆、写 catalog 和图像。"""
    args = parse_args()
    root = os.path.abspath(args.data_root or data_root())
    raw_dir = os.path.join(root, "raw")
    clip_dirs = sorted(glob.glob(os.path.join(raw_dir, args.clip_pattern)))
    if not clip_dirs:
        raise SystemExit("在 {} 里没找到匹配 {} 的文件夹".format(raw_dir, args.clip_pattern))

    out_dir = os.path.join(root, "calibration", args.output_name)
    frames_dir_name = "{:.3f}mm".format(args.diameter_mm)
    catalog_path, frames_dir = reset_output(out_dir, frames_dir_name)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger.info("输入 %d 段视频：%s", len(clip_dirs), raw_dir)
    logger.info("输出 %s", out_dir)

    # 背景：第一段视频的第 0 帧（录制开始时没有接触）
    background = read_frames(os.path.join(clip_dirs[0], "video.avi"))[0]
    background_path = os.path.join(out_dir, "background.png")
    cv2.imwrite(background_path, background)
    logger.info("背景帧：%s 第 0 帧", os.path.basename(clip_dirs[0]))

    mm_per_px = read_mm_per_px(clip_dirs[0])
    logger.info("mm_per_px=%.4f，球直径 %.1f mm", mm_per_px, args.diameter_mm)

    rows = []
    n_candidates = 0
    n_saved = 0
    n_skipped = 0
    n_raw_frames = 0
    for clip_dir in clip_dirs:
        name = os.path.basename(clip_dir)
        try:
            frames = read_frames(os.path.join(clip_dir, "video.avi"))
        except IOError as exc:
            logger.warning("[%s] 读视频失败，跳过整段：%s", name, exc)
            continue
        n_raw_frames += len(frames)

        scores = np.array([contact_score(f, background) for f in frames])
        contact = np.where(scores > args.contact_threshold)[0]
        picked = sample_indices(contact, args.max_frames_per_clip)
        n_candidates += len(picked)

        saved_here = 0
        skipped_here = 0
        for fid in picked:
            circle = detect_contact_circle(frames[fid], background, args)
            if circle is None:
                skipped_here += 1
                logger.warning("[%s] 第 %d 帧：找不到接触区域，跳过", name, fid)
                continue
            cx, cy, r_px = circle
            r_mm = r_px * mm_per_px
            if not (args.min_radius_mm <= r_mm <= args.max_radius_mm):
                skipped_here += 1
                logger.warning("[%s] 第 %d 帧：接触圆半径 %.2f mm 不在 [%.1f, %.1f]，跳过",
                               name, fid, r_mm, args.min_radius_mm, args.max_radius_mm)
                continue

            index = len(rows)
            reldir = os.path.join(frames_dir_name, str(index))
            os.makedirs(os.path.join(out_dir, reldir), exist_ok=True)
            cv2.imwrite(os.path.join(out_dir, reldir, "gelsight.png"), frames[fid])
            rows.append({
                "experiment_reldir": reldir.replace(os.sep, "/"),
                "diameter": args.diameter_mm,
                "cx_px": round(cx, 3),
                "cy_px": round(cy, 3),
                "r_px": round(r_px, 3),
            })
            saved_here += 1

        n_saved += saved_here
        n_skipped += skipped_here
        logger.info("[%s] 共 %d 帧，接触帧 %d，取样 %d，保存 %d，跳过 %d",
                    name, len(frames), len(contact), len(picked), saved_here, skipped_here)

    with open(catalog_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CATALOG_HEADER)
        writer.writeheader()
        writer.writerows(rows)

    skip_rate = (100.0 * n_skipped / n_candidates) if n_candidates else 0.0
    logger.info("提取结束：视频 %d 段，原始帧 %d，参与检测 %d 帧", len(clip_dirs), n_raw_frames, n_candidates)
    logger.info("总帧数 %d，跳过帧数 %d（%.1f%%），catalog 行数 %d",
                n_candidates, n_skipped, skip_rate, len(rows))
    logger.info("背景 %s", background_path)
    logger.info("帧目录 %s", frames_dir)
    logger.info("模型目录 %s", os.path.join(out_dir, "model"))


if __name__ == "__main__":
    main()
