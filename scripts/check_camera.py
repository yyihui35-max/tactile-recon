"""到货当天检查摄像头：列出编号、试分辨率、看亮度漂移。

用法（在仓库根目录）：
    python scripts/check_camera.py list
    python scripts/check_camera.py sizes --index 1
    python scripts/check_camera.py drift --index 1 --seconds 60 --native 3280x2464

每次运行都会新建 数据根目录/checks/<YYYYMMDD_HHMMSS>/，里面写 report.txt（终端日志原文）
和截图。没有摄像头也能跑 list，只是每个编号都打不开。
"""

import argparse
import datetime
import logging
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tactile.capture.camera import open_camera, to_processing_size  # noqa: E402
from tactile.io.paths import REPO_ROOT, data_root  # noqa: E402

logger = logging.getLogger("tactile.capture")


def load_config():
    """读 configs/default.yaml。"""
    path = os.path.join(REPO_ROOT, "configs", "default.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_check_dir():
    """在 checks/ 下新建一个带时间戳的文件夹；同一秒已经存在就加 _01、_02。"""
    base = os.path.join(data_root(), "checks", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder = base
    index = 1
    while os.path.exists(folder):
        folder = "{}_{:02d}".format(base, index)
        index += 1
    os.makedirs(folder)
    return folder


def setup_logging(report_path):
    """日志同时打到终端和 report.txt，内容一样。"""
    logger.setLevel(logging.INFO)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    file_handler = logging.FileHandler(report_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False


def parse_size(text):
    """把 "3280x2464" 解析成 (3280, 2464)。"""
    parts = str(text).lower().split("x")
    if len(parts) != 2:
        raise ValueError("分辨率要写成 宽x高，例如 3280x2464，收到：" + str(text))
    return int(parts[0]), int(parts[1])


def cmd_list(args, config, check_dir):
    """列出系统里的摄像头和 OpenCV 能打开的编号。"""
    logger.info("=== list：列出摄像头 ===")
    try:
        result = subprocess.run(
            ["system_profiler", "SPCameraDataType"],
            capture_output=True, text=True, timeout=60,
        )
        logger.info("system_profiler SPCameraDataType：")
        for line in (result.stdout or "").strip().splitlines():
            logger.info("  %s", line)
        if result.stderr.strip():
            logger.info("system_profiler 的 stderr：%s", result.stderr.strip())
    except Exception as error:
        logger.warning("运行 system_profiler 失败：%s", error)

    logger.info("依次试 OpenCV 编号 0–5（Mac 上只能按编号找）：")
    for index in range(6):
        cap = None
        try:
            cap = open_camera(index)
            ok, frame = cap.read()
            if not ok or frame is None:
                logger.warning("编号 %d：能打开，但读不到画面", index)
                continue
            path = os.path.join(check_dir, "cam{}.png".format(index))
            if not cv2.imwrite(path, frame):
                logger.warning("编号 %d：画面 %d×%d，但截图写不进去",
                               index, frame.shape[1], frame.shape[0])
            else:
                logger.info("编号 %d：画面 %d×%d，已存 %s",
                            index, frame.shape[1], frame.shape[0], os.path.basename(path))
        except Exception as error:
            logger.warning("编号 %d：%s", index, error)
        finally:
            if cap is not None:
                cap.release()


def cmd_sizes(args, config, check_dir):
    """逐个试候选分辨率，测帧率，给出建议。"""
    logger.info("=== sizes：试分辨率，摄像头编号 %d ===", args.index)
    candidates = config["capture"]["candidate_native_sizes"]
    results = []

    for size in candidates:
        request_w, request_h = int(size[0]), int(size[1])
        cap = None
        try:
            cap = open_camera(args.index, (request_w, request_h))
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            first = None
            count = 0
            start = time.perf_counter()
            for _ in range(100):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if first is None:
                    first = frame
                count += 1
            elapsed = time.perf_counter() - start

            if count < 2 or first is None:
                logger.warning("请求 %d×%d：只读到 %d 帧，跳过",
                               request_w, request_h, count)
                continue

            fps = (count - 1) / elapsed if elapsed > 0 else 0.0
            native_path = os.path.join(
                check_dir, "size_{}x{}_native.png".format(request_w, request_h))
            cv2.imwrite(native_path, first)

            processed, crop = to_processing_size(first, 320, 240)
            processed_path = os.path.join(
                check_dir, "size_{}x{}_320x240.png".format(request_w, request_h))
            cv2.imwrite(processed_path, processed)

            logger.info(
                "请求 %d×%d → 实际 %d×%d，%d 帧用时 %.2f 秒，实测 %.1f fps，裁剪方式 %s",
                request_w, request_h, actual_w, actual_h, count, elapsed, fps, crop)
            logger.info("  原图 %s，处理尺寸图 %s",
                        os.path.basename(native_path), os.path.basename(processed_path))
            results.append((request_w, request_h, actual_w, actual_h, fps))
        except Exception as error:
            logger.warning("请求 %d×%d 失败：%s", request_w, request_h, error)
        finally:
            if cap is not None:
                cap.release()

    if not results:
        raise RuntimeError("一个分辨率都没试成：检查摄像头编号、权限和连接")

    good = [item for item in results if item[4] >= 20.0]
    if not good:
        logger.warning("没有实测 ≥ 20 fps 的分辨率，先检查权限和传感器连接")
    else:
        best = max(good, key=lambda item: item[2] * item[3])
        logger.info("建议：用实际分辨率 %d×%d（实测 %.1f fps，候选里达到 20 fps 的最大分辨率）",
                    best[2], best[3], best[4])


def cmd_drift(args, config, check_dir):
    """传感器静止，每秒记一次裁剪后图像 B、G、R 三个通道的平均值。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logger.info("=== drift：亮度漂移，摄像头编号 %d，%d 秒 ===", args.index, args.seconds)
    logger.info("请保持传感器静止、不接触任何东西")

    native = parse_size(args.native)
    cap = open_camera(args.index, native)
    rows = []
    bucket = []
    start = time.perf_counter()
    next_tick = 1.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                logger.warning("读不到画面，提前结束")
                break
            processed, _ = to_processing_size(frame, 320, 240)
            bucket.append(processed.astype(np.float64))

            now = time.perf_counter() - start
            if now >= next_tick:
                mean = np.mean(np.stack(bucket), axis=0).mean(axis=(0, 1))
                rows.append((now, float(mean[0]), float(mean[1]), float(mean[2])))
                logger.info("t=%.1f s：B=%.2f G=%.2f R=%.2f", now, mean[0], mean[1], mean[2])
                bucket = []
                next_tick = now + 1.0

            if now >= args.seconds:
                break
    finally:
        cap.release()

    if not rows:
        raise RuntimeError("一秒都没采到，检查摄像头")

    csv_path = os.path.join(check_dir, "drift.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("t_s,b,g,r\n")
        for t_s, b, g, r in rows:
            f.write("{:.3f},{:.3f},{:.3f},{:.3f}\n".format(t_s, b, g, r))
    logger.info("数据：%s", csv_path)

    times = np.array([row[0] for row in rows])
    colors = [("b", "B", 1), ("g", "G", 2), ("r", "R", 3)]
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    for color, label, column in colors:
        values = np.array([row[column] for row in rows])
        ax.plot(times, values, color=color, label=label)
        spread = float(values.max() - values.min())
        logger.info("%s 通道：最大 %.2f，最小 %.2f，差值 %.2f",
                    label, values.max(), values.min(), spread)
        if spread > float(config["capture"]["drift_warn_gray"]):
            logger.warning("%s 通道变化 %.2f，超过 %.1f：亮度在漂，背景会不准",
                           label, spread, float(config["capture"]["drift_warn_gray"]))
    ax.set_xlabel("t (s)")
    ax.set_ylabel("mean gray (0-255)")
    ax.set_title("camera drift")
    ax.legend()
    fig.tight_layout()
    png_path = os.path.join(check_dir, "drift.png")
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
    logger.info("曲线：%s", png_path)


def main():
    """解析子命令、建 checks 文件夹、配置日志、执行。"""
    parser = argparse.ArgumentParser(description="GelSight 摄像头到货检查")
    subparsers = parser.add_subparsers(dest="command", required=True)

    parser_list = subparsers.add_parser("list", help="列出摄像头和 OpenCV 能打开的编号")
    parser_list.set_defaults(func=cmd_list)

    parser_sizes = subparsers.add_parser("sizes", help="试各个候选分辨率并测帧率")
    parser_sizes.add_argument("--index", type=int, default=0, help="摄像头编号")
    parser_sizes.set_defaults(func=cmd_sizes)

    parser_drift = subparsers.add_parser("drift", help="测亮度漂移")
    parser_drift.add_argument("--index", type=int, default=0, help="摄像头编号")
    parser_drift.add_argument("--seconds", type=int, default=60, help="测多少秒")
    parser_drift.add_argument("--native", default="3280x2464", help="原始分辨率，例如 3280x2464")
    parser_drift.set_defaults(func=cmd_drift)

    args = parser.parse_args()
    config = load_config()

    check_dir = make_check_dir()
    setup_logging(os.path.join(check_dir, "report.txt"))
    logger.info("检查文件夹：%s", check_dir)
    logger.info("命令：%s", " ".join(sys.argv))

    try:
        args.func(args, config, check_dir)
        return 0
    except Exception as error:
        logger.error("失败：%s", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
