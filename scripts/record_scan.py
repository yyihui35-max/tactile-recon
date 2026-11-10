"""录一组扫描：摄像头（或用视频文件冒充）→ FFV1 无损视频 + meta + 时间戳。

用法（在仓库根目录）：
    python scripts/record_scan.py --object wrench
    python scripts/record_scan.py --object bodhi --source ../TactileData/reference/.../gelsight.avi \
        --out-dir ../TactileData/checks/replay_bodhi01

没有传感器时用 --source 回放一段视频；此时不丢预热帧，帧率写源视频自己的帧率，
处理尺寸和源视频一样时 crop 写 "none"，出来的视频和原视频逐帧相同。
"""

import argparse
import datetime
import logging
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tactile import pipeline  # noqa: E402
from tactile.capture.camera import (  # noqa: E402
    FileSource,
    ScanWriter,
    open_camera,
    to_processing_size,
)
from tactile.io import project as proj_io  # noqa: E402
from tactile.io.paths import data_root  # noqa: E402

logger = logging.getLogger("tactile.capture")


def parse_size(text):
    """把 "3280x2464" 解析成 (3280, 2464)。"""
    parts = str(text).lower().split("x")
    if len(parts) != 2:
        raise ValueError("分辨率要写成 宽x高，例如 3280x2464，收到：" + str(text))
    return int(parts[0]), int(parts[1])


def next_scan_folder(object_name):
    """在 raw/ 下找今天这个对象还没用过的扫描名：<日期>_<对象><两位序号>。"""
    raw_dir = os.path.join(data_root(), "raw")
    os.makedirs(raw_dir, exist_ok=True)
    date_text = datetime.datetime.now().strftime("%Y%m%d")
    index = 1
    while True:
        name = "{}_{}{:02d}".format(date_text, object_name, index)
        folder = os.path.join(raw_dir, name)
        if not os.path.exists(folder):
            return folder
        index += 1
        if index > 99:
            raise RuntimeError("同一天同一对象已经有 99 个文件夹了，先清理 raw/ 再录")


def draw_status(frame, elapsed_s, frame_count, no_contact_seconds):
    """在预览图左上角叠一行英文状态（红字倒计时 / 绿字扫描中），不改视频里的帧。"""
    shown = cv2.resize(frame, (frame.shape[1] * 2, frame.shape[0] * 2),
                       interpolation=cv2.INTER_NEAREST)
    if elapsed_s < no_contact_seconds:
        text = "DO NOT TOUCH  {:.1f}s".format(no_contact_seconds - elapsed_s)
        color = (0, 0, 255)  # BGR 红
    else:
        text = "SCANNING  {:.1f}s  frame {}".format(elapsed_s, frame_count)
        color = (0, 255, 0)  # BGR 绿
    cv2.putText(shown, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return shown


def count_jitter(timestamps):
    """统计疑似丢帧：相邻两帧间隔超过平均间隔 1.5 倍的次数。

    :return: (次数, 平均间隔秒数)
    """
    if len(timestamps) < 3:
        return 0, 0.0
    intervals = np.diff(np.asarray(timestamps))
    mean_interval = float(np.mean(intervals))
    if mean_interval <= 0:
        return 0, mean_interval
    return int(np.sum(intervals > 1.5 * mean_interval)), mean_interval


def main():
    """解析参数、录一段、写 meta。"""
    config = pipeline.load_config()
    capture_cfg = config["capture"]

    parser = argparse.ArgumentParser(description="录一组 GelSight 扫描")
    parser.add_argument("--object", required=True, help="对象名，例如 wrench；用来生成扫描名")
    parser.add_argument("--index", type=int, default=0, help="摄像头编号（默认 0）")
    parser.add_argument("--native", default="{}x{}".format(
        capture_cfg["default_native"][0], capture_cfg["default_native"][1]),
        help="请求的原始分辨率，例如 3280x2464")
    parser.add_argument("--source", default=None, help="用视频文件冒充摄像头（测试用）")
    parser.add_argument("--out-dir", default=None,
                        help="指定输出文件夹（测试用）；不给就写到 raw/<日期>_<对象><序号>/")
    parser.add_argument("--operator", default="手持", help="手持 / 机械臂")
    parser.add_argument("--notes", default="", help="备注，写进 meta.yaml")
    parser.add_argument("--serial", default=None, help="传感器序列号，未知不填")
    parser.add_argument("--mm-per-px", type=float, default=float(capture_cfg["mm_per_px"]),
                        help="每像素多少毫米（默认取配置）")
    parser.add_argument("--verified", action="store_true",
                        help="用尺子核实过 mm_per_px 时加上，meta 里写 true")
    parser.add_argument("--max-seconds", type=float, default=600.0, help="最长录多少秒")
    parser.add_argument("--no-preview", action="store_true",
                        help="不显示预览窗口（没有图形界面时用）")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    width = int(capture_cfg["width"])
    height = int(capture_cfg["height"])
    no_contact_seconds = float(capture_cfg["no_contact_seconds"])

    if args.out_dir is not None:
        out_dir = os.path.abspath(args.out_dir)
    else:
        out_dir = next_scan_folder(args.object)

    source = None
    writer = None
    try:
        # 1. 打开视频源
        if args.source is not None:
            source = FileSource(args.source)
            native_w, native_h = source.width, source.height
            fps_hint = source.fps if source.fps > 0 else 25.0
            meta_fps = fps_hint  # 回放时写源视频自己的帧率，不按时间戳算
            logger.info("回放模式：%s（%d×%d，%.1f fps）",
                        source.path, native_w, native_h, fps_hint)
        else:
            native_size = parse_size(args.native)
            source = open_camera(args.index, native_size)
            native_w = int(source.get(cv2.CAP_PROP_FRAME_WIDTH)) or native_size[0]
            native_h = int(source.get(cv2.CAP_PROP_FRAME_HEIGHT)) or native_size[1]
            fps_hint = 25.0
            meta_fps = None
            logger.info("摄像头 %d：请求 %d×%d，实际 %d×%d",
                        args.index, native_size[0], native_size[1], native_w, native_h)
            warmup = int(capture_cfg["warmup_frames"])
            logger.info("先丢掉 %d 帧预热", warmup)
            for _ in range(warmup):
                ok, _frame = source.read()
                if not ok:
                    logger.warning("预热时读不到画面，可能权限没给够")
                    break

        # 2. 读第一帧，建文件夹、存原始图、开始写视频
        ok, first_raw = source.read()
        if not ok or first_raw is None:
            raise RuntimeError("读不到第一帧，检查摄像头权限或视频文件")

        first_processed, crop_name = to_processing_size(first_raw, width, height)
        writer = ScanWriter(out_dir, width, height, fps_hint)
        writer.save_native(first_raw)
        writer.write(first_processed)
        frame_count = 1

        meta = {
            "sensor": "GelSight Mini",
            "serial": args.serial,
            "mm_per_px": float(args.mm_per_px),
            "mm_per_px_verified": bool(args.verified),
            "width": width,
            "height": height,
            "native_width": native_w,
            "native_height": native_h,
            "crop": crop_name,
            "fps": meta_fps,
            "calibration": capture_cfg["calibration"],
            "background_frames": int(config["sensor"]["background_frames"]),
            "operator": args.operator,
            "recorded_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            "code_version": proj_io.git_short_hash(),
            "notes": args.notes,
            "ground_truth": None,
        }

        # 3. 逐帧录，预览只叠加状态文字，不写进视频
        logger.info("开始录制到 %s", out_dir)
        show_preview = not args.no_preview
        window_name = "record_scan (q to stop)"
        start = time.perf_counter()

        try:
            while True:
                ok, raw = source.read()
                if not ok or raw is None:
                    logger.info("视频源读完，停止")
                    break

                processed, this_crop = to_processing_size(raw, width, height)
                if this_crop != crop_name:
                    logger.warning("裁剪方式从 %s 变成 %s", crop_name, this_crop)
                    crop_name = this_crop

                writer.write(processed)
                frame_count += 1
                elapsed = time.perf_counter() - start

                if show_preview:
                    try:
                        cv2.imshow(window_name, draw_status(processed, elapsed, frame_count,
                                                            no_contact_seconds))
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord("q"):
                            logger.info("按下 q，停止")
                            break
                    except Exception as error:  # 没有图形界面时会在这里报错
                        logger.warning("打不开预览窗口，改为无预览录制：%s", error)
                        show_preview = False

                if elapsed >= args.max_seconds:
                    logger.info("到 --max-seconds=%.1f 秒，停止", args.max_seconds)
                    break

        except KeyboardInterrupt:
            logger.info("收到 Ctrl+C，停止")

        if show_preview:
            cv2.destroyAllWindows()

        # 4. 收尾：写时间戳和 meta，算丢帧情况
        jitter_count, mean_interval = count_jitter(writer.timestamps)
        summary = writer.close(meta)
        writer = None

        logger.info("保存路径：%s", out_dir)
        logger.info("帧数：%d，时长：%.2f 秒，实测 fps：%.2f，写进 meta 的 fps：%s",
                    summary["n_frames"], summary["duration_s"],
                    summary["measured_fps"], meta["fps"])
        logger.info("相邻帧平均间隔：%.1f ms；间隔超过平均 1.5 倍的次数：%d",
                    mean_interval * 1000.0, jitter_count)
        return 0
    except (FileExistsError, FileNotFoundError) as error:
        # 这两类是用户输入问题，打一行清楚的错误，不甩 traceback
        logger.error("%s", error)
        return 1
    finally:
        if writer is not None:
            # 出错时尽量把视频文件关掉，但保留已录的内容，不删 raw
            try:
                writer.writer.release()
            except Exception:
                pass
        if source is not None:
            source.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
