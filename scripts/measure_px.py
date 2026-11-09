"""用尺子核实 mm_per_px：在图上点两个刻度，算实际每像素多少毫米。

用法（在仓库根目录）：
    python scripts/measure_px.py --image ../TactileData/checks/<时间戳>/frame_123.png --length-mm 10

需要有图形界面的终端；运行后会弹出一个窗口，按提示点两个点。
"""

import argparse
import logging
import math
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger("tactile.capture")


def main():
    """读图、让用户点两个点、算并打印 mm_per_px。"""
    parser = argparse.ArgumentParser(description="用尺子核实 mm_per_px")
    parser.add_argument("--image", required=True, help="要量的 PNG 图片")
    parser.add_argument("--length-mm", type=float, required=True,
                        help="两个点之间的真实长度（mm），例如钢直尺上 0 到 10 mm")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    image = cv2.imread(args.image)
    if image is None:
        logger.error("读不了图片：%s", args.image)
        return 1
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]

    if width != 320 or height != 240:
        logger.warning("这张图是 %d×%d，不是处理用的 320×240；"
                       "在裁剪前的原图上量出的 mm_per_px 不能直接填进 meta.yaml", width, height)

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(6.0, width / 60.0), max(4.5, height / 60.0)))
    ax.imshow(rgb, interpolation="nearest")
    ax.set_title("click 0 mm, then {:.1f} mm".format(args.length_mm))
    ax.set_xlabel("pixel x")
    ax.set_ylabel("pixel y")
    fig.tight_layout()
    logger.info("在弹出的窗口里点两个点：先点 0 刻度，再点 %.2f mm 刻度", args.length_mm)

    try:
        points = plt.ginput(2, timeout=0)
    except Exception as error:
        plt.close(fig)
        logger.error("取不到鼠标点击（需要图形界面）：%s", error)
        return 1
    plt.close(fig)

    if len(points) < 2:
        logger.error("只点到了 %d 个点，退出", len(points))
        return 1

    (x1, y1), (x2, y2) = points[0], points[1]
    distance = math.hypot(x2 - x1, y2 - y1)
    if distance <= 0:
        logger.error("两个点重合了，量不出来")
        return 1

    mm_per_px = args.length_mm / distance
    logger.info("点 1：像素 (%.1f, %.1f)", x1, y1)
    logger.info("点 2：像素 (%.1f, %.1f)", x2, y2)
    logger.info("像素距离：%.3f px", distance)
    logger.info("实测 mm_per_px：%.6f（%.2f mm / %.3f px）",
                mm_per_px, args.length_mm, distance)
    return 0


if __name__ == "__main__":
    sys.exit(main())
