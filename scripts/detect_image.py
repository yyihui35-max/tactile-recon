"""用 configs/models.yaml 里的模型检测一张图，把画好框的结果存到 checks/<时间>/。

用法（在仓库根目录）：
    python scripts/detect_image.py --model neu_det_yolo26n --image <图片>

全程只通过 tactile.inference 的接口，不直接 import ultralytics。
"""

import argparse
import datetime
import logging
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tactile.inference.base import Sample  # noqa: E402
from tactile.inference.registry import create_model  # noqa: E402
from tactile.io.paths import data_root  # noqa: E402

logger = logging.getLogger("tactile.inference")

# 固定一组 BGR 颜色，按类别名循环用
COLORS = [
    (0, 0, 255),
    (0, 165, 255),
    (0, 255, 0),
    (255, 0, 0),
    (255, 0, 255),
    (0, 255, 255),
]


def make_check_dir():
    """在 checks/ 下新建带时间戳的文件夹。"""
    base = os.path.join(data_root(), "checks", datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
    folder = base
    index = 1
    while os.path.exists(folder):
        folder = "{}_{:02d}".format(base, index)
        index += 1
    os.makedirs(folder)
    return folder


def draw_result(image, result):
    """在原图上画框和类别/置信度，返回新图（不改原图）。"""
    drawn = image.copy()
    for index, box in enumerate(result.boxes):
        x1, y1, x2, y2 = [int(round(value)) for value in box.xyxy]
        color = COLORS[index % len(COLORS)]
        cv2.rectangle(drawn, (x1, y1), (x2, y2), color, 2)
        text = "{} {:.2f}".format(box.label, box.confidence)
        cv2.putText(drawn, text, (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return drawn


def main():
    """读图、推理、画框、存图。"""
    parser = argparse.ArgumentParser(description="用统一接口检测一张图")
    parser.add_argument("--model", default="neu_det_yolo26n", help="configs/models.yaml 里的模型名")
    parser.add_argument("--image", required=True, help="要检测的图片")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    image_path = os.path.abspath(os.path.expanduser(args.image))
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError("读不了图片：" + image_path)

    model = create_model(args.model)
    model.load()
    logger.info("输入图片：%s（%d×%d）", image_path, image.shape[1], image.shape[0])

    sample = Sample(
        frames=[image],
        forces_N=None,
        sample_id=os.path.basename(image_path),
        frame_index=0,
    )
    start = time.perf_counter()
    result = model.predict(sample)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    for box in result.boxes:
        logger.info("  框：%-16s 置信度 %.4f  xyxy=(%.1f, %.1f, %.1f, %.1f)",
                    box.label, box.confidence, *box.xyxy)
    logger.info("共 %d 个框，单张耗时 %.1f ms", len(result.boxes), elapsed_ms)

    check_dir = make_check_dir()
    stem = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(check_dir, "detect_{}.png".format(stem))
    if not cv2.imwrite(out_path, draw_result(image, result)):
        raise IOError("写不了 " + out_path)
    logger.info("画框图：%s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
