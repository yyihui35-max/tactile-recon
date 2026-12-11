"""Ultralytics YOLO 模型的薄包装：把 YOLO 的检测结果翻译成统一的 Box/Result。

这个文件只在 load() 里 import ultralytics，所以没装 ultralytics 或没有权重时，
其他模块仍然可以 import 本文件、跑单元测试。
"""

import logging
import os

from tactile.inference.base import Box, Result, TactileModel
from tactile.io.paths import resolve_in_data_root

logger = logging.getLogger("tactile.inference")


class YoloModel(TactileModel):
    """用 Ultralytics YOLO 做目标检测。

    :param name: 模型名（和 configs/models.yaml 里的键一致）。
    :param weights: 权重路径，相对数据根目录（也可以给绝对路径）。
    :param conf: 置信度阈值。
    :param imgsz: 推理时的图像边长（YOLO 会自己缩放）。
    :param device: "mps" / "cpu" / "cuda"。
    """

    def __init__(self, name, weights, conf=0.25, imgsz=320, device="mps"):
        """只记参数，不加载权重。"""
        self.name = name
        self.weights = weights
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.device = device
        self.n_frames = 1
        self.needs_force = False
        self.model = None

    def load(self):
        """import ultralytics 并加载权重；权重不存在时给出清楚的错误。"""
        weight_path = resolve_in_data_root(self.weights)
        if not os.path.isfile(weight_path):
            repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            fallback = os.path.join(repo_root, "weights", self.name, os.path.basename(self.weights))
            if os.path.isfile(fallback):
                weight_path = fallback
        if not os.path.isfile(weight_path):
            raise FileNotFoundError(
                "找不到权重 {}。先运行 scripts/train_detector.py 训练，"
                "或把 best.pt 放到这里。".format(weight_path)
            )

        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise ImportError(
                "没有装 ultralytics。按任务卡 07 第 0 步 pip install \"ultralytics==8.4.208\"。"
            ) from error

        logger.info("加载 YOLO 权重：%s（device=%s，imgsz=%d，conf=%.2f）",
                    weight_path, self.device, self.imgsz, self.conf)
        self.model = YOLO(weight_path)
        return self

    def predict(self, sample):
        """对 sample 的最后一帧做检测，返回填好 boxes 的 Result。"""
        if not sample.frames:
            raise ValueError("Sample.frames 是空的，没法推理")
        if self.model is None:
            self.load()

        frame = sample.frames[-1]
        predictions = self.model.predict(
            source=frame,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        boxes = []
        for prediction in predictions:
            names = prediction.names
            for box in prediction.boxes:
                xyxy = tuple(float(value) for value in box.xyxy[0].tolist())
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                boxes.append(
                    Box(xyxy=xyxy, label=names[class_id], confidence=confidence)
                )

        logger.info("模型 %s 检测到 %d 个框", self.name, len(boxes))
        return Result(boxes=boxes)
