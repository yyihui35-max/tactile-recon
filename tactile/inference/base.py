"""检测模型的统一接口：网页前端只认这里的 Sample、Box、Result 和 TactileModel。

所有模型（YOLO、分割、力估计……）都实现同一个 TactileModel 接口，
前端不需要知道后面用的是哪个库。
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Sample:
    """送给模型的一次输入。"""

    frames: list[np.ndarray]        # BGR 图，张数等于 model.n_frames
    forces_N: list[float] | None    # 每帧的法向力，没有时是 None
    sample_id: str | None
    frame_index: int


@dataclass
class Box:
    """一个检测框（像素坐标，xyxy）。"""

    xyxy: tuple[float, float, float, float]
    label: str
    confidence: float


@dataclass
class Result:
    """模型输出：检测框，或者一个标量值（力、深度……），或者一张掩码。"""

    boxes: list[Box] = field(default_factory=list)
    label: str | None = None
    confidence: float | None = None
    value: float | None = None
    value_unit: str | None = None
    mask: np.ndarray | None = None


class TactileModel:
    """所有检测模型的基类。子类要实现 load() 和 predict()。"""

    name = "base"
    n_frames = 1
    needs_force = False

    def load(self):
        """加载权重。子类必须实现。"""
        raise NotImplementedError

    def predict(self, sample):
        """对一次输入做推理，返回 Result。子类必须实现。"""
        raise NotImplementedError
