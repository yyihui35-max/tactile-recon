"""检测模型接口的测试：不需要权重，也不需要 ultralytics。"""

import importlib
import sys

import numpy as np
import pytest
import yaml

from scripts.prepare_neu_det import voc_box_to_yolo
from tactile.inference.base import Box, Result, Sample, TactileModel
from tactile.inference.registry import create_model, list_models


def test_result_defaults_are_independent():
    """Result 的默认 boxes 是空列表，而且两个实例不共用同一个列表。"""
    first = Result()
    second = Result()

    assert first.boxes == []
    assert first.label is None
    assert first.confidence is None
    assert first.value is None
    assert first.value_unit is None
    assert first.mask is None

    first.boxes.append(Box(xyxy=(0.0, 1.0, 2.0, 3.0), label="scratches", confidence=0.9))
    assert second.boxes == []


def test_interface_carries_force_model():
    """接口能承载一个多帧、需要力的假模型（n_frames=3，返回 value=1.5）。"""

    class ForceModel(TactileModel):
        name = "fake_force"
        n_frames = 3
        needs_force = True

        def load(self):
            self.loaded = True
            return self

        def predict(self, sample):
            assert len(sample.frames) == 3
            assert sample.forces_N == [0.1, 0.2, 0.3]
            assert sample.sample_id == "s1"
            assert sample.frame_index == 7
            return Result(value=1.5, value_unit="N")

    model = ForceModel()
    model.load()
    sample = Sample(
        frames=[np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(3)],
        forces_N=[0.1, 0.2, 0.3],
        sample_id="s1",
        frame_index=7,
    )
    result = model.predict(sample)

    assert model.n_frames == 3
    assert model.needs_force is True
    assert result.value == 1.5
    assert result.value_unit == "N"


def test_create_model_from_temp_config(tmp_path):
    """用临时 yaml 和一个临时模块里的假模型测 create_model。"""
    module_path = tmp_path / "fake_models_task07.py"
    module_path.write_text(
        "from tactile.inference.base import TactileModel\n"
        "\n"
        "class FakeModel(TactileModel):\n"
        "    def __init__(self, name, answer=0):\n"
        "        self.name = name\n"
        "        self.answer = answer\n"
        "\n"
        "    def load(self):\n"
        "        return self\n"
        "\n"
        "    def predict(self, sample):\n"
        "        return None\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "models.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {"fake": {"class": "fake_models_task07.FakeModel", "answer": 42}},
            f,
            sort_keys=False,
        )

    sys.path.insert(0, str(tmp_path))
    importlib.invalidate_caches()
    try:
        assert list_models(str(config_path)) == ["fake"]
        model = create_model("fake", config_path=str(config_path))
        assert model.name == "fake"
        assert model.answer == 42
    finally:
        sys.path.remove(str(tmp_path))


def test_voc_box_to_yolo():
    """手算一个 VOC 框的 YOLO 坐标，再测一个超出图像边界、需要裁的框。"""
    center_x, center_y, width, height = voc_box_to_yolo(10, 20, 50, 80, 100, 200)
    assert center_x == pytest.approx(0.30)
    assert center_y == pytest.approx(0.25)
    assert width == pytest.approx(0.40)
    assert height == pytest.approx(0.30)

    # x 左边越界、y 下边越界，先裁到 [0, width] / [0, height] 再算
    center_x, center_y, width, height = voc_box_to_yolo(-10, 20, 50, 280, 100, 200)
    assert center_x == pytest.approx(0.25)
    assert center_y == pytest.approx(0.55)
    assert width == pytest.approx(0.50)
    assert height == pytest.approx(0.90)

    with pytest.raises(ValueError):
        voc_box_to_yolo(30, 30, 20, 20, 100, 200)
