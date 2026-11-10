"""前端引擎回放、记录和慢推理隔离测试。"""

import json
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from app.engine import Engine, display_image
from tactile.inference.base import Box, Result, TactileModel


class FakeModel(TactileModel):
    """用颜色编码帧号的测试模型。"""

    def __init__(self, name="fake", weights=None, conf=0.25, imgsz=320, device="cpu"):
        self.name = name
        self.weights = weights
        self.conf = conf
        self.needs_force = False
        self.n_frames = 1
        self.sleep_s = 0.0

    def load(self):
        return self

    def predict(self, sample):
        if self.sleep_s:
            time.sleep(self.sleep_s)
        return Result(boxes=[Box((2, 3, 16, 18), "defect", 0.9)])


class ForceModel(FakeModel):
    """代表必须有法向力输入的模型。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.needs_force = True


def create_test_video(path, frame_count=10, fps=20):
    """现场生成 10 帧小视频供回放测试。"""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    assert writer.isOpened()
    for index in range(frame_count):
        frame = np.full((48, 64, 3), index * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    assert predicate(), "等待引擎状态超时"


def patch_registry(monkeypatch, model):
    monkeypatch.setattr("app.engine.create_model", lambda _name: model)


def test_video_replay_records_detection_rows_and_finishes(tmp_path, monkeypatch):
    """视频回放自然结束，检测 JSONL 的行数等于引擎记录的检测帧数。"""
    video = tmp_path / "bodhi_style.avi"
    create_test_video(video)
    patch_registry(monkeypatch, FakeModel())
    monkeypatch.setattr("app.engine.data_root", lambda: str(tmp_path / "data"))
    engine = Engine()
    engine.connect("回放", str(video), "S01", "fake", 0.25)
    engine.start_recording()
    wait_for(lambda: engine.snapshot()["status"] == "回放结束")
    engine.stop_recording()
    state = engine.snapshot()
    assert state["captured_frames"] == 10
    rows = (tmp_path / "data" / "projects").glob("*/detect/detections.jsonl")
    rows = list(rows)
    assert len(rows) == 1
    lines = [json.loads(line) for line in rows[0].read_text(encoding="utf-8").splitlines()]
    assert len(lines) == state["recorded_frames"]
    assert lines
    assert all("inference_ms" in row and "boxes" in row for row in lines)
    archive = Path(engine.export_zip())
    assert archive.is_relative_to(Path(tempfile.gettempdir()))
    with zipfile.ZipFile(archive) as exported:
        assert "detect/detections.jsonl" in exported.namelist()
        exported_lines = exported.read("detect/detections.jsonl").decode("utf-8").splitlines()
        assert len(exported_lines) == state["recorded_frames"]
    engine.disconnect()


def test_slow_model_does_not_slow_capture(tmp_path, monkeypatch):
    """慢推理可以跳帧，但采集线程仍能读完整段视频。"""
    video = tmp_path / "slow.avi"
    create_test_video(video, frame_count=10, fps=30)
    model = FakeModel()
    model.sleep_s = 0.12
    patch_registry(monkeypatch, model)
    engine = Engine()
    started = time.monotonic()
    engine.connect("回放", str(video), "", "fake", 0.25)
    wait_for(lambda: engine.snapshot()["status"] == "回放结束")
    capture_elapsed = time.monotonic() - started
    assert engine.snapshot()["captured_frames"] == 10
    assert capture_elapsed < 1.2
    engine.disconnect()


def test_needs_force_shows_warning_without_crashing(tmp_path, monkeypatch):
    """没有力数据时提示模型需求，采集和页面快照仍正常。"""
    video = tmp_path / "force.avi"
    create_test_video(video, frame_count=2, fps=10)
    patch_registry(monkeypatch, ForceModel())
    engine = Engine()
    engine.connect("回放", str(video), "", "force", 0.25)
    wait_for(lambda: bool(engine.snapshot()["warning"]) or engine.snapshot()["status"] == "回放结束")
    state = engine.snapshot()
    assert state["warning"] == "该模型需要力数据"
    assert state["error"] == ""
    engine.disconnect()


def test_display_image_converts_bgr_to_rgb():
    """页面显示的纯蓝 BGR 像素应变成 RGB 的纯蓝。"""
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[:, :] = (255, 0, 0)
    shown = display_image(image)
    assert tuple(shown[0, 0]) == (0, 0, 255)


def test_live_capture_records_native_meta_and_matching_frame_number(tmp_path, monkeypatch):
    """实时输入按原始尺寸采集，保存处理尺寸视频和合规 meta，首帧号为 0。"""
    class FakeCapture:
        def __init__(self):
            self.opened = True
            self.released = False
            self.frame_count = 0

        def isOpened(self):
            return self.opened

        def set(self, _prop, _value):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 640
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 480
            return 0

        def read(self):
            time.sleep(0.02)
            self.frame_count += 1
            image = np.zeros((480, 640, 3), dtype=np.uint8)
            image[:, :, 0] = self.frame_count % 255
            return True, image

        def release(self):
            self.released = True
            self.opened = False

    fake_capture = FakeCapture()
    real_video_capture = cv2.VideoCapture
    camera_requests = []
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: (camera_requests.append(args), fake_capture)[1])
    patch_registry(monkeypatch, FakeModel())
    root = tmp_path / "TactileData"
    monkeypatch.setattr("app.engine.data_root", lambda: str(root))
    monkeypatch.setattr("tactile.io.paths.data_root", lambda: str(root))

    engine = Engine()
    engine.connect("实时", "", "", "fake", 0.25, camera_index=3)
    assert camera_requests[0][0] == 3
    engine.start_recording()
    wait_for(lambda: engine.snapshot()["recorded_frames"] >= 2)
    engine.stop_recording()
    state = engine.snapshot()

    raw_folders = list((root / "raw").glob("*_live01"))
    assert len(raw_folders) == 1
    raw_dir = raw_folders[0]
    cap = real_video_capture(str(raw_dir / "video.avi"))
    assert cap.isOpened()
    ok, recorded_frame = cap.read()
    cap.release()
    assert ok
    assert recorded_frame.shape[:2] == (240, 320)

    meta = yaml.safe_load((raw_dir / "meta.yaml").read_text(encoding="utf-8"))
    assert meta["native_width"] == 640
    assert meta["native_height"] == 480
    assert meta["fps"] > 0
    assert meta["mm_per_px"] == pytest.approx(0.0634)
    assert meta["calibration"]
    assert meta["ground_truth"] is None

    detection_file = next((root / "projects").glob("*/detect/detections.jsonl"))
    first_row = json.loads(detection_file.read_text(encoding="utf-8").splitlines()[0])
    assert first_row["frame_index"] == 0
    project_yaml = yaml.safe_load((detection_file.parents[1] / "project.yaml").read_text(encoding="utf-8"))
    assert project_yaml["raw"] == str(Path("raw") / raw_dir.name)
    assert state["recorded_frames"] >= 2
    assert (raw_dir / "first_native.png").is_file()
    engine.disconnect()
