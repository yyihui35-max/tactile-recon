"""录制工具的自动检查：裁剪公式、处理尺寸、FFV1 无损、meta 可读、不覆盖旧文件夹。

运行：在 tactile-recon 文件夹里 `python -m pytest tests/test_capture.py -q`
不用接摄像头。
"""

import os
import sys

import cv2
import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tactile.capture.camera import ScanWriter, resize_crop, to_processing_size  # noqa: E402
from tactile.io.scan import read_scan  # noqa: E402


def _random_frames(count, height=240, width=320, seed=0):
    """造几帧随机 BGR 图，用来测无损写入。"""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (height, width, 3), dtype=np.uint8) for _ in range(count)]


def test_resize_crop_matches_gs_sdk_formula():
    """2464×3280 的图裁剪缩放后，和原版公式算出的裁剪范围逐像素相同。"""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (2464, 3280, 3), dtype=np.uint8)

    result = resize_crop(image, 320, 240)
    expected = cv2.resize(image[354 : 2464 - 352, 468 : 3280 - 468], (320, 240))

    assert result.shape == (240, 320, 3)
    np.testing.assert_array_equal(result, expected)


def test_to_processing_size_keeps_320x240():
    """已经是 320×240 的图原样返回，crop 记作 none。"""
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    result, crop = to_processing_size(image, 320, 240)

    assert crop == "none"
    np.testing.assert_array_equal(result, image)


def test_to_processing_size_crops_bigger_image():
    """比 320×240 大的图会走 resize_crop 并给出对应的 crop 名字。"""
    image = np.zeros((2464, 3280, 3), dtype=np.uint8)
    result, crop = to_processing_size(image, 320, 240)

    assert crop == "gs_sdk_resize_crop"
    assert result.shape == (240, 320, 3)


def test_scan_writer_is_lossless_and_readable(tmp_path):
    """写 20 帧随机图，读回来逐像素相同；meta.yaml 能被 read_scan 读懂。"""
    frames = _random_frames(20)
    folder = tmp_path / "scan"

    writer = ScanWriter(str(folder), 320, 240, 25.0)
    writer.save_native(frames[0])
    for frame in frames:
        writer.write(frame)

    # read_scan 只检查标定文件存在，这里用一个空文件冒充
    calibration = tmp_path / "dummy_model.pth"
    calibration.write_bytes(b"dummy")
    meta = {
        "sensor": "GelSight Mini",
        "serial": None,
        "mm_per_px": 0.0634,
        "mm_per_px_verified": False,
        "width": 320,
        "height": 240,
        "native_width": 320,
        "native_height": 240,
        "crop": "none",
        "fps": None,
        "calibration": str(calibration),
        "background_frames": 10,
        "operator": "test",
        "recorded_at": "2026-01-01T00:00:00",
        "code_version": None,
        "notes": "",
        "ground_truth": None,
    }
    summary = writer.close(meta)

    assert summary["n_frames"] == 20
    assert (folder / "first_native.png").is_file()
    assert (folder / "timestamps.csv").is_file()
    assert (folder / "meta.yaml").is_file()

    # 读回来逐帧比较
    cap = cv2.VideoCapture(str(folder / "video.avi"))
    assert cap.isOpened()
    for index, expected in enumerate(frames):
        ok, actual = cap.read()
        assert ok, "第 {} 帧读不出来".format(index)
        np.testing.assert_array_equal(actual, expected)
    ok, _ = cap.read()
    assert not ok, "视频里应该正好 20 帧"
    cap.release()

    # meta 能被 read_scan 读懂
    scan = read_scan(str(folder))
    assert scan.source == "raw"
    assert scan.width == 320 and scan.height == 240
    assert abs(scan.mm_per_px - 0.0634) < 1e-12
    assert scan.fps > 0


def test_scan_writer_refuses_existing_folder(tmp_path):
    """目标文件夹已存在时抛 FileExistsError，不动里面的东西。"""
    folder = tmp_path / "already"
    folder.mkdir()
    marker = folder / "keep.txt"
    marker.write_text("do not touch", encoding="utf-8")

    with pytest.raises(FileExistsError):
        ScanWriter(str(folder), 320, 240, 25.0)

    assert marker.read_text(encoding="utf-8") == "do not touch"
