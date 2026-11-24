"""工作台动态结果、尺度和回放结束后调阈值的回归检查。"""

import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from app import main as ui
from app.engine import Engine, draw_result
from tactile.inference.base import Box, Result, TactileModel


class ThresholdModel(TactileModel):
    name = "threshold"
    n_frames = 1
    needs_force = False
    conf = .25

    def load(self):
        return self

    def predict(self, sample):
        return Result(boxes=[Box((10, 10, 30, 30), "scratch", .8)] if self.conf < .8 else [])


def wait_for(predicate):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.02)
    assert predicate()


def source_video(folder):
    folder.mkdir()
    writer = cv2.VideoWriter(str(folder / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 20, (64, 48))
    assert writer.isOpened()
    for index in range(10):
        writer.write(np.full((48, 64, 3), index * 10, dtype=np.uint8))
    writer.release()
    (folder / "meta.yaml").write_text(yaml.safe_dump({"mm_per_px": .1, "mm_per_px_verified": True,
                                                    "width": 64, "height": 48}))


def test_results_use_highest_confidence_and_calibrated_coordinates():
    result = Result(boxes=[Box((0, 0, 10, 10), "low", .4), Box((10, 20, 30, 40), "<scratch>", .92)])
    panel = ui.result_panel({"result": result, "mm_per_px": .1, "scale_verified": True})
    assert '&lt;scratch&gt;' in panel and '<scratch>' not in panel
    assert '2.0, 3.0' in panel and '2.0 × 2.0' in panel
    assert 'width:92.0%' in panel and '位置 mm' in panel
    assert '像素坐标' not in panel
    pixels = ui.result_panel({"result": result})
    assert '位置 px' in pixels and '物理标定' in pixels


@pytest.mark.parametrize('result,text', [(None, '等待检测'), (Result(), '未检出目标'),
                                        (Result(label='apple', confidence=.85), 'apple'),
                                        (Result(value=2.3, value_unit='MPa'), 'MPa')])
def test_all_result_types_render(result, text):
    assert text in ui.result_panel({"result": result})


def test_replay_choices_are_directly_openable(tmp_path):
    scan = tmp_path / 'raw' / 'scan'
    scan.mkdir(parents=True)
    (scan / 'video.avi').touch()
    nested = tmp_path / 'reference' / 'dataset' / 'object'
    nested.mkdir(parents=True)
    (nested / 'gelsight.avi').touch()
    (tmp_path / 'raw' / 'empty').mkdir()
    choices = dict(ui.replay_choices(tmp_path))
    assert choices == {'raw/scan': str(scan), 'reference/dataset/object': str(nested)}


def test_buttons_follow_recording_state():
    idle = ui.values({})
    assert not idle[ui.start]['interactive'] and not idle[ui.export]['interactive']
    connected = ui.values({'connected': True, 'source_active': True})
    assert connected[ui.start]['interactive']
    recording = ui.values({'connected': True, 'recording': True, 'source_active': True, 'recorded_frames': 2})
    assert recording[ui.stop]['interactive'] and not recording[ui.source_kind]['interactive']
    assert not recording[ui.start]['interactive'] and not recording[ui.export]['interactive']
    stopped = ui.values({'connected': True, 'source_active': True, 'recorded_frames': 2})
    assert stopped[ui.export]['interactive'] and stopped[ui.start]['interactive']
    ended = ui.values({'connected': True, 'source_active': False, 'recorded_frames': 2})
    assert not ended[ui.start]['interactive'] and ended[ui.export]['interactive']


def test_preview_scale_and_boxes_do_not_modify_source():
    source = np.zeros((120, 160, 3), dtype=np.uint8)
    result = Result(boxes=[Box((20, 30, 100, 80), 'defect', .9)])
    annotated = draw_result(source, result)
    assert not source.any()
    assert tuple(annotated[60, 20]) == (87, 119, 217)
    shown = ui.preview_image(source, {'mm_per_px': .1, 'image_size': (160, 120)})
    assert shown.any() and not source.any()


def test_threshold_updates_last_frame_without_duplicate_recording(tmp_path, monkeypatch):
    folder = tmp_path / 'scan'
    source_video(folder)
    monkeypatch.setattr('app.engine.create_model', lambda name: ThresholdModel())
    monkeypatch.setattr('app.engine.data_root', lambda: str(tmp_path / 'data'))
    engine = Engine()
    try:
        state = engine.connect('回放', str(folder), 'UI13', 'threshold', .25, contact_index=2, notes='回归测试')
        assert state['connected']
        engine.start_recording()
        wait_for(lambda: engine.snapshot()['status'] == '回放结束')
        wait_for(lambda: engine.snapshot()['frame_index'] == 9)
        state = engine.stop_recording()
        assert state['mm_per_px'] == pytest.approx(.1) and state['scale_verified']
        assert state['result'].boxes and not state['source_active']
        recorded = state['recorded_frames']
        stopped_duration = state['record_duration_s']
        engine.set_confidence(.95)
        wait_for(lambda: not engine.snapshot()['result'].boxes)
        assert engine.snapshot()['recorded_frames'] == recorded
        assert engine.snapshot()['record_duration_s'] == stopped_duration
        run = yaml.safe_load((Path(state['project_dir']) / 'detect/run.yaml').read_text())
        assert (run['sample_id'], run['contact_index'], run['notes']) == ('UI13', 2, '回归测试')
        assert run['confidence_threshold'] == .25  # 停止后的记录参数不可被预览调参改写。
        with zipfile.ZipFile(engine.export_zip()) as archive:
            assert 'detect/detections.jsonl' in archive.namelist()
    finally:
        engine.disconnect()


def test_model_switch_failure_keeps_previous_model(tmp_path, monkeypatch):
    folder = tmp_path / 'scan'
    source_video(folder)
    monkeypatch.setattr('app.engine.create_model', lambda name: ThresholdModel())
    engine = Engine()
    try:
        engine.connect('回放', str(folder), '', 'threshold')
        wait_for(lambda: engine.snapshot()['result'] is not None)
        def fail(name):
            raise ValueError('找不到权重')
        monkeypatch.setattr('app.engine.create_model', fail)
        state = engine.set_model('missing')
        assert state['connected'] and state['model_name'] == 'threshold'
        assert '找不到权重' in state['error']
    finally:
        engine.disconnect()


def test_reference_config_provides_physical_scale(tmp_path, monkeypatch):
    folder = tmp_path / 'reference_scan'
    folder.mkdir()
    (folder / 'gelsight.avi').touch()
    (folder / 'config.yaml').write_text(yaml.safe_dump({'device_config': {
        'ppmm': .0634, 'imgw': 320, 'imgh': 240,
    }}))
    engine = Engine()
    engine._read_scale(str(folder))
    assert engine._mm_per_px == pytest.approx(.0634)
    assert engine._scale_size == (320, 240)
