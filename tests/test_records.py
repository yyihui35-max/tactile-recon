"""真实检测格式、旧格式、历史数据保护与记录页交互的回归检查。"""
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import pytest
import yaml

from app import records
from app import main as ui


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("TACTILE_DATA", str(tmp_path))
    return tmp_path


def record(root, name="one", *, legacy=False, meta=None, rows=None):
    p = root / "projects" / name
    folder = p if legacy else p / "detect"
    folder.mkdir(parents=True)
    info = {"sample_id": "R03", "notes": "橙子 表面", "model": "neu_det_yolo26n", "source": "raw/scan",
            "confidence_threshold": .25, "started_at": "2026-11-25T12:00:00"}
    info.update(meta or {})
    (folder / "run.yaml").write_text(yaml.safe_dump(info, allow_unicode=True))
    rows = rows if rows is not None else [{"frame_index": 0, "t_s": 0, "boxes": []},
                                         {"frame_index": 2, "t_s": 65, "boxes": [{"label": "x"}]}]
    (folder / "detections.jsonl").write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return p, folder


def snapshots(folder):
    return {str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in folder.rglob('*') if p.is_file()}


def images(folder, count=8):
    target = folder / "annotated"
    target.mkdir()
    for n in range(count):
        cv2.imwrite(str(target / f"f{n:06d}.jpg"), np.full((60, 80, 3), n * 25, np.uint8))


def test_actual_detect_schema_and_target_counts(root):
    p, folder = record(root, rows=[{"t_s": 0, "boxes": []}, {"t_s": 2, "boxes": [{}]},
                                 {"t_s": 3, "value": 0}, {"t_s": 4, "label": "apple"}])
    (folder / "detections.jsonl").write_text((folder / "detections.jsonl").read_text() + '{unfinished\n[]\n')
    row = records.list_records()[0]
    assert row['total_frames'] == 4 and row['has_targets_frames'] == 3
    assert row['duration_str'] == '00:04' and row['invalid_rows'] == 2
    assert row['sample_id'] == 'R03' and row['notes'] == '橙子 表面'
    assert row['confidence'] == .25 and row['git_version'] == '未记录'
    assert row['source_path'] == str(root / 'raw/scan')
    assert row['source'] == '视频'  # 无采集模式的历史记录不猜测实时/回放。


def test_legacy_schema_zero_start_and_duration(root):
    p, folder = record(root, "detect", legacy=True, meta={"start_time": "2026-11-10T16:48:00", "model_name": "old_model",
                                              "confidence": .5, "git_version": "123456789", "source_kind": "live"},
                       rows=[{"timestamp": 0, "detections": []}, {"timestamp": 65, "detections": [{}]}])
    info = yaml.safe_load((folder / 'run.yaml').read_text())
    del info['started_at'], info['confidence_threshold']
    (folder / 'run.yaml').write_text(yaml.safe_dump(info))
    row = records.list_records()[0]
    assert row['timestamp'] == '11-10 16:48' and row['model_name'] == 'old_model'
    assert row['project_name'] == 'detect'
    assert row['source'] == '实时 GelSight' and row['git_version'] == '1234567'
    assert row['duration_str'] == '01:05' and row['confidence'] == .5


def test_only_detection_records_sorted_by_recording_time(root):
    record(root, 'later', meta={'started_at': '2026-11-26T10:00:00+08:00'})
    record(root, 'earlier')
    record(root, '.hidden')
    broken, folder = record(root, 'broken')
    (folder / 'run.yaml').write_text('broken: [')
    (root / 'projects/reconstruction/registration').mkdir(parents=True)
    (root / 'projects/reconstruction/project.yaml').write_text('raw: raw/scan')
    (root / 'projects/link').symlink_to(root / 'projects/earlier')
    assert [r['project_name'] for r in records.list_records()] == ['later', 'earlier']


def test_search_notes_case_whitespace_and_model(root):
    record(root)
    record(root, 'other', meta={'sample_id': 'SEED', 'notes': '硬度', 'model': 'old'})
    rows = records.list_records()
    assert len(records.search_and_filter_records(rows, ' r03 ', '全部模型')) == 1
    assert len(records.search_and_filter_records(rows, '橙子', 'neu_det_yolo26n')) == 1
    assert records.search_and_filter_records(rows, '硬度', 'neu_det_yolo26n') == []
    assert len(records.search_and_filter_records(rows, '', 'old')) == 1
    assert records.search_and_filter_records(rows, 'none', '全部模型') == []


def test_statistics_cache_invalidated_after_appending(root):
    _, folder = record(root)
    assert records.list_records()[0]['total_frames'] == 2
    with (folder / 'detections.jsonl').open('a') as f:
        f.write('{"t_s": 70, "boxes": []}\n')
    assert records.list_records()[0]['total_frames'] == 3
    assert records.list_records()[0]['duration_str'] == '01:10'


@pytest.mark.parametrize('name', ['../one', '/tmp', '..', 'one/detect', 'one\\detect', None])
def test_detail_and_export_reject_path_traversal(root, name):
    record(root)
    assert records.get_record_detail(name) is None
    with pytest.raises(ValueError):
        records.export_record(name)


def test_symlink_record_rejected(root):
    p, _ = record(root)
    (root / 'projects/link').symlink_to(p)
    assert records.get_record_detail('link') is None
    with pytest.raises(ValueError):
        records.export_record('link')


def test_real_thumbnails_cached_without_writing_originals(root):
    p, folder = record(root)
    images(folder)
    before = snapshots(root)
    first = records.get_record_detail('one')
    second = records.get_record_detail('one')
    assert first['thumbnails'] == second['thumbnails'] and len(first['thumbnails']) == 6
    assert all(s.startswith('data:image/jpeg;base64,') for s in first['thumbnails'])
    assert snapshots(root) == before
    assert first['replay_available'] is False


def test_video_fallback_and_missing_previews(root):
    p, _ = record(root)
    assert records.get_record_detail('one')['thumbnails'] == []
    video = root / 'raw/scan'
    video.mkdir(parents=True)
    writer = cv2.VideoWriter(str(video / 'video.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 10, (80, 60))
    for i in range(10):
        writer.write(np.full((60, 80, 3), i * 20, np.uint8))
    writer.release()
    detail = records.get_record_detail('one')
    assert detail['replay_available'] and len(detail['thumbnails']) == 6
    assert len(set(detail['thumbnails'])) == 6


def test_export_selected_record_and_skip_external_symlinks(root):
    p, folder = record(root)
    images(folder, 2)
    secret = root / 'external.txt'
    secret.write_text('outside')
    (folder / 'secret.txt').symlink_to(secret)
    (folder / 'external-dir').symlink_to(root / 'raw')
    before = snapshots(p)
    archive = records.export_record('one')
    assert records.export_record('one') == archive
    with zipfile.ZipFile(archive) as z:
        assert 'detect/run.yaml' in z.namelist()
        assert len([n for n in z.namelist() if n.endswith('.jpg')]) == 2
        assert not any('secret' in n or '..' in n for n in z.namelist())
        assert z.read('detect/detections.jsonl') == (folder / 'detections.jsonl').read_bytes()
    assert snapshots(p) == before


def test_legacy_export_excludes_unrelated_meshes(root):
    p, _ = record(root, legacy=True)
    (p / 'large.ply').write_text('not a detection artifact')
    with zipfile.ZipFile(records.export_record('one')) as z:
        assert z.namelist() == ['detect/detections.jsonl', 'detect/run.yaml']


def test_html_escapes_metadata_and_clears_filtered_selection(root):
    record(root, '<record>', meta={'sample_id': '<img src=x onerror=alert(1)>', 'notes': '<script>evil</script>'})
    rows = records.list_records()
    rendered = records.table_html(rows, '<record>')
    assert 'aria-selected="true"' in rendered and '<img src=x' not in rendered
    assert '&lt;img' in rendered
    detail = records.detail_html(records.get_record_detail('<record>'))
    assert '<script>evil' not in detail and '&lt;script&gt;' in detail
    current = ui.refresh_records('<record>', '', '全部模型')
    assert current[ui.records_selected] == '<record>'
    filtered = ui.refresh_records('<record>', 'not-found', '全部模型')
    assert filtered[ui.records_selected] is None
    assert not filtered[ui.records_export_zip]['interactive']
    assert '未选中' in filtered[ui.records_detail]


def test_unknown_historical_model_filter_and_missing_detection_file(root):
    _, folder = record(root, meta={'model': 'old_unavailable'})
    (folder / 'detections.jsonl').unlink()
    result = ui.refresh_records('one', '', 'old_unavailable')
    assert 'old_unavailable' in result[ui.records_model_filter]['choices']
    assert not result[ui.records_open_replay]['interactive']
    assert '文件缺失' in result[ui.records_detail]


def test_open_replay_does_not_interrupt_current_recording(root, monkeypatch):
    monkeypatch.setattr(ui.engine, 'snapshot', lambda: {'recording': True})
    monkeypatch.setattr(ui.engine, 'connect', lambda *a, **kw: pytest.fail('Must not disconnect recording'))
    assert '先停止' in ui.open_record_replay('one', False)[ui.records_notice]


def test_replay_loads_source_and_parameters_without_starting_recording(root, monkeypatch):
    _, folder = record(root)
    (root / 'raw/scan').mkdir(parents=True)
    (root / 'raw/scan/video.avi').touch()
    called = {}
    def connect(*args, **kwargs):
        called.update(args=args, kwargs=kwargs)
        return {'connected': True, 'source_active': True, 'recording': False}
    monkeypatch.setattr(ui.engine, 'snapshot', lambda: {'recording': False})
    monkeypatch.setattr(ui.engine, 'connect', connect)
    monkeypatch.setattr(ui.engine, 'start_recording', lambda *a: pytest.fail('History replay must not record'))
    result = ui.open_record_replay('one', False)
    assert called['args'][:2] == ('回放', str(root / 'raw/scan'))
    assert result[ui.source_path]['value'] == str(root / 'raw/scan')
    assert result[ui.confidence] == .25 and result[ui.notes]['value'] == '橙子 表面'
    assert result[ui.pages['capture']]['visible'] is True
    assert not result[ui.pages['records']]['visible']
