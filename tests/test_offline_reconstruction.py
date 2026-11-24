"""离线任务的验证、进度、停止、并发隔离、失败和 API 回归。"""
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import reconstruction as recon
from app.engine import Engine
from app.reconstruction_api import register_reconstruction_api
from app.task_manager import ReconstructionError, TaskManager


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("TACTILE_DATA", str(tmp_path))
    folder = tmp_path / "raw/scan"
    folder.mkdir(parents=True)
    calibration = tmp_path / "calibration.pth"
    calibration.touch()
    meta = {"fps": 20, "width": 64, "height": 48, "mm_per_px": .0634,
            "calibration": str(calibration), "recorded_at": "2026-11-24T12:30:00"}
    (folder / "meta.yaml").write_text(yaml.safe_dump(meta))
    writer = cv2.VideoWriter(str(folder / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 20, (64, 48))
    assert writer.isOpened()
    for i in range(10):
        writer.write(np.full((48, 64, 3), i * 10, np.uint8))
    writer.release()
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "default.yaml").write_text("sensor: {}\nregistration: {track: {}}\n")
    manager = TaskManager(tmp_path, configs)
    yield SimpleNamespace(root=tmp_path, folder=folder, configs=configs, manager=manager, meta=meta)
    manager.shutdown()


def wait(manager, task_id):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        state = manager.get_progress(task_id)
        if state["status"] not in {"pending", "running", "cancelling"}:
            return state
        time.sleep(.02)
    pytest.fail("任务未按时结束")


def worker(manager, monkeypatch, behavior="success"):
    code = '''
import json, pathlib, sys, time
out = pathlib.Path(sys.argv[1])
def event(**data): print('TACTILE_EVENT '+json.dumps(data), flush=True)
print('真实子进程日志', flush=True)
event(type='progress',stage='sensor',progress=.5,current_frame=5,total_frames=10,elapsed_s=.1)
time.sleep(.2)
'''
    if behavior == "success":
        code += '''
(out/'registration').mkdir(exist_ok=True)
(out/'registration/baseline_mesh.ply').write_text('ply\\nformat ascii 1.0\\nelement vertex 3\\nproperty float x\\nproperty float y\\nproperty float z\\nelement face 1\\nproperty list uchar int vertex_indices\\nend_header\\n0 0 0\\n1 0 0\\n0 1 0\\n3 0 1 2\\n')
for stage in ('sensor','registration','meshing'): event(type='progress',stage=stage,progress=1,current_frame=10,total_frames=10,elapsed_s=.2)
event(type='result',result={'n_frames':10,'n_keyframes':1,'n_vertices':3,'n_faces':1,'runtime_s':{'total':.4}})
'''
    elif behavior == "failure":
        code += "event(type='error',error='测试算法异常');sys.exit(1)\n"
    elif behavior == "sleep":
        code += "time.sleep(30)\n"
    elif behavior == "malformed":
        code += "print('TACTILE_EVENT {bad json', flush=True);time.sleep(30)\n"
    monkeypatch.setattr(manager, "_command", lambda task: [sys.executable, "-u", "-c", code, task.project_dir])


def test_raw_metadata_duration_and_missing_files(setup):
    rows = recon.list_raw_scans()
    assert len(rows) == 1
    assert (rows[0]["n_frames"], rows[0]["fps"], rows[0]["duration_s"]) == (10, 20, .5)
    assert rows[0]["created_at"] == "2026-11-24 12:30:00"
    assert rows[0]["status"] == "not_rebuilt"
    (setup.root / "raw/missing").mkdir()
    assert len(recon.list_raw_scans()) == 1


def test_gelsight_video_with_meta_is_supported(setup):
    (setup.folder / "video.avi").rename(setup.folder / "gelsight.avi")
    assert recon.list_raw_scans()[0]["n_frames"] == 10
    from tactile.io.scan import read_raw_scan
    assert read_raw_scan(setup.folder).video_path.endswith("gelsight.avi")


@pytest.mark.parametrize("name", ["", "../escape", "my-project", "项目", "a"*121])
def test_invalid_project_names_rejected(setup, name):
    with pytest.raises(ReconstructionError, match="项目名"):
        setup.manager.submit(str(setup.folder), name)
    assert not (setup.root / "projects").exists()


def test_project_collision_preserves_files(setup):
    project = setup.root / "projects/existing"
    project.mkdir(parents=True)
    (project / "keep").write_text("original")
    with pytest.raises(ReconstructionError, match="已存在"):
        setup.manager.submit(str(setup.folder), "existing")
    assert (project / "keep").read_text() == "original"
    assert recon.suggested_project_name("existing") != "existing"


def test_outside_raw_and_symlink_rejected(setup):
    outside = setup.root / "outside"
    outside.mkdir()
    with pytest.raises(ReconstructionError, match="raw/"):
        setup.manager.submit(str(outside), "new")
    (setup.root / "raw/link").symlink_to(setup.folder)
    with pytest.raises(ReconstructionError):
        setup.manager.submit(str(setup.root / "raw/link"), "new")
    assert len(recon.list_raw_scans()) == 1


@pytest.mark.parametrize("problem", ["metadata", "video", "calibration"])
def test_invalid_data_errors_before_project_creation(setup, problem):
    if problem == "metadata":
        (setup.folder / "meta.yaml").write_text("broken: [")
    elif problem == "video":
        (setup.folder / "video.avi").write_bytes(b"broken")
    else:
        Path(setup.meta["calibration"]).unlink()
    with pytest.raises(ReconstructionError, match="数据无效"):
        setup.manager.submit(str(setup.folder), "new")
    assert not (setup.root / "projects/new").exists()


def test_submit_progress_completion_and_log_persistence(setup, monkeypatch):
    worker(setup.manager, monkeypatch)
    task = setup.manager.submit(str(setup.folder), "new")
    previous = 0
    while True:
        state = setup.manager.get_progress(task["task_id"])
        assert state["progress"] >= previous
        previous = state["progress"]
        if state["status"] == "completed":
            break
        assert state["status"] in {"pending", "running"}
        time.sleep(.03)
    assert state["progress"] == 1 and state["current_frame"] == 10
    assert all(p == 1 for p in state["stage_progress"].values())
    assert "真实子进程日志" in Path(state["log_path"]).read_text()
    saved = json.loads((Path(state["project_dir"]) / "reconstruction_task.json").read_text())
    assert saved["status"] == "completed" and saved["result"]["n_vertices"] == 3
    assert recon.list_raw_scans()[0]["status"] == "completed"


def test_double_submit_and_cross_manager_limit(setup, monkeypatch):
    worker(setup.manager, monkeypatch, "sleep")
    task = setup.manager.submit(str(setup.folder), "first")
    with pytest.raises(ReconstructionError, match="已有"):
        setup.manager.submit(str(setup.folder), "second")
    other = TaskManager(setup.root, setup.configs)
    try:
        with pytest.raises(ReconstructionError, match="已有"):
            other.submit(str(setup.folder), "third")
    finally:
        other.shutdown()
    assert recon.list_raw_scans()[0]["status"] == "rebuilding"
    setup.manager.cancel(task["task_id"])
    assert wait(setup.manager, task["task_id"])["status"] == "cancelled"
    assert not (setup.root / "projects/second").exists()


def test_cancel_is_idempotent_and_releases_slot(setup, monkeypatch):
    worker(setup.manager, monkeypatch, "sleep")
    task = setup.manager.submit(str(setup.folder), "first")
    setup.manager.cancel(task["task_id"])
    setup.manager.cancel(task["task_id"])
    assert wait(setup.manager, task["task_id"])["status"] == "cancelled"
    assert recon.list_projects()[0]["status"] == "cancelled"
    worker(setup.manager, monkeypatch)
    retry = setup.manager.submit(str(setup.folder), "retry")
    assert wait(setup.manager, retry["task_id"])["status"] == "completed"


@pytest.mark.parametrize("behavior", ["failure", "malformed"])
def test_worker_exception_is_visible_and_does_not_leave_process(setup, monkeypatch, behavior):
    worker(setup.manager, monkeypatch, behavior)
    task = setup.manager.submit(str(setup.folder), "failed")
    state = wait(setup.manager, task["task_id"])
    assert state["status"] == "failed" and state["error"]
    assert recon.list_projects()[0]["status"] == "failed"
    assert setup.manager.tasks[task["task_id"]].process.poll() is not None
    assert "重建失败" in recon.progress_html(state)


def test_low_disk_space(setup, monkeypatch):
    monkeypatch.setattr("app.task_manager.shutil.disk_usage", lambda path: SimpleNamespace(free=199 * 1024**2))
    with pytest.raises(ReconstructionError, match="磁盘空间不足"):
        setup.manager.submit(str(setup.folder), "new")
    assert not (setup.root / "projects/new").exists()


def test_missing_config_falls_back_but_path_escape_rejected(setup, monkeypatch):
    worker(setup.manager, monkeypatch)
    task = setup.manager.submit(str(setup.folder), "fallback", "missing.yaml")
    assert task["config"].endswith("default.yaml") and "已使用 default" in task["logs"][0]
    wait(setup.manager, task["task_id"])
    with pytest.raises(ReconstructionError, match="configs/"):
        setup.manager.submit(str(setup.folder), "escape", "../default.yaml")
    with pytest.raises(ReconstructionError):
        setup.manager.submit(str(setup.folder), "escape", "synthetic.yaml/../default.yaml")


def test_snapshot_copies_and_bounded_logs(setup, monkeypatch):
    worker(setup.manager, monkeypatch)
    task = setup.manager.submit(str(setup.folder), "new")
    wait(setup.manager, task["task_id"])
    record = setup.manager.tasks[task["task_id"]]
    record.logs.extend(str(i) for i in range(500))
    snapshot = setup.manager.get_progress(task["task_id"])
    snapshot["stage_progress"]["sensor"] = 0
    snapshot["logs"].clear()
    assert len(record.logs) == 200 and record.stage_progress["sensor"] == 1


def test_api_start_poll_cancel_errors_and_full_logs(setup, monkeypatch):
    worker(setup.manager, monkeypatch, "sleep")
    engine = Engine()
    engine._reconstruction_manager = setup.manager
    app = FastAPI()
    register_reconstruction_api(app, engine)
    with TestClient(app) as client:
        assert len(client.get("/api/raw_scans").json()["scans"]) == 1
        assert client.get("/api/reconstruction/progress/missing").status_code == 404
        assert client.post("/api/reconstruction/start", json={}).status_code == 422
        payload = {"input_dir": str(setup.folder), "project_name": "api"}
        response = client.post("/api/reconstruction/start", json=payload)
        assert response.status_code == 202
        task_id = response.json()["task_id"]
        assert client.get("/api/reconstruction/active").json()["task"]["task_id"] == task_id
        assert client.post("/api/reconstruction/start", json=payload).status_code == 409
        assert client.get(f"/api/reconstruction/progress/{task_id}").status_code == 200
        assert client.post(f"/api/reconstruction/cancel/{task_id}").status_code == 200
        wait(setup.manager, task_id)
        assert client.get(f"/api/reconstruction/logs/{task_id}").status_code == 200
        assert client.post("/api/reconstruction/start", json={"input_dir":"../escape","project_name":"new"}).status_code == 400
        schema = client.get("/openapi.json").json()
        assert "/api/reconstruction/start" in schema["paths"]


def test_recording_prevents_offline_start(setup):
    engine = Engine()
    engine._recording = True
    with pytest.raises(ReconstructionError, match="先停止采集"):
        engine.start_reconstruction(str(setup.folder), "new")


def test_pipeline_callback_cadence_and_separate_stage_times(setup, monkeypatch):
    from tactile import pipeline
    from tactile.io.scan import read_scan
    scan = read_scan(str(setup.folder))
    monkeypatch.setattr(pipeline, "read_scan", lambda *args: scan)
    monkeypatch.setattr(pipeline, "setup_logging", lambda path: "test.log")
    monkeypatch.setattr(pipeline, "LocalShapeEstimator", lambda *a, **k: SimpleNamespace(process=lambda image: object()))
    monkeypatch.setattr(pipeline, "iter_video_frames", lambda scan: ((i, None) for i in range(123)))
    class Session:
        keyframedb = SimpleNamespace(size=lambda: 0, keyframes=[])
        def __init__(self, *args): pass
        def process_frame(self, *args): pass
        def finalize(self, progress_callback=None):
            progress_callback("registration", 1, "配准完成")
            progress_callback("meshing", 0, "开始融合")
            progress_callback("meshing", .5, "融合中")
            return {"keyframes": [], "poses": [], "edges": [], "vertices_mm": np.array([[0,0,0],[1,0,0],[0,1,0]]),
                    "faces": np.array([[0,1,2]]), "poses_odometry": [], "frame_poses": [], "frame_poses_odometry": []}
    monkeypatch.setattr(pipeline, "RegistrationSession", Session)
    events = []
    summary = pipeline.run(str(setup.folder), str(setup.root / "out"), {"sensor": {}, "registration": {}},
                           progress_callback=lambda stage, fraction, line="", **kw: events.append((stage, fraction, kw)))
    assert {e[2].get("current_frame") for e in events} >= {0, 50, 100, 123}
    assert summary["n_frames"] == 123 and "meshing" in summary["runtime_s"]
    assert json.loads((setup.root / "out/registration/summary.json").read_text())["n_vertices"] == 3
    for stage in ("sensor", "registration", "meshing"):
        values = [e[1] for e in events if e[0] == stage]
        assert values == sorted(values) and values[-1] == 1


def test_ui_complete_loads_result_once_and_clears_filters(setup, monkeypatch):
    from app import main as ui
    worker(setup.manager, monkeypatch)
    monkeypatch.setattr(ui.engine, "_reconstruction_manager", setup.manager)
    task = setup.manager.submit(str(setup.folder), "ui_result")
    state = wait(setup.manager, task["task_id"])
    result = ui.task_updates(state, {})
    assert result[ui.recon_selected] == "ui_result"
    assert result[ui.recon_search] == "" and result[ui.recon_filter] == "全部项目"
    assert result[ui.rebuild_control]["visible"] is False and result[ui.recon_detail]["elem_classes"] == []
    assert result[ui.rebuild_timer]["active"] is False
    assert ui.mesh_viewer not in ui.task_updates(state, {"handled": True})
    assert recon.progress_html(state).find("重建完成") >= 0
    assert ui.select_project_with_raw("ui_result")[ui.raw_selected] == "scan"


def test_interrupted_task_recovers_as_failed_and_retains_history(setup):
    folder = setup.root / "projects/interrupted"
    folder.mkdir(parents=True)
    task_id = "a" * 32
    (folder / "reconstruction_task.json").write_text(json.dumps({"task_id": task_id, "status": "running", "progress": .2}))
    manager = TaskManager(setup.root, setup.configs)
    try:
        saved = manager.get_progress(task_id)
        assert saved["status"] == "failed" and "重启" in saved["error"]
        assert recon.list_projects()[0]["status"] == "failed"
    finally:
        manager.shutdown()


def test_reload_retains_raw_choices_and_active_project_name(setup, monkeypatch):
    from app import main as ui
    worker(setup.manager, monkeypatch, "sleep")
    monkeypatch.setattr(ui.engine, "_reconstruction_manager", setup.manager)
    task = setup.manager.submit(str(setup.folder), "reloaded")
    restored = ui.load_rebuild(None)
    assert restored[ui.raw_list]["choices"] and restored[ui.raw_list]["value"] == "scan"
    assert restored[ui.raw_list]["interactive"] is False
    assert restored[ui.rebuild_name]["value"] == "reloaded"
    assert restored[ui.rebuild_name]["interactive"] is False
    assert restored[ui.recon_detail]["elem_classes"] == ["recon-hidden"]
    setup.manager.cancel(task["task_id"])
    wait(setup.manager, task["task_id"])
