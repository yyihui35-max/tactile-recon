"""离线结果浏览的真实格式、刷新、缺失数据及日志安全回归检查。"""
from pathlib import Path
import json
import trimesh

import pytest

from app import reconstruction as recon
from app import main as ui


def project(tmp_path, name="scan", mesh=False, local=False):
    folder = tmp_path / "projects" / name
    folder.mkdir(parents=True)
    (folder / "project.yaml").write_text("created: '2026-11-23T16:08:41'\nraw: raw/cap\n")
    if local:
        (folder / "local").mkdir()
        (folder / "local/kf_0000.npz").touch()
    if mesh:
        (folder / "registration").mkdir()
        (folder / "registration/baseline_mesh.ply").write_bytes(
            b"ply\nformat binary_little_endian 1.0\nelement vertex 137096\nelement face 267109\nend_header\n\x00\xff")
    return folder


def test_listing_statuses_metadata_and_sort_order(tmp_path):
    project(tmp_path, "done", mesh=True)
    project(tmp_path, "working", local=True)
    raw = project(tmp_path, "raw")
    (raw / "meta.yaml").write_text("created_at: '2026-11-24T12:00:00'\n")
    (tmp_path / "projects/.hidden").mkdir()
    (tmp_path / "projects/link").symlink_to(raw)
    rows = recon.list_projects(tmp_path)
    assert rows[0]["name"] == "raw"
    assert {row["name"]: row["status"] for row in rows} == {"done": "completed", "working": "in_progress", "raw": "raw"}
    assert rows[0]["created_at"] == "2026-11-24 12:00:00"
    assert recon.list_projects(tmp_path / "missing") == []


def test_real_log_format_and_ply_header_counts(tmp_path):
    folder = project(tmp_path, mesh=True, local=True)
    logs = folder / "logs"
    logs.mkdir()
    (logs / "run_1.log").write_text("INFO 完成：{'n_frames': 10, 'n_keyframes': 9, 'runtime_s': {'sensor': 4.4, 'registration': 3.9, 'total': 10.8}}\n")
    (folder / "registration/summary.json").write_text(json.dumps({"n_frames": 999, "runtime_s": {"meshing": 2.0}}))
    stats = recon.read_project_stats(folder)
    assert stats["n_frames"] == 10
    assert stats["n_keyframes"] == 1  # 使用实际保存的文件数。
    assert stats["n_vertices"] == 137096 and stats["n_faces"] == 267109
    assert stats["runtime_s"]["meshing"] == 2.0 and stats["runtime_s"]["total"] == 10.8


def test_log_parser_does_not_execute_code(tmp_path):
    path = tmp_path / "run.log"
    marker = tmp_path / "executed"
    path.write_text(f"完成：__import__('pathlib').Path({str(marker)!r}).touch()\n"
                    "关键帧共 57 个，跟踪段 31 个，回环 7 条（另有 7 个候选被 NormalFlow 拒绝）\n")
    stats = recon.parse_log_file(path)
    assert not marker.exists()
    assert stats == {"n_segments": 31, "n_loops": 7, "n_loops_rejected": 7}


@pytest.mark.parametrize("runtime", [146.3, {}, None, "invalid", {"total": 0}])
def test_missing_and_scalar_stats_render_without_fake_numbers(tmp_path, runtime):
    folder = project(tmp_path)
    info = recon.list_projects(tmp_path)[0] | {"stats": {"runtime_s": runtime}}
    rendered = recon.generate_stats_html(info)
    assert "尚未完成重建" in rendered and "—" in rendered
    assert "Sensor" in rendered and "Meshing" in rendered


def test_refresh_filters_selection_and_removed_mesh(tmp_path, monkeypatch):
    monkeypatch.setenv("TACTILE_DATA", str(tmp_path))
    folder = project(tmp_path, "CAP", mesh=True)
    choices, selected, _, _ = recon.project_listing("CAP", "cap", "已完成")
    assert len(choices) == 1 and selected == "CAP"
    trimesh.creation.box().export(folder / "registration/baseline_mesh.ply")
    mesh, _, _, placeholder, download = recon.select_project(selected)
    assert Path(mesh).suffix == ".glb" and Path(mesh).is_file() and Path(download).suffix == ".ply" and placeholder == ""
    assert recon.select_project(selected)[0] == mesh
    assert len(trimesh.load(mesh).geometry) == 1
    (folder / "registration/baseline_mesh.ply").unlink()
    assert recon.select_project("CAP")[0] is None
    choices, selected, _, hint = recon.project_listing("CAP", "cap", "已完成")
    assert choices == [] and selected is None and "没有匹配" in hint
    assert recon.select_project("../CAP")[0] is None
    assert recon.select_project("missing")[0] is None
    result = ui.refresh_reconstruction("CAP", "", "全部项目")
    assert result[-2]["visible"] is False and result[3] is None


def test_corrupt_metadata_and_escaped_project_name(tmp_path):
    folder = project(tmp_path, "<scan>")
    (folder / "meta.yaml").write_text("broken: [")
    info = recon.list_projects(tmp_path)[0]
    assert "&lt;scan&gt;" in recon.project_header(info)
    assert "<scan>" not in recon.project_header(info)
    assert "—" in recon.generate_stats_html(info)


def test_invalid_ply_keeps_original_download_and_explains_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("TACTILE_DATA", str(tmp_path))
    folder = project(tmp_path, mesh=True)
    preview, _, _, placeholder, download = recon.select_project("scan")
    assert preview is None and "网格暂时无法显示" in placeholder
    assert Path(download) == folder / "registration/baseline_mesh.ply"
