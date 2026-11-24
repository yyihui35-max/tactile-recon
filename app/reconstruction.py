"""离线重建数据、结果浏览与进度展示。"""
import ast
import html
import hashlib
import json
import logging
import math
import re
import tempfile
from functools import lru_cache
from datetime import datetime
from pathlib import Path

import yaml

from tactile.io.paths import data_root

logger = logging.getLogger(__name__)
_PREVIEW_CACHE = tempfile.TemporaryDirectory(prefix="tactile-recon-preview-")
STATUS_LABELS = {"completed": "已完成", "in_progress": "进行中", "raw": "原始数据", "failed": "失败", "cancelled": "已停止"}


def esc(value):
    return html.escape(str(value if value is not None else "—"), quote=True)


def _mapping(path):
    try:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream) if path.suffix == ".json" else yaml.safe_load(stream)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, UnicodeError, yaml.YAMLError):
        return {}


def _date(value, fallback):
    try:
        return datetime.fromisoformat(str(value)).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return datetime.fromtimestamp(fallback).strftime("%Y-%m-%d %H:%M:%S")


def list_projects(root=None):
    """读取元数据与状态；列表刷新不加载大型网格或逐个扫描关键帧。"""
    base = Path(root or data_root()) / "projects"
    if not base.is_dir():
        return []
    projects = []
    for folder in base.iterdir():
        if folder.name.startswith(".") or folder.is_symlink() or not folder.is_dir():
            continue
        try:
            meta = _mapping(folder / "project.yaml") | _mapping(folder / "meta.yaml")
            stat = folder.stat()
            mesh = folder / "registration" / "baseline_mesh.ply"
            status = "completed" if mesh.is_file() else "in_progress" if (folder / "local").is_dir() else "raw"
            task = _mapping(folder / "reconstruction_task.json")
            if task.get("status"):
                status = {"pending": "in_progress", "running": "in_progress", "cancelling": "in_progress",
                          "failed": "failed", "cancelled": "cancelled", "completed": status}.get(task["status"], status)
            projects.append({"name": folder.name, "path": str(folder), "status": status,
                             "created_at": _date(meta.get("created_at", meta.get("created")),
                                                 getattr(stat, "st_birthtime", stat.st_mtime)),
                             "ply_path": str(mesh) if mesh.is_file() and status == "completed" else None,
                             "raw": meta.get("raw", meta.get("source_path", task.get("input_dir")))})
        except OSError:
            logger.warning("无法读取项目 %s", folder, exc_info=True)
    return sorted(projects, key=lambda project: (project["created_at"], project["name"]), reverse=True)


def parse_log_file(log_path):
    """安全读取字典日志，并补充跟踪段及回环统计，绝不执行日志内容。"""
    stats = {}
    try:
        with Path(log_path).open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if "完成：" in line:
                    try:
                        value = ast.literal_eval(line.split("完成：", 1)[1].strip())
                        if isinstance(value, dict):
                            stats.update(value)
                    except (ValueError, SyntaxError):
                        pass
                match = re.search(r"跟踪段\s*(\d+)\s*个，回环\s*(\d+)\s*条（另有\s*(\d+)", line)
                if match:
                    stats.update(zip(("n_segments", "n_loops", "n_loops_rejected"), map(int, match.groups())))
    except OSError:
        logger.warning("无法读取日志 %s", log_path)
    return stats


def _ply_counts(path):
    """仅读取有界 PLY 头部，兼容文本及二进制网格，不加载顶点数组。"""
    stats = {}
    try:
        with path.open("rb") as stream:
            if stream.readline(256).strip() != b"ply":
                return {}
            for _ in range(256):
                line = stream.readline(4096).decode("ascii", errors="replace").strip()
                if line == "end_header":
                    return stats
                match = re.fullmatch(r"element (vertex|face) (\d+)", line)
                if match:
                    stats["n_vertices" if match[1] == "vertex" else "n_faces"] = int(match[2])
    except OSError:
        pass
    return {}


def read_project_stats(project_path):
    folder = Path(project_path)
    logs = sorted((folder / "logs").glob("run_*.log"), key=lambda path: path.stat().st_mtime, reverse=True)
    # 最新日志优先，summary 只补充日志没有的字段。
    stats = _mapping(folder / "registration" / "summary.json")
    if logs:
        log_stats = parse_log_file(logs[0])
        for key, value in log_stats.items():
            if key == "runtime_s" and isinstance(value, dict) and isinstance(stats.get(key), dict):
                stats[key] = stats[key] | value
            else:
                stats[key] = value
        stats["log_path"] = str(logs[0])
    if (folder / "local").is_dir():
        stats["n_keyframes"] = sum(1 for path in (folder / "local").glob("kf_*.npz") if path.is_file())
    mesh = folder / "registration" / "baseline_mesh.ply"
    if mesh.is_file():
        stats.update(_ply_counts(mesh))
        stats["reconstructed_at"] = _date(None, mesh.stat().st_mtime)
    return stats


def _number(value, seconds=False):
    try:
        number = float(value)
        if not math.isfinite(number) or number < 0:
            return "—"
        return f"{number:,.1f} s" if seconds else f"{int(number):,}"
    except (ValueError, TypeError, OverflowError):
        return "—"


def _relative(path):
    if not path:
        return "—"
    try:
        return str(Path(path).relative_to(Path(data_root()))) if Path(path).is_absolute() else str(path)
    except ValueError:
        return str(path)


def project_header(project=None):
    if not project:
        return '<div class="recon-view-title"><strong>网格预览</strong><span>离线重建结果</span></div>'
    return (f'<div class="recon-view-title"><strong title="{esc(project["name"])}">{esc(project["name"])}</strong>'
            f'<span class="recon-badge {project["status"]}">{STATUS_LABELS[project["status"]]}</span></div>')


def empty_view(message="请从左侧选择一个项目", detail="选择已完成的项目，查看三维网格与重建统计。"):
    return ('<div class="recon-empty"><svg viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="1.3" aria-hidden="true">'
            '<path d="M24 5 41 15v19L24 44 7 34V15Z M7 15l17 10 17-10M24 25v19"/></svg>'
            f'<h3>{esc(message)}</h3><p>{esc(detail)}</p></div>')


def generate_stats_html(project=None):
    if not project:
        return '<div class="recon-stats-empty"><h3>项目统计</h3><p>选中项目后，这里将显示数据统计、模块耗时与文件位置。</p></div>'
    stats = project.get("stats", {})
    runtime = stats.get("runtime_s", {})
    runtime = runtime if isinstance(runtime, dict) else {"total": runtime}
    kpis = [("关键帧", stats.get("n_keyframes"), False), ("网格顶点", stats.get("n_vertices"), False),
            ("网格面数", stats.get("n_faces"), False), ("总耗时", runtime.get("total"), True)]
    cards = ''.join(f'<div><span>{label}</span><b>{_number(value, seconds)}</b></div>' for label, value, seconds in kpis)
    def row(label, value):
        return f'<div class="recon-detail-row"><dt>{label}</dt><dd>{esc(value)}</dd></div>'
    data = row("总帧数", _number(stats.get("n_frames"))) + row("跟踪段数", _number(stats.get("n_segments")))
    loops = _number(stats.get("n_loops"))
    if stats.get("n_loops_rejected") is not None:
        loops += f' 条 · {_number(stats["n_loops_rejected"])} 条被拒绝'
    data += row("回环数量", loops)
    performance = row("Sensor · 形貌计算", _number(runtime.get("sensor"), True))
    performance += row("Registration · 配准", _number(runtime.get("registration"), True))
    performance += row("Meshing · 网格生成", _number(runtime.get("meshing"), True))
    note = '<p class="recon-note">当前日志的配准耗时包含网格生成，未单独记录 Meshing。</p>' if runtime.get("registration") is not None and "meshing" not in runtime else ''
    files = [("PLY 网格", project.get("ply_path")), ("关键帧数据", str(Path(project["path"]) / "local") if (Path(project["path"]) / "local").is_dir() else None),
             ("运行日志", stats.get("log_path"))]
    file_rows = ''.join(f'<div><span>{label}</span><code title="{esc(path)}">{esc(_relative(path))}</code></div>' for label, path in files)
    notice = '<p class="recon-note">该项目尚未完成重建，完成离线重建后刷新列表即可查看网格。</p>' if project["status"] != "completed" else ''
    return (f'<section class="recon-stats"><div class="recon-kpis">{cards}</div>{notice}'
            '<div class="recon-stat-columns"><section><h3>数据统计</h3><dl>' + data + '</dl></section>'
            '<section><h3>模块耗时</h3><dl>' + performance + '</dl>' + note + '</section></div>'
            '<div class="recon-metadata">' + row("创建时间", project["created_at"]) + row("重建时间", stats.get("reconstructed_at", "—"))
            + row("原始数据", _relative(project.get("raw"))) + '</div>'
            f'<details class="recon-files"><summary>文件位置</summary>{file_rows}</details></section>')



@lru_cache(maxsize=32)
def _cached_preview(source, modified_ns, size):
    """当前 Babylon PLY 加载器会误识别普通网格；显示副本使用 GLB。"""
    import trimesh
    key = hashlib.sha256(f"{source}:{modified_ns}:{size}".encode()).hexdigest()[:24]
    directory = Path(_PREVIEW_CACHE.name)
    target = directory / f"{key}.glb"
    mesh = trimesh.load(source, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.vertices) or not len(mesh.faces):
        raise ValueError("PLY 中没有有效三角网格")
    if not mesh.visual.defined:
        mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[196, 188, 171, 255], metallicFactor=0.0,
            roughnessFactor=0.8, doubleSided=True))
    mesh.export(target, file_type="glb", include_normals=True)
    return str(target)


def mesh_preview(path):
    stat = Path(path).stat()
    return _cached_preview(str(path), stat.st_mtime_ns, stat.st_size)


def select_project(name):
    project = next((item for item in list_projects() if item["name"] == name), None)
    if project is None:
        message = "项目已不存在，请刷新列表" if name else "请从左侧选择一个项目"
        return None, project_header(), generate_stats_html(), empty_view(message), None
    project["stats"] = read_project_stats(project["path"])
    mesh = project["ply_path"]
    placeholder = '' if mesh else empty_view("该项目尚未完成重建", "完成离线重建后，点击刷新列表查看结果。")
    preview = None
    if mesh:
        try:
            preview = mesh_preview(mesh)
        except Exception:  # 第三方解析器对截断或损坏网格可能抛出多种异常；保留原文件下载。
            logger.exception("无法生成网格预览：%s", mesh)
            placeholder = empty_view("网格暂时无法显示", "请检查 PLY 文件是否完整，仍可下载原文件。")
    return preview, project_header(project), generate_stats_html(project), placeholder, mesh


def project_listing(selected=None, query="", status="全部项目"):
    projects = list_projects()
    visible = [project for project in projects if (query or "").casefold() in project["name"].casefold()
               and (status == "全部项目" or STATUS_LABELS[project["status"]] == status)]
    choices = [(f'{project["name"]}\n{STATUS_LABELS[project["status"]]} · {project["created_at"]}', project["name"]) for project in visible]
    selected = selected if any(project["name"] == selected for project in visible) else None
    completed = sum(project["status"] == "completed" for project in projects)
    description = f'{len(projects)} 个项目 · {completed} 个已完成'
    if len(visible) != len(projects):
        description = f'显示 {len(visible)} / {len(projects)} 个项目'
    message = '没有匹配的项目，请调整搜索或筛选。' if projects and not visible else '尚无项目，完成采集或离线重建后刷新。' if not projects else ''
    overview = f'<div class="recon-project-count">{description}</div>'
    hint = f'<div class="recon-list-empty">{message}</div>' if message else ''
    return choices, selected, overview, hint


RAW_STATUS_LABELS = {"not_rebuilt": "未重建", "rebuilding": "重建中", "completed": "已完成"}


@lru_cache(maxsize=128)
def _video_info(path, modified_ns, size):
    import cv2
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError("视频无法打开或已损坏")
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        ok, _ = cap.read()
        if not ok or frames <= 0:
            raise ValueError("视频无法解码或没有有效帧")
        return frames, fps
    finally:
        cap.release()


def inspect_raw_scan(folder):
    """列表只探测首帧并缓存，启动时会重新验证。"""
    folder = Path(folder)
    meta_path = folder / "meta.yaml"
    video = next((folder / name for name in ("video.avi", "gelsight.avi") if (folder / name).is_file()), None)
    error = None
    n_frames, fps = 0, 0.0
    meta = _mapping(meta_path)
    try:
        if not meta or meta_path.is_symlink():
            raise ValueError("meta.yaml 缺失、格式错误或不是有效采集元数据")
        if video is None or video.is_symlink():
            raise ValueError("缺少 video.avi / gelsight.avi")
        stat = video.stat()
        n_frames, video_fps = _video_info(str(video), stat.st_mtime_ns, stat.st_size)
        fps = float(meta.get("fps", video_fps))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("meta.yaml 的 fps 必须大于 0")
    except (OSError, ValueError, TypeError) as exc:
        error = "数据无效：" + str(exc)
    stat = folder.stat()
    return {"name": folder.name, "path": str(folder), "created_at": _date(
        meta.get("recorded_at", meta.get("created_at", meta.get("created"))), getattr(stat, "st_birthtime", stat.st_mtime)),
        "video_path": str(video) if video else None, "meta_path": str(meta_path), "n_frames": n_frames,
        "fps": fps, "duration_s": n_frames / fps if fps > 0 else 0, "error": error}


def list_raw_scans(root=None):
    base = Path(root or data_root()) / "raw"
    if not base.is_dir():
        return []
    projects = list_projects(root)
    scans = []
    for folder in base.iterdir():
        if folder.name.startswith(".") or folder.is_symlink() or not folder.is_dir():
            continue
        if not (folder / "meta.yaml").is_file() or not any((folder / name).is_file() for name in ("video.avi", "gelsight.avi")):
            continue
        try:
            scan = inspect_raw_scan(folder)
            matching = [p for p in projects if p["name"] == folder.name or p.get("raw") and
                        Path(p["raw"]).name == folder.name]
            working = next((p for p in matching if p["status"] == "in_progress"), None)
            completed = next((p for p in matching if p["status"] == "completed"), None)
            scan.update(status="rebuilding" if working else "completed" if completed else "not_rebuilt",
                        project_name=(working or completed or {"name": folder.name})["name"])
            scans.append(scan)
        except OSError:
            logger.warning("无法读取原始数据 %s", folder, exc_info=True)
    return sorted(scans, key=lambda row: (row["created_at"], row["name"]), reverse=True)


def raw_listing(selected=None):
    scans = list_raw_scans()
    choices = [(f'{s["name"]}\n{ {"not_rebuilt": "🔵", "rebuilding": "🟡", "completed": "🟢"}[s["status"]]} {RAW_STATUS_LABELS[s["status"]]} · {s["duration_s"]:.1f} s · {s["created_at"]}'
                + ("\n数据无效" if s["error"] else ""), s["name"]) for s in scans]
    selected = selected if any(s["name"] == selected for s in scans) else None
    return choices, selected, f'<div class="recon-project-count">{len(scans)} 组扫描 · 选择数据开始离线重建</div>'


def suggested_project_name(name):
    base = re.sub(r"[^A-Za-z0-9_]", "_", name or "scan")[:80] or "scan"
    projects = Path(data_root()) / "projects"
    candidate = base
    if (projects / candidate).exists():
        candidate = base + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    index = 2
    original = candidate
    while (projects / candidate).exists():
        candidate = f"{original}_{index}"
        index += 1
    return candidate


def config_choices():
    from tactile.io.paths import REPO_ROOT
    choices = []
    for path in sorted((Path(REPO_ROOT) / "configs").glob("*.yaml")):
        value = _mapping(path)
        if isinstance(value.get("sensor"), dict) and isinstance(value.get("registration"), dict) and "track" in value["registration"]:
            choices.append(path.name)
    return choices


def scan_info_html(name):
    scan = next((s for s in list_raw_scans() if s["name"] == name), None)
    if not scan:
        return '<div class="scan-info"><h3>选择一组原始数据</h3><p>读取 raw/ 中符合采集规范的视频与元数据。</p></div>'
    return (f'<div class="scan-info"><span class="recon-eyebrow">离线重建 · 原始扫描</span><h3>{esc(name)}</h3>'
            f'<p>{scan["n_frames"]:,} 帧 · {scan["fps"]:g} fps · {scan["duration_s"]:.1f} 秒'
            f' <span>{esc(scan["created_at"])}</span></p>'
            + (f'<p class="rebuild-error">{esc(scan["error"])}</p>' if scan["error"] else '') + '</div>')


def progress_html(task):
    if not task:
        return ""
    status = task["status"]
    labels = {"pending": "准备重建", "running": "正在重建", "cancelling": "正在停止", "cancelled": "重建已停止", "failed": "重建失败", "completed": "重建完成"}
    percent = min(100, max(0, task.get("progress", 0) * 100))
    eta = task.get("estimated_remaining_s")
    eta_text = f'预计剩余 {eta:.0f} 秒' if eta is not None else '正在估算剩余时间'
    active = status in {"pending", "running", "cancelling"}
    rows = []
    for stage, title in (("sensor", "Sensor · 形貌计算"), ("registration", "Registration · 配准优化"), ("meshing", "Meshing · 网格融合")):
        p = task.get("stage_progress", {}).get(stage, 0)
        stage_status = "已完成" if p >= 1 else "处理中" if p > 0 or task.get("current_stage") == stage and active else "等待中"
        if not active and p < 1:
            stage_status = "已停止" if status == "cancelled" else "未完成"
        elapsed = task.get("stage_elapsed_s", {}).get(stage, 0)
        rows.append(f'<div class="rebuild-stage"><span>{title}</span><progress max="1" value="{p}"></progress><b>{p*100:.0f}%</b><span>{stage_status}</span><span>{elapsed:.1f} s</span></div>')
    stats = task.get("result") or {}
    complete = (f'<p class="rebuild-result">{stats.get("n_frames", 0):,} 帧 · {stats.get("n_keyframes", 0):,} 关键帧 · '
                f'{stats.get("n_vertices", 0):,} 顶点 · {stats.get("n_faces", 0):,} 面<br>'
                f'总耗时 {stats.get("runtime_s", {}).get("total", task.get("elapsed_s", 0)):.1f} 秒 · projects/{esc(task["project_name"])}/</p>') if status == "completed" else ''
    error = f'<p class="rebuild-error">{esc(task["error"])}</p>' if task.get("error") else ''
    frame_percent = task.get("current_frame", 0) / task["total_frames"] * 100 if task.get("total_frames") else 0
    time_text = f'已用时 {task.get("elapsed_s", 0):.1f} 秒'
    if eta is not None:
        time_text += f' · 预计总时 {task.get("elapsed_s", 0) + eta:.0f} 秒'
    return (f'<section class="rebuild-progress {status}" aria-live="polite"><div class="rebuild-progress-heading">'
            f'<div><span class="recon-eyebrow">{esc(task["project_name"])}</span><h3>{labels[status]}</h3></div>'
            f'<strong>{percent:.0f}<small>%</small></strong></div><progress class="overall-meter" max="100" value="{percent}"></progress>'
            + (f'<p class="rebuild-eta">{eta_text} · 根据当前处理速率估算</p>' if active else '')
            + '<div class="rebuild-stages">' + ''.join(rows) + '</div>'
            + f'<div class="rebuild-footer"><span>当前帧 {task.get("current_frame", 0):,} / {task.get("total_frames", 0):,}（{frame_percent:.1f}%）</span>'
            + f'<span>{time_text}</span></div>{complete}{error}</section>')
