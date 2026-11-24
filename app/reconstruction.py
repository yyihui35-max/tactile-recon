"""离线重建结果浏览：只读项目目录，不启动重建任务。"""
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
STATUS_LABELS = {"completed": "已完成", "in_progress": "进行中", "raw": "原始数据"}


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
            projects.append({"name": folder.name, "path": str(folder), "status": status,
                             "created_at": _date(meta.get("created_at", meta.get("created")),
                                                 getattr(stat, "st_birthtime", stat.st_mtime)),
                             "ply_path": str(mesh) if mesh.is_file() else None,
                             "raw": meta.get("raw", meta.get("source_path"))})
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
