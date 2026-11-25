"""历史检测记录的只读浏览、缩略图和独立导出，兼容 detect/ 与早期根目录格式。"""
import base64
from datetime import datetime
from functools import lru_cache
import hashlib
import html
import json
import logging
import math
from pathlib import Path
import tempfile
import zipfile

import cv2
import numpy as np
import yaml

from tactile.io.paths import data_root

logger = logging.getLogger(__name__)
_CACHE = tempfile.TemporaryDirectory(prefix="tactile-records-")
_IMAGES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_VIDEOS = {".avi", ".mp4", ".mov", ".mkv"}
MODEL_LABELS = {"neu_det_yolo26n": "NEU-DET YOLO26n"}


def esc(value):
    return html.escape(str(value if value is not None else "—"), quote=True)


def model_label(name):
    return MODEL_LABELS.get(name, name or "未记录")


def _mapping(path):
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, UnicodeError, yaml.YAMLError):
        return {}


def _signature(path):
    try:
        s = path.stat()
        return s.st_mtime_ns, s.st_size
    except OSError:
        return None


def _project(name):
    # 所有选中/导出操作重新校验，不接受目录穿越或项目目录链接。
    if not isinstance(name, str) or not name or name in {".", ".."} or "/" in name or "\\" in name:
        return None
    p = Path(data_root()) / "projects" / name
    return p if p.is_dir() and not p.is_symlink() else None


def _record_dir(project):
    for folder in [project / "detect", project]:
        if not folder.is_symlink() and (folder / "run.yaml").is_file() and not (folder / "run.yaml").is_symlink():
            return folder
    return None


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def duration(seconds):
    n = max(0, int(seconds or 0))
    return f"{n // 60:02d}:{n % 60:02d}"


def _source(meta):
    source = meta.get("source_path", meta.get("source"))
    if not isinstance(source, str) or not source or source in {"camera", "实时"}:
        return None
    if "://" in source:
        return None
    p = Path(source).expanduser()
    return p if p.is_absolute() else Path(data_root()) / p


def _replay_available(path):
    if path is None:
        return False
    if path.is_file():
        return path.suffix.lower() in _VIDEOS
    if path.is_dir():
        return any((path / n).is_file() for n in ["video.avi", "gelsight.avi"]) or any(
            p.is_file() and p.suffix.lower() in _IMAGES for p in path.iterdir())
    return False


@lru_cache(maxsize=128)
def _read_record(folder, project_path, meta_sig, detections_sig, project_sig):
    """按文件修改时间缓存统计；不加载图像，不写入历史项目。"""
    folder = Path(folder)
    meta = _mapping(folder / "run.yaml")
    if not meta:
        return None
    count = targets = invalid = 0
    first = last = None
    row_sample = None
    try:
        with (folder / "detections.jsonl").open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("Detection row must be an object")
                except (ValueError, TypeError):
                    invalid += 1
                    continue
                count += 1
                row_sample = row_sample or row.get("sample_id")
                boxes = row.get("boxes", row.get("detections"))
                has_target = bool(boxes) or bool(row.get("label")) or row.get("value") is not None
                targets += int(has_target)
                t = _number(row.get("t_s", row.get("timestamp")))
                if t is not None:
                    first = t if first is None else min(first, t)
                    last = t if last is None else max(last, t)
    except OSError:
        pass
    project = Path(project_path)
    project_meta = _mapping(project / "project.yaml")
    source = _source(meta)
    try:
        start = datetime.fromisoformat(str(meta.get("started_at", meta.get("start_time"))))
    except (TypeError, ValueError):
        start = datetime.fromtimestamp((folder / "run.yaml").stat().st_mtime)
    kind = str(meta.get("source_kind", ""))
    live = kind in {"live", "实时"} or meta.get("source") == "camera"
    media = "NEU-DET" if source and "NEU-DET" in source.parts else "视频"
    # 老记录没有保存采集模式，仅显示来源，避免把实时采集误标为回放。
    source_label = "实时 GelSight" if live else ("回放 " if kind in {"replay", "回放"} else "") + media
    if not source and not live:
        source_label = "来源未记录"
    sample = meta.get("sample_id") or row_sample or (source.stem if source else "未记录")
    version = meta.get("git_version", meta.get("code_version", project_meta.get("code_version")))
    threshold = _number(meta.get("confidence_threshold", meta.get("confidence")))
    return {"project_name": project.name, "path": str(project), "record_dir": str(folder),
            "timestamp": start.strftime("%m-%d %H:%M"), "started_at": start.strftime("%Y-%m-%d %H:%M:%S"),
            "sort_time": start.timestamp(), "sample_id": str(sample), "notes": str(meta.get("notes") or ""),
            "source": source_label, "source_path": str(source) if source else None,
            "model_name": str(meta.get("model_name", meta.get("model")) or ""), "confidence": threshold,
            "git_version": str(version)[:7] if version else "未记录", "contact_index": meta.get("contact_index", 1),
            "detection_frames": count, "total_frames": count, "has_targets_frames": targets,
            "duration_str": duration(last - first if first is not None and last is not None else 0),
            "invalid_rows": invalid, "missing_detections": detections_sig is None}


def _read_project(project):
    folder = _record_dir(project)
    if folder is None:
        return None
    result = _read_record(str(folder), str(project), _signature(folder / "run.yaml"),
                          _signature(folder / "detections.jsonl"), _signature(project / "project.yaml"))
    return dict(result) if result else None


def list_records():
    base = Path(data_root()) / "projects"
    if not base.is_dir():
        return []
    rows = []
    for project in base.iterdir():
        if project.name.startswith(".") or project.is_symlink() or not project.is_dir():
            continue
        try:
            record = _read_project(project)
            if record:
                rows.append(record)
        except OSError:
            logger.warning("记录暂时无法读取：%s", project)
    return sorted(rows, key=lambda r: (r["sort_time"], r["project_name"]), reverse=True)


def search_and_filter_records(records, query="", model_filter="全部模型"):
    query = (query or "").strip().casefold()
    return [r for r in records if (not query or query in r["sample_id"].casefold() or query in r["notes"].casefold())
            and (not model_filter or model_filter == "全部模型" or r["model_name"] == model_filter)]


def _sample(values, limit):
    if not values:
        return []
    return [values[i] for i in np.linspace(0, len(values) - 1, min(limit, len(values)), dtype=int)]


def _encode(image):
    h, w = image.shape[:2]
    image = cv2.resize(image, (240, max(1, round(h * 240 / w))))
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(data).decode() if ok else None


@lru_cache(maxsize=32)
def _thumbnails(image_files, video, video_sig, limit):
    previews = []
    for filename, sig in _sample(image_files, limit):
        image = cv2.imread(filename)
        if image is not None:
            encoded = _encode(image)
            if encoded:
                previews.append(encoded)
    if previews or not video:
        return tuple(previews)
    cap = cv2.VideoCapture(video)
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for index in _sample(range(max(0, count)), limit):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, image = cap.read()
            if ok:
                encoded = _encode(image)
                if encoded:
                    previews.append(encoded)
    finally:
        cap.release()
    return tuple(previews)


def generate_thumbnails(project_path, max_count=6):
    project_path = Path(project_path)
    folder = _record_dir(project_path)
    if folder is None or max_count <= 0:
        return []
    paths = []
    for images in [folder / "annotated", folder / "images", project_path / "images"]:
        if images.is_dir() and not images.is_symlink():
            paths = sorted(p for p in images.iterdir() if p.suffix.lower() in _IMAGES and p.is_file() and not p.is_symlink())
            if paths:
                break
    source = _source(_mapping(folder / "run.yaml"))
    video = None
    if not paths and source is not None:
        if source.is_dir():
            video = next((p for p in [source / "video.avi", source / "gelsight.avi"] if p.is_file()), None)
            if video is None:
                paths = sorted(p for p in source.iterdir() if p.suffix.lower() in _IMAGES and p.is_file() and not p.is_symlink())
        elif source.is_file() and source.suffix.lower() in _VIDEOS:
            video = source
    signature = tuple((str(p), _signature(p)) for p in paths)
    return list(_thumbnails(signature, str(video) if video else None, _signature(video) if video else None, min(6, max_count)))


def get_record_detail(project_name):
    project = _project(project_name)
    if project is None:
        return None
    try:
        row = _read_project(project)
        if row is not None:
            source = Path(row["source_path"]) if row["source_path"] else None
            row.update(thumbnails=generate_thumbnails(project), replay_available=_replay_available(source))
        return row
    except OSError:
        return None


def export_record(project_name):
    """只打包选中记录的检测文件，不依赖引擎当前项目，也不停止正在进行的采集。"""
    project = _project(project_name)
    folder = _record_dir(project) if project else None
    if folder is None:
        raise ValueError("记录已不存在，请刷新列表")
    # 早期格式也统一为 detect/，禁止通过符号链接带出项目外文件。
    files = sorted(p for p in folder.rglob("*") if p.is_file() and not p.is_symlink()
                   and not any(parent.is_symlink() for parent in p.parents if parent != project.parent)
                   and (folder != project or p.name in {"run.yaml", "detections.jsonl"}
                        or p.relative_to(folder).parts[0] in {"images", "annotated"}))
    signature = [(str(p.relative_to(folder)), _signature(p)) for p in files]
    digest = hashlib.sha256(json.dumps([str(folder), signature]).encode()).hexdigest()[:20]
    target = Path(_CACHE.name) / digest / (project.name + "_detect.zip")
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for p in files:
                archive.write(p, "detect/" + str(p.relative_to(folder)))
        temporary.replace(target)
    return str(target)


def table_html(records, selected=None):
    if not records:
        return '<div class="records-empty"><strong>没有找到记录</strong><p>可调整搜索和模型筛选，或在采集页完成一次记录后刷新。</p></div>'
    output = ['<table class="records-table" aria-label="历史采集记录"><thead><tr>']
    output.extend(f'<th scope="col">{label}</th>' for label in ["时间", "对象 ID", "来源", "模型", "检测帧", "时长"])
    output.append('</tr></thead><tbody>')
    for row in records:
        active = row['project_name'] == selected
        output.append(f'<tr class="records-row" data-project="{esc(row["project_name"])}" tabindex="0" aria-selected="{str(active).lower()}">')
        for value in [row['timestamp'], row['sample_id'], row['source'], model_label(row['model_name']), row['detection_frames'], row['duration_str']]:
            output.append(f'<td title="{esc(value)}">{esc(value)}</td>')
        output.append('</tr>')
    output.append('</tbody></table>')
    return ''.join(output)


def detail_html(record=None, active=False):
    if record is None:
        return '<div class="records-unselected"><h2>未选中</h2><p>选择左侧记录，查看检测画面和详细信息。</p></div>'
    r = record
    preview = ''.join(f'<img src="{image}" alt="记录画面 {i+1}" loading="lazy">' for i, image in enumerate(r['thumbnails']))
    preview += '<div class="records-thumb-empty">无预览</div>' * (6 - len(r['thumbnails']))
    info = [("模型", model_label(r['model_name'])), ("置信度阈值", f"{r['confidence']:.2f}" if r['confidence'] is not None else "未记录"),
            ("有目标的帧", f"{r['has_targets_frames']} / {r['total_frames']}"), ("代码版本", r['git_version'])]
    fields = ''.join(f'<dt>{esc(k)}</dt><dd>{esc(v)}</dd>' for k, v in info)
    notes = f'<div class="records-notes"><span>备注</span><p>{esc(r["notes"])}</p></div>' if r['notes'] else ''
    message = '正在记录，停止后可导出。' if active else '打开回看将从原始来源开始播放并重新检测，原记录保持不变。' if r['replay_available'] else '原始来源已不可用，仍可查看已保存画面和导出记录。'
    if r['missing_detections']:
        message += ' 检测结果文件缺失。'
    if r['invalid_rows']:
        message += f' 已跳过 {r["invalid_rows"]} 行损坏的检测结果。'
    return (f'<div class="records-detail-heading"><h2>{esc(r["sample_id"])}</h2>'
            f'<p>{esc(r["started_at"])} · {r["total_frames"]} 帧</p></div>'
            f'<div class="records-thumbnails">{preview}</div><div class="records-info-card"><dl>{fields}</dl></div>'
            f'{notes}<p class="records-detail-hint">{esc(message)}</p>')


TABLE_JS = """
if (!element.dataset.recordsReady) {
  element.dataset.recordsReady = '1';
  const select = event => {
    const row = event.target.closest('.records-row');
    if (!row || !element.contains(row)) return;
    if (event.type === 'keydown' && !['Enter', ' '].includes(event.key)) return;
    if (event.type === 'keydown') event.preventDefault();
    trigger('select_record', {project_name: row.dataset.project});
  };
  element.addEventListener('click', select);
  element.addEventListener('keydown', select);
}
"""
