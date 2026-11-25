"""触觉感知与检测工作台：外壳、采集预览与模型结果展示。"""

import html
import logging
import os
import sys
from functools import partial
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# 必须先于 OpenCV 导入设置。
os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")

import cv2
import gradio as gr
import yaml

from app.engine import Engine
from app import reconstruction as recon
from app import records as records_module
from tactile.inference.registry import create_model, list_models
from tactile.io.paths import data_root

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger("tactile.app")
engine = Engine()
CSS = Path(__file__).with_name("workbench.css").read_text(encoding="utf-8")
MODEL_CHOICES = list_models()
PAGES = ("capture", "records", "three_d", "models", "settings")

# 展示元数据独立于推理配置；待接入方向不会加入采集页的模型选项。
MODEL_METADATA = {
    "neu_det_yolo26n": {
        "display_name": "NEU-DET YOLO26n", "status": "ready",
        "description": "开源检测模型，用来验证整条数据流。mAP50 0.746。",
        "input_text": "单帧图像", "input_detail": "不需要力",
        "output_text": "检测框", "output_detail": "类别、置信度",
    },
    "biosys_hardness": {
        "display_name": "BioSyS 硬度", "status": "pending",
        "description": "组内共享的硬度感知模型，橡胶圈回归用它的数值输出。",
        "input_text": "三帧图像", "input_detail": "每帧配法向力",
        "output_text": "力学数值", "output_detail": "换算为硬度",
    },
    "fruit_ripeness": {
        "display_name": "水果成熟度", "status": "pending",
        "description": "未熟、成熟、过熟三分类。",
        "input_text": "三帧图像", "input_detail": "每帧配法向力",
        "output_text": "类别", "output_detail": "三选一",
    },
    "palpation_anomaly": {
        "display_name": "触诊异常", "status": "pending",
        "description": "判断接触区域下方有没有包埋的硬块。",
        "input_text": "三帧图像", "input_detail": "每帧配法向力",
        "output_text": "有 / 无", "output_detail": "附置信度",
    },
}


def esc(value):
    return html.escape(str(value if value is not None else "—"), quote=True)


def render_model_cards(config_path=None):
    """只读配置生成目录；已就绪表示已接入并配置，不执行模型加载。"""
    path = Path(config_path) if config_path is not None else REPO_ROOT / "configs" / "models.yaml"
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        logger.warning("模型页无法读取配置 %s：%s", path, error)
        config = {}
    configured = config if isinstance(config, dict) else {}
    cards = ['<div class="models-grid">']
    # 新登记但尚无展示元数据的模型也保留在目录中，等待补齐说明与接入状态。
    for name in dict.fromkeys([*MODEL_METADATA, *configured]):
        meta = MODEL_METADATA.get(name, {
            "display_name": str(name), "status": "pending",
            "description": "已在模型配置中登记，展示说明待补充。",
            "input_text": "输入待补充", "input_detail": "", "output_text": "输出待补充", "output_detail": "",
        })
        ready = name in configured and isinstance(configured[name], dict) and meta["status"] == "ready"
        status_class, status_text = ("ok", "已就绪") if ready else ("warn", "待接入")
        cards.append(
            f'<article class="model-card" data-model="{esc(name)}">'
            f'<h3>{esc(meta["display_name"])}</h3><span class="chip {status_class}">{status_text}</span>'
            f'<p>{esc(meta["description"])}</p><div class="model-io">'
            f'<div><span class="sr-only">输入：</span>{esc(meta["input_text"])}<small>{esc(meta["input_detail"])}</small></div>'
            '<svg viewBox="0 0 18 18" aria-hidden="true"><path d="M3 9h12M11 5l4 4-4 4"/></svg>'
            f'<div><span class="sr-only">输出：</span>{esc(meta["output_text"])}<small>{esc(meta["output_detail"])}</small></div>'
            '</div></article>')
    return ''.join(cards) + '</div>'


def duration(seconds):
    total = max(0, int(seconds or 0))
    return "{:02d}:{:02d}".format(total // 60, total % 60)


def replay_choices(root=None):
    """只列出引擎能直接打开的目录或视频，不把上层数据集目录当作来源。"""
    root = Path(root or data_root())
    choices = []
    extensions = {".avi", ".mp4", ".mov", ".mkv"}
    images = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    for name in ("raw", "reference"):
        base = root / name
        if not base.is_dir():
            continue
        for current, dirs, filenames in os.walk(base):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            folder = Path(current)
            files = [folder / name for name in sorted(filenames)]
            videos = [p for p in files if p.suffix.lower() in extensions]
            # 有标准扫描视频时选目录，便于引擎读取旁边的 meta.yaml。
            if any(p.name in {"video.avi", "gelsight.avi"} for p in videos):
                choices.append((str(folder.relative_to(root)), str(folder)))
                dirs[:] = []
            elif videos:
                choices.extend((str(p.relative_to(root)), str(p)) for p in videos)
            elif any(p.suffix.lower() in images for p in files):
                choices.append((str(folder.relative_to(root)), str(folder)))
                dirs[:] = []
    return choices


def model_hint(name):
    try:
        model = create_model(name)
        frames = "单帧输入" if model.n_frames == 1 else "{} 帧输入".format(model.n_frames)
        return '<span class="chip">{}</span><span class="chip">输出检测框</span>{}'.format(
            frames, '<span class="chip warn">需要接触力</span>' if model.needs_force else "")
    except Exception as error:
        return '<span class="subtle">模型配置错误：{}</span>'.format(esc(error))


def simulated_force(t):
    """与 v0.7 效果图一致的演示信号，不能作为真实传感器输出。"""
    def smoothstep(a, b, x):
        x = max(0, min(1, (x - a) / (b - a)))
        return x * x * (3 - 2 * x)
    return 2.31 * smoothstep(.10, .36, t) * (1 - smoothstep(.62, .88, t))


def result_panel(state, force=False):
    result = state.get("result")
    confidence = None
    if result is None:
        headline, detail = "等待检测", "打开数据后显示模型结果"
    elif result.boxes:
        best = max(result.boxes, key=lambda box: box.confidence)
        headline, confidence = esc(best.label), float(best.confidence)
        detail = "这一帧检出 {} 个目标，这里显示置信度最高的那个。全部目标见右侧列表。".format(len(result.boxes))
    elif result.label is not None:
        headline, confidence, detail = esc(result.label), result.confidence, "整体分类结果"
    elif result.value is not None:
        headline = "{} <small>{}</small>".format(esc(result.value), esc(result.value_unit or ""))
        detail, confidence = "回归结果", result.confidence
    else:
        headline, detail = "未检出目标", "当前帧没有达到阈值的目标"
    meter = '<div class="confidence"><span>置信度</span><div class="meter"></div><b>—</b></div>'
    if confidence is not None:
        confidence = max(0.0, min(1.0, float(confidence)))
        meter = ('<div class="confidence"><span>置信度</span><div class="meter"><i style="width:{:.1f}%"></i></div>'
                 '<b>{:.2f}</b></div>').format(confidence * 100, confidence)
    scale = state.get("mm_per_px")
    factor, unit = (float(scale), "mm") if scale else (1, "px")
    rows = []
    if result:
        for index, box in enumerate(result.boxes):
            x1, y1, x2, y2 = [float(v) for v in box.xyxy]
            rows.append('<tr><td><i class="sw{}"></i>{}</td><td class="r">{:.2f}</td>'
                        '<td class="r">{:.1f} × {:.1f}</td><td class="r">({:.1f}, {:.1f})</td></tr>'.format(
                            " b2" if index else "", esc(box.label), box.confidence,
                            (x2 - x1) * factor, (y2 - y1) * factor,
                            (x1 + x2) * factor / 2, (y1 + y2) * factor / 2))
    empty = "尚无目标" if result is None or result.boxes else "当前模型不输出目标框"
    if result is not None and result.label is None and result.value is None and not result.boxes:
        empty = "未检出目标"
    table = ('<table><thead><tr><th>类别</th><th class="r">置信度</th><th class="r">尺寸 {0}</th><th class="r">位置 {0}</th></tr></thead>'
             '<tbody>{1}</tbody></table>').format(unit, "".join(rows)) if rows else '<p class="subtle">{}</p>'.format(empty)
    calibration = "" if scale else '<span class="subtle calibration">未提供物理标定，使用像素坐标</span>'
    if scale and not state.get("scale_verified"):
        calibration = '<span class="subtle calibration">物理尺度待核验</span>'
    hardness = ('<section class="hard"><h2>硬度</h2><div class="big">— <small>MPa</small></div>'
                '<p class="subtle">当前法向力 2.31 N · 模拟数据<br>模型待接入</p></section>') if force else ""
    return ('<div class="judge"><section class="verdict"><h2>检测结果</h2>'
            '<div class="headline" tabindex="0">{}<span class="tip" role="tooltip">{}</span></div>{}</section>{}'
            '<section class="targets"><h2>目标列表</h2><div class="table-scroll">{}</div>{}</section></div>').format(
                headline, esc(detail), meter, hardness, table, calibration)


def record_panel(state):
    path = state.get("project_dir") or "—"
    recorded = bool(state.get("recorded_frames") or state.get("recording"))
    parts = Path(path).parts
    relative = str(Path(*parts[parts.index("projects"):])) if "projects" in parts else Path(path).name
    return ('<div class="session"><h2>本次记录</h2><dl class="kv">'
            '<dt>已记录帧</dt><dd>{}</dd><dt>时长</dt><dd>{}</dd>'
            '<dt>保存位置</dt><dd class="session-path" title="{}">{}</dd></dl></div>').format(
                state.get("recorded_frames", 0) if recorded else "—",
                duration(state.get("record_duration_s")) if recorded else "—",
                esc(path) if recorded else "", esc(relative) if recorded else "—")


def curve_panel(enabled, state):
    if not enabled:
        return ""
    points = [(i * 5, 130 * (1 - simulated_force(i / 200) / 3.2)) for i in range(201)]
    path = " ".join(("M" if i == 0 else "L") + "{:.2f},{:.2f}".format(x, y)
                    for i, (x, y) in enumerate(points))
    grid = " ".join("M0,{:.3f}H1000".format(130 * (1 - f / 3.2)) for f in range(4))
    y_labels = ''.join('<span class="ytick" style="bottom:{:.3f}%">{} N</span>'.format(f / 3.2 * 100, f) for f in range(4))
    x_labels = ''.join('<span class="xtick" style="left:{:.3f}%">{} s</span>'.format(t / 48.4 * 100, t) for t in (0, 10, 20, 30, 40))
    dots = ''.join('<i class="force-dot" style="left:{:.2f}%;bottom:{:.2f}%"></i>'.format(
        t * 100, simulated_force(t) / 3.2 * 100) for t in (.18, .25, .34))
    return ('<div class="tl"><div class="tlhead"><b>接触力</b><span class="chip warn">模拟数据，力传感器待接入</span>'
            '<div class="legend"><span><i></i>送入模型的三帧</span><span>当前 2.31 N</span></div></div>'
            '<div class="force-body"><div class="force-plot"><svg viewBox="0 0 1000 130" preserveAspectRatio="none" aria-label="模拟接触力曲线">'
            '<path d="{}" class="chart-grid"/><path d="{} L1000,130 L0,130 Z" class="force-fill"/>'
            '<path d="{}" class="force-line"/><path d="M495.46,0 V130" class="force-current"/>'
            '</svg>{}{}{}</div></div></div>').format(grid, path, path, y_labels, x_labels, dots)


def topbar(state):
    connected = state.get("connected")
    source = os.path.basename(state.get("source_path") or "") if connected else "未连接"
    source = "实时设备" if connected and state.get("source_kind") == "实时" else source
    recording = state.get("recording")
    badge = ('<span class="pill rec"><i class="dot"></i>记录中 {}</span>'.format(duration(state.get("record_duration_s")))) if recording else ""
    return ('<header class="top"><div class="brand"><svg viewBox="0 0 26 26" aria-hidden="true">'
            '<rect x="2" y="17" width="22" height="6" rx="3" fill="#141413"/>'
            '<path d="M5 17c2-6 5-9 8-9s6 3 8 9z" fill="#D97757"/></svg></div>'
            '<strong class="appname">触觉感知与检测</strong><div class="context"><span class="pill"><b>{}</b>第 {} 次接触</span>'
            '<span class="pill"><i class="dot {}"></i>{} · {}</span><span class="pill">{} · 阈值 {:.2f}</span></div>{}</header>').format(
                esc(state.get("sample_id")), esc(state.get("contact_index", 1)), "" if connected else "idle",
                esc(state.get("source_kind") or "回放"), esc(source), esc(state.get("model_name") or "未加载模型"),
                state.get("confidence", .25), badge)


def statusbar(state):
    ms = "—" if state.get("inference_ms") is None else "{:.0f} ms".format(state["inference_ms"])
    skipped = state.get("skipped_frames", "—")  # 引擎未统计跳帧时不伪造 0。
    message = state.get("error") or state.get("warning")
    return ('<footer class="status"><span>采集 <b>{:.1f}</b> 帧/秒</span><span>推理 <b>{}</b></span>'
            '<span>跳过 <b>{}</b> 帧</span><span class="path" title="{}">数据目录 {}</span>'
            '<span class="error">{}</span><span>版本 {}</span></footer>').format(
                state.get("fps", 0), ms, esc(skipped), esc(data_root()), esc(data_root()),
                esc(message) if message else "", esc(state.get("version")))


def image_label(state, detected=False):
    size = state.get("image_size") or (320, 240)
    info = "推理 —" if state.get("inference_ms") is None else "推理 {:.0f} ms".format(state["inference_ms"])
    if not detected:
        index = state.get("frame_index", -1)
        info = "帧 {}".format(index) if index >= 0 else "等待图像"
    return ('<div class="image-overlay" data-width="{}" data-height="{}"><div class="vlabel">'
            '<span class="k">{}</span><span>{}</span></div><span class="zoominfo">{}×{} · 适应</span></div>').format(
                *size, "模型检测图" if detected else "触觉原图", info, *size)


def frame_panel(state):
    index = state.get("frame_index", -1)
    info = "帧 {}".format(index) if index >= 0 else "等待图像"
    resolution = "×".join(map(str, state["image_size"])) if state.get("image_size") else ""
    return '<div class="frame-info"><span>{}</span><span class="resolution">{}</span>{}</div>'.format(
        info, resolution, '<span>回放结束</span>' if state.get("status") == "回放结束" else "")


# 只测量显示尺寸，不参与采集或模型状态。标签、比例尺与图像使用同一缩放容器。
FIT_IMAGES_JS = """
const stage = document.getElementById('images');
if (stage && !stage.dataset.fitReady) {
  stage.dataset.fitReady = '1';
  let pending = false;
  const fit = () => {
    pending = false;
    const panels = [...stage.children].filter(p => p.id?.endsWith('-panel') && getComputedStyle(p).display !== 'none');
    if (!panels.length) return;
    const meta = stage.querySelector('.image-overlay');
    const w = Number(meta?.dataset.width) || 320, h = Number(meta?.dataset.height) || 240;
    const zoom = Math.max(0, Math.min((stage.clientWidth - 12 - 6 * (panels.length - 1)) / panels.length / w, (stage.clientHeight - 12) / h));
    panels.forEach(p => {
      p.style.setProperty('--frame-w', Math.floor(w * zoom) + 'px');
      p.style.setProperty('--frame-h', Math.floor(h * zoom) + 'px');
      const label = p.querySelector('.zoominfo'), text = `${w}×${h} · ${zoom.toFixed(1)}×`;
      if (label && label.textContent !== text) label.textContent = text;
    });
  };
  const requestFit = () => { if (!pending) { pending = true; requestAnimationFrame(fit); } };
  new ResizeObserver(requestFit).observe(stage);
  new MutationObserver(requestFit).observe(stage, {childList: true, subtree: true, attributes: true, attributeFilter: ['src', 'class', 'data-width', 'data-height']});
  stage.addEventListener('load', requestFit, true);
  requestFit();
}
"""


# 保持同一个 Model3D 和相机，仅切换预览容器的显示尺寸。
MESH_FULLSCREEN_HTML = """
<button type="button" class="mesh-fullscreen-toggle" aria-label="全屏显示三维模型"
        aria-pressed="false" title="全屏显示三维模型">
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"
       stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path class="fullscreen-enter" d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"/>
    <path class="fullscreen-exit" d="M3 8h5V3m13 5h-5V3M8 21v-5H3m13 5v-5h5"/>
  </svg>
  <span>全屏</span>
</button>
"""

MESH_FULLSCREEN_JS = """
const stage = document.getElementById('recon-stage');
const button = element.querySelector('.mesh-fullscreen-toggle');
if (stage && button) {
  stage.fullscreenCleanup?.();
  const events = new AbortController();
  const options = {signal: events.signal};
  const isExpanded = () => document.fullscreenElement === stage || stage.classList.contains('recon-expanded');
  const sync = () => {
    const expanded = isExpanded();
    button.setAttribute('aria-pressed', String(expanded));
    button.setAttribute('aria-label', expanded ? '退出三维模型全屏' : '全屏显示三维模型');
    button.title = expanded ? '退出全屏（Esc）' : '全屏显示三维模型';
    button.querySelector('span').textContent = expanded ? '退出全屏' : '全屏';
  };
  button.addEventListener('click', async () => {
    button.disabled = true;
    try {
      if (document.fullscreenElement === stage) {
        await document.exitFullscreen();
      } else if (stage.classList.contains('recon-expanded')) {
        stage.classList.remove('recon-expanded');
      } else {
        try {
          await stage.requestFullscreen();
        } catch {
          // 嵌入式浏览器禁用原生全屏时，使用页面内全屏。
          stage.classList.add('recon-expanded');
        }
      }
    } finally {
      button.disabled = false;
      sync();
    }
  }, options);
  document.addEventListener('fullscreenchange', sync, options);
  document.addEventListener('keydown', event => {
    if (event.key !== 'Escape') return;
    if (document.fullscreenElement === stage) {
      document.exitFullscreen().catch(sync);
    } else if (stage.classList.contains('recon-expanded')) {
      stage.classList.remove('recon-expanded');
      sync();
      button.focus({preventScroll: true});
    }
  }, options);
  // Babylon 监听窗口 resize；容器尺寸变化时通知它，保留相机状态。
  let frame;
  const observer = new ResizeObserver(() => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
  });
  observer.observe(stage);
  stage.fullscreenCleanup = () => {
    events.abort();
    observer.disconnect();
    cancelAnimationFrame(frame);
  };
  sync();
}
"""


def preview_image(image, state):
    """比例尺只画在展示副本，推理与存盘图像保持原样。"""
    if image is None:
        return None
    image = image.copy()
    scale = state.get("mm_per_px")
    size = state.get("image_size")
    if scale and size:
        height, width = image.shape[:2]
        length = round(5 / scale * width / size[0])
        if length < width - 32 and height > 50:
            x, y = 14, height - 15
            cv2.line(image, (x, y), (x + length, y), (255, 255, 255), 2, cv2.LINE_AA)
            for end in (x, x + length):
                cv2.line(image, (end, y - 3), (end, y + 3), (255, 255, 255), 1)
            cv2.putText(image, "5 mm", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def values(state, force=False):
    """用组件字典更新，避免输出列表数量或顺序不匹配。"""
    connected, recording = bool(state.get("connected")), bool(state.get("recording"))
    ready = connected and state.get("source_active", True)
    result = {
        original: preview_image(state.get("image"), state), detected: preview_image(state.get("annotated"), state),
        verdict: result_panel(state, force), session: record_panel(state), curve: curve_panel(force, state),
        top: topbar(state), bottom: statusbar(state),
        original_label: image_label(state), detected_label: image_label(state, True),
        connect: gr.update(interactive=not recording), start: gr.update(interactive=ready and not recording, visible=not recording),
        stop: gr.update(interactive=recording, visible=recording),
        disconnect: gr.update(interactive=connected),
        export: gr.update(interactive=state.get("recorded_frames", 0) > 0 and not recording),
        frame_info: frame_panel(state),
    }
    for component in (source_kind, replay, source_path, camera_index, model, sample, contact, notes, force_enabled):
        result[component] = gr.update(interactive=not recording)
    return result


def refresh(force, last_notice):
    state = engine.snapshot()
    notice = state.get("error") or state.get("warning") or ""
    if notice and notice != last_notice:
        gr.Warning(notice)
    result = values(state, force)
    result[notice_state] = notice
    return result


def connect_click(kind, path, name, threshold, object_id, index, remark, camera, force):
    state = engine.connect(kind, path or "", object_id or "", name, threshold, int(camera or 0), index, remark)
    result = values(state, force)
    if state.get("error"):
        gr.Warning(state["error"])
    else:
        result[properties] = gr.update(open=False)
    return result


def export_click():
    try:
        path = engine.export_zip()
        gr.Info("导出完成，可下载 ZIP")
        return gr.update(value=path, visible=True)
    except Exception as error:
        logger.exception("导出失败")
        gr.Warning("导出失败：{}".format(error))
        return gr.update(value=None, visible=False)


def source_change(kind):
    live = kind == "实时"
    return {replay: gr.update(visible=not live), source_path: gr.update(visible=not live),
            camera_index: gr.update(visible=live), connect: gr.update(value="连接设备并收起面板" if live else "打开数据并收起面板")}


def navigate(page):
    updates = {component: gr.update(visible=key == page) for key, component in pages.items()}
    updates.update({button: gr.update(variant="primary" if key == page else "secondary") for key, button in nav.items()})
    return updates


def html_component(value="", **kwargs):
    # Gradio 6 HTML 组件有独立样式作用域，模板 CSS 同时用于卡片内部。
    return gr.HTML(value, css_template=CSS, apply_default_css=False, **kwargs)


def reconstruction_selection(name):
    mesh, title, stats, placeholder, download = recon.select_project(name)
    return mesh, title, stats, placeholder, gr.update(value=download, visible=bool(download)), name


def refresh_reconstruction(selected, query, status):
    choices, selected, count, hint = recon.project_listing(selected, query, status)
    return (gr.update(choices=choices, value=selected), count, hint, *reconstruction_selection(selected))


def refresh_raw(selected):
    choices, selected, hint = recon.raw_listing(selected)
    return {raw_list: gr.update(choices=choices, value=selected), raw_selected: selected, raw_hint: hint}


def select_raw(name, task_state):
    active = engine.reconstruction_tasks.active_task()
    if active and active["input_dir"] != str(Path(data_root()) / "raw" / str(name)):
        gr.Warning("请等待当前任务完成，或先停止任务")
        return refresh_raw(Path(active["input_dir"]).name)
    scan = next((scan for scan in recon.list_raw_scans() if scan["name"] == name), None)
    result = {raw_selected: name, scan_info: recon.scan_info_html(name),
              rebuild_control: gr.update(visible=bool(scan)),
              rebuild_name: recon.suggested_project_name(name), rebuild_notice: "",
              rebuild_start: gr.update(interactive=bool(scan and not scan["error"] and not active)),
              recon_detail: gr.update(elem_classes=["recon-hidden"] if scan else [])}
    if active:
        result.update(task_updates(active, task_state))
    else:
        result.update({rebuild_progress_area: gr.update(visible=False), rebuild_state: {},
                       rebuild_logs_accordion: gr.update(open=True)})
    return result


def select_project_with_raw(name):
    result = dict(zip(recon_selection_outputs, reconstruction_selection(name)))
    project = next((p for p in recon.list_projects() if p["name"] == name), None)
    raw_name = Path(project["raw"]).name if project and project.get("raw") else name
    result.update(refresh_raw(raw_name))
    result.update({scan_info: recon.scan_info_html(raw_name), rebuild_name: recon.suggested_project_name(raw_name),
                   rebuild_control: gr.update(visible=False), recon_detail: gr.update(elem_classes=[])})
    return result


def task_updates(task, state):
    active = task["status"] in {"pending", "running", "cancelling"}
    terminal = task["status"] in {"completed", "failed", "cancelled"}
    result = {rebuild_state: {"task_id": task["task_id"], "handled": terminal},
              rebuild_progress: recon.progress_html(task), rebuild_progress_area: gr.update(visible=True),
              rebuild_logs: "\n".join(task["logs"]), rebuild_timer: gr.update(active=active),
              rebuild_start: gr.update(interactive=not active, value="正在重建…" if active else "开始重建"),
              rebuild_stop: gr.update(visible=active, interactive=task["status"] != "cancelling"),
              rebuild_retry: gr.update(visible=task["status"] in {"failed", "cancelled"}),
              rebuild_clear: gr.update(visible=not active),
              rebuild_name: gr.update(interactive=not active), rebuild_config: gr.update(interactive=not active),
              raw_list: gr.update(interactive=not active),
              rebuild_log_download: gr.update(value=task["log_path"] if Path(task["log_path"]).is_file() else None),
              rebuild_notice: ""}
    if terminal and not (state or {}).get("handled"):
        result.update(refresh_raw(Path(task["input_dir"]).name))
        result[raw_list]["interactive"] = True
        if task["status"] == "completed":
            result.update(dict(zip(recon_list_outputs, refresh_reconstruction(task["project_name"], "", "全部项目"))))
            result.update({recon_search: "", recon_filter: "全部项目", rebuild_control: gr.update(visible=False),
                           recon_detail: gr.update(elem_classes=[]), rebuild_logs_accordion: gr.update(open=False),
                           raw_tabs: gr.update(selected="projects")})
            gr.Info("重建完成，已自动加载三维网格")
        else:
            result[rebuild_control] = gr.update(visible=True)
            result[rebuild_name] = gr.update(value=recon.suggested_project_name(task["project_name"]), interactive=True)
            result[rebuild_notice] = "重试将使用新的项目名称，上一任务的日志和部分结果保留。"
    return result


def start_rebuild(name, config, raw_name, state):
    try:
        if (state or {}).get("task_id"):
            old = engine.reconstruction_progress(state["task_id"])
            if old["status"] in {"pending", "running", "cancelling"}:
                return task_updates(old, state)
        task = engine.start_reconstruction(str(Path(data_root()) / "raw" / str(raw_name)), name, config)
        result = task_updates(task, {})
        listing = refresh_raw(raw_name)
        listing[raw_list]["interactive"] = False
        result.update(listing)
        result.update({rebuild_control: gr.update(visible=True), recon_detail: gr.update(elem_classes=["recon-hidden"]),
                       rebuild_logs_accordion: gr.update(open=True)})
        return result
    except (ValueError, OSError, KeyError) as error:
        return {rebuild_notice: f"启动失败：{error}"}


def poll_rebuild(state):
    if not (state or {}).get("task_id") or state.get("handled"):
        return {}
    try:
        return task_updates(engine.reconstruction_progress(state["task_id"]), state)
    except KeyError:
        return {rebuild_timer: gr.update(active=False), rebuild_notice: "任务已不存在，请重新选择原始数据", rebuild_state: {}}


def stop_rebuild(state):
    if not (state or {}).get("task_id"):
        return {}
    return task_updates(engine.stop_reconstruction(state["task_id"]), state)


def clear_rebuild(state):
    if (state or {}).get("task_id") and engine.reconstruction_progress(state["task_id"])["status"] in {"pending", "running", "cancelling"}:
        return {}
    return {rebuild_state: {}, rebuild_progress_area: gr.update(visible=False), rebuild_timer: gr.update(active=False),
            rebuild_control: gr.update(visible=False), recon_detail: gr.update(elem_classes=[]), rebuild_notice: ""}


def load_rebuild(selected):
    result = refresh_raw(selected)
    active = engine.reconstruction_tasks.active_task()
    if active:
        raw_name = Path(active["input_dir"]).name
        result.update(refresh_raw(raw_name))
        result.update({scan_info: recon.scan_info_html(raw_name), rebuild_name: active["project_name"],
                       rebuild_config: Path(active["config"]).name, rebuild_control: gr.update(visible=True),
                       recon_detail: gr.update(elem_classes=["recon-hidden"])})
        updates = task_updates(active, {})
        listing = result[raw_list] | updates[raw_list]
        result.update(updates)
        result[raw_list] = listing
        result[rebuild_name] = gr.update(value=active["project_name"], interactive=False)
        result[rebuild_config] = gr.update(value=Path(active["config"]).name, interactive=False)
    return result


def records_detail_updates(selected):
    detail = records_module.get_record_detail(selected) if selected else None
    state = engine.snapshot()
    active = bool(detail and state.get("recording") and state.get("project_dir") == detail["path"])
    archive = None
    notice = ""
    if detail and not active:
        try:
            archive = records_module.export_record(selected)
        except (OSError, ValueError) as error:
            notice = "导出准备失败：" + str(error)
    playable = bool(detail and detail["replay_available"] and detail["model_name"] in MODEL_CHOICES)
    if detail and detail["model_name"] not in MODEL_CHOICES:
        notice = "该记录的模型尚未配置，可以查看画面和导出 ZIP。"
    return {records_detail: records_module.detail_html(detail, active),
            records_open_replay: gr.update(interactive=playable and not state.get("recording")),
            records_export_zip: gr.update(value=archive, interactive=bool(archive)),
            records_export_selected: gr.update(value=archive, interactive=bool(archive)),
            records_notice: notice}


def refresh_records(selected, query, model_filter):
    rows = records_module.list_records()
    models = list(dict.fromkeys(MODEL_CHOICES + [r["model_name"] for r in rows if r["model_name"]]))
    model_filter = model_filter if model_filter in models else "全部模型"
    filtered = records_module.search_and_filter_records(rows, query, model_filter)
    selected = selected if any(r["project_name"] == selected for r in filtered) else None
    result = {records_table: records_module.table_html(filtered, selected), records_selected: selected,
              records_model_filter: gr.update(choices=["全部模型"] + models, value=model_filter),
              records_count: f'<div class="records-count">共 {len(rows)} 条记录 · 当前显示 {len(filtered)} 条</div>'}
    result.update(records_detail_updates(selected))
    return result


def select_record(selected, query, model_filter, event: gr.EventData):
    name = event._data.get("project_name") if isinstance(event._data, dict) else None
    visible = records_module.search_and_filter_records(records_module.list_records(), query, model_filter)
    if any(r["project_name"] == name for r in visible):
        selected = name
    return refresh_records(selected, query, model_filter)


def open_record_replay(selected, force):
    if engine.snapshot().get("recording"):
        return {records_notice: "请先停止当前记录，再打开回看。"}
    detail = records_module.get_record_detail(selected)
    if not detail or not detail["replay_available"]:
        return {records_notice: "原始来源已不可用，请刷新列表；仍可查看保存的画面和导出记录。"}
    if detail["model_name"] not in MODEL_CHOICES:
        return {records_notice: "该记录的模型尚未配置，无法打开回看。"}
    threshold = max(.1, min(.99, detail["confidence"] if detail["confidence"] is not None else .25))
    try:
        index = max(1, int(detail["contact_index"] or 1))
    except (ValueError, TypeError):
        index = 1
    state = engine.connect("回放", detail["source_path"], detail["sample_id"], detail["model_name"],
                           threshold, contact_index=index, notes=detail["notes"])
    if state.get("error"):
        return {records_notice: "打开回看失败：" + state["error"]}
    choices = replay_choices()
    if not any(path == detail["source_path"] for _, path in choices):
        choices.append((Path(detail["source_path"]).name, detail["source_path"]))
    result = values(state, force) | navigate("capture") | source_change("回放")
    result.update({source_kind: gr.update(value="回放", interactive=True),
                   replay: gr.update(choices=choices, value=detail["source_path"], visible=True, interactive=True),
                   source_path: gr.update(value=detail["source_path"], visible=True, interactive=True),
                   model: gr.update(value=detail["model_name"], interactive=True), confidence: threshold,
                   sample: gr.update(value=detail["sample_id"], interactive=True),
                   contact: gr.update(value=index, interactive=True), notes: gr.update(value=detail["notes"], interactive=True),
                   hint: model_hint(detail["model_name"]), properties: gr.update(open=False), records_notice: ""})
    return result


initial = engine.snapshot()
with gr.Blocks(title="触觉感知与检测", analytics_enabled=False, fill_width=True) as demo:
    notice_state = gr.State("")
    records_selected = gr.State(None)
    recon_selected = gr.State(None)
    raw_selected = gr.State(None)
    rebuild_state = gr.State({})
    rebuild_timer = gr.Timer(.5, active=False)
    with gr.Column(elem_id="app-shell"):
        top = html_component(topbar(initial), elem_id="topbar")
        with gr.Row(elem_id="workspace"):
            with gr.Column(elem_id="nav", scale=0, min_width=64):
                nav = {key: gr.Button(label, variant="primary" if key == "capture" else "secondary", size="sm", min_width=48, elem_id="nav-" + key)
                       for key, label in zip(PAGES, ("采集检测", "记录", "三维重建", "模型", "设置"))}
            with gr.Column(elem_id="content", min_width=0):
                with gr.Column(elem_id="capture-page") as capture_page:
                    with gr.Row(elem_id="capture-layout"):
                        with gr.Accordion("采集属性", open=True, elem_id="properties") as properties:
                            with gr.Column(elem_classes="property-section"):
                                html_component('<h2>数据来源</h2>')
                                source_kind = gr.Radio(["实时", "回放"], value="回放", show_label=False, container=False, elem_id="source-kind")
                                choices = replay_choices()
                                replay = gr.Dropdown(choices=choices, value=None, label="回放数据", filterable=True)
                                source_path = gr.Textbox(label="回放路径", placeholder="选择上方数据，或输入路径")
                                camera_index = gr.Number(label="摄像头编号", value=0, precision=0, minimum=0, visible=False)
                                force_enabled = gr.Checkbox(label="数据包含接触力", value=False, elem_id="force-enabled")
                                html_component('<p class="subtle force-help">勾上后显示力曲线和硬度数值</p>')
                            with gr.Column(elem_classes="property-section"):
                                html_component('<h2>模型</h2>')
                                model = gr.Dropdown(choices=MODEL_CHOICES, value=MODEL_CHOICES[0] if MODEL_CHOICES else None, show_label=False, container=False)
                                hint = html_component(model_hint(MODEL_CHOICES[0]) if MODEL_CHOICES else "尚未配置模型", elem_classes="model-hint")
                                confidence = gr.Slider(.1, .99, value=.25, step=.01, label="置信度阈值", elem_id="confidence-threshold")
                            with gr.Column(elem_classes="property-section sample-section"):
                                html_component('<h2>样本信息</h2>')
                                with gr.Row(elem_id="sample-fields"):
                                    sample = gr.Textbox(label="对象 ID", placeholder="例如 R03", min_width=0)
                                    contact = gr.Number(label="接触序号", value=1, precision=0, minimum=1, min_width=0)
                                notes = gr.Textbox(label="备注", lines=1, placeholder="加载条件、环境等")
                            connect = gr.Button("打开数据并收起面板", variant="primary", size="md", elem_id="connect-data")
                        with gr.Column(elem_id="work-area", min_width=0):
                            with gr.Row(elem_id="toolbar"):
                                start = gr.Button("开始记录", variant="secondary", interactive=False, size="sm", scale=0, min_width=100, elem_id="start-record")
                                stop = gr.Button("停止记录", variant="stop", visible=False, interactive=False, size="sm", scale=0, min_width=100, elem_id="stop-record")
                                disconnect = gr.Button("断开", interactive=False, size="sm", scale=0, min_width=64)
                                html_component('<div class="sep"></div>', elem_classes="toolbar-sep", scale=0, min_width=1)
                                frame_info = html_component(frame_panel(initial), scale=1, min_width=0)
                                view = gr.Radio(["双图", "只看检测图"], value="双图", show_label=False, container=False, scale=0, min_width=166, elem_id="view-mode")
                            with gr.Row(elem_id="judge-row"):
                                verdict = html_component(result_panel(initial), elem_id="verdict", scale=1)
                                with gr.Row(elem_id="session-card", scale=0):
                                    session = html_component(record_panel(initial), min_width=0, scale=1)
                                    with gr.Column(elem_id="session-buttons", scale=0, min_width=86):
                                        export = gr.Button("导出 ZIP", interactive=False, size="sm", min_width=86)
                                        go_records = gr.Button("去记录页", size="sm", min_width=86)
                                        export_file = gr.DownloadButton("下载 ZIP", visible=False, elem_id="export-download", size="sm", min_width=86, scale=0)
                            with gr.Row(elem_id="images"):
                                with gr.Column(elem_id="original-panel", min_width=0) as original_panel:
                                    original_label = html_component(image_label(initial), elem_classes="image-badges", js_on_load=FIT_IMAGES_JS)
                                    original = gr.Image(type="numpy", interactive=False, show_label=False, container=False,
                                                        buttons=[], elem_id="original-image", height="100%", format="jpeg")
                                with gr.Column(elem_id="detected-panel", min_width=0):
                                    detected_label = html_component(image_label(initial, True), elem_classes="image-badges")
                                    detected = gr.Image(type="numpy", interactive=False, show_label=False, container=False,
                                                        buttons=[], elem_id="detected-image", height="100%", format="jpeg")
                            curve = html_component("", elem_id="curve")
                pages = {"capture": capture_page}
                with gr.Column(visible=False, elem_id="three-d-page") as three_d_page:
                    html_component('<div class="recon-page-heading"><h1>三维重建</h1><p>选择原始扫描，重建并探索触觉表面</p></div>')
                    with gr.Row(elem_id="recon-layout"):
                        with gr.Column(scale=3, min_width=230, elem_id="recon-sidebar"):
                            with gr.Tabs(selected="raw", elem_id="recon-tabs") as raw_tabs:
                                with gr.Tab("原始数据", id="raw", elem_id="raw-tab"):
                                    with gr.Row(elem_classes="raw-heading"):
                                        html_component('<h2>扫描数据</h2>')
                                        raw_refresh = gr.Button("刷新数据", size="sm", min_width=72, scale=0)
                                    raw_hint = html_component()
                                    raw_list = gr.Radio(choices=[], value=None, show_label=False, container=False, elem_id="raw-scan-list")
                                with gr.Tab("项目列表", id="projects", elem_id="projects-tab"):
                                    with gr.Row(elem_id="recon-list-heading"):
                                        html_component('<h2>项目列表</h2>')
                                        recon_refresh = gr.Button("刷新列表", size="sm", min_width=72, scale=0)
                                    recon_count = html_component(elem_id="recon-count")
                                    recon_search = gr.Textbox(placeholder="搜索项目名称…", show_label=False, container=False, elem_id="recon-search")
                                    recon_filter = gr.Dropdown(choices=["全部项目", "已完成", "进行中", "原始数据", "失败", "已停止"], value="全部项目", show_label=False, container=False, elem_id="recon-filter", filterable=False)
                                    project_list = gr.Radio(choices=[], value=None, show_label=False, container=False, elem_id="project-list")
                                    recon_list_hint = html_component(elem_id="recon-list-hint")
                        with gr.Column(scale=7, min_width=0, elem_id="recon-workspace"):
                            with gr.Column(visible=False, elem_id="rebuild-control") as rebuild_control:
                                scan_info = html_component()
                                with gr.Row(elem_id="rebuild-options"):
                                    rebuild_name = gr.Textbox(label="项目名称", placeholder="字母、数字或下划线", scale=3, min_width=160, elem_id="rebuild-name")
                                    rebuild_config = gr.Dropdown(choices=recon.config_choices(), value="default.yaml", label="重建配置", filterable=False, scale=2, min_width=140, elem_id="rebuild-config")
                                with gr.Row(elem_id="rebuild-actions"):
                                    rebuild_start = gr.Button("开始重建", variant="primary", scale=0, min_width=130, elem_id="rebuild-start")
                                    rebuild_suggest = gr.Button("生成可用名称", size="sm", scale=0, min_width=110)
                                rebuild_notice = gr.Markdown("", elem_id="rebuild-notice")
                            with gr.Column(visible=False, elem_id="rebuild-progress-area") as rebuild_progress_area:
                                rebuild_progress = html_component(elem_id="rebuild-progress")
                                with gr.Row(elem_id="rebuild-task-actions"):
                                    rebuild_stop = gr.Button("停止重建", visible=False, variant="stop", size="sm", scale=0, min_width=100, elem_id="rebuild-stop")
                                    rebuild_retry = gr.Button("重试", visible=False, size="sm", scale=0, min_width=70, elem_id="rebuild-retry")
                                    rebuild_clear = gr.Button("取消 / 收起进度", visible=False, size="sm", scale=0, min_width=120, elem_id="rebuild-clear")
                                with gr.Accordion("查看实时日志与完整日志", open=True, elem_id="rebuild-logs-accordion") as rebuild_logs_accordion:
                                    rebuild_logs = gr.Textbox(label="实时日志 · 最近 200 行", interactive=False, lines=6, max_lines=6, elem_id="rebuild-logs")
                                    rebuild_log_download = gr.DownloadButton("下载完整日志", size="sm", elem_id="rebuild-log-download")
                            with gr.Column(min_width=0, elem_id="recon-detail") as recon_detail:
                                with gr.Row(elem_id="recon-view-heading"):
                                    recon_title = html_component(recon.project_header())
                                    mesh_download = gr.DownloadButton("下载 PLY", visible=False, size="sm", min_width=88, scale=0)
                                with gr.Column(elem_id="recon-stage", min_width=0):
                                    mesh_viewer = gr.Model3D(label="3D 网格", show_label=False, container=False, interactive=False,
                                                            height=400, clear_color=(.122, .118, .114, 1), elem_id="mesh-viewer")
                                    mesh_placeholder = html_component(recon.empty_view(), elem_id="recon-placeholder")
                                    html_component(MESH_FULLSCREEN_HTML, js_on_load=MESH_FULLSCREEN_JS, elem_id="mesh-fullscreen-control")
                                html_component('<div class="recon-view-help"><span>拖拽旋转 · 滚轮缩放 · 右键平移</span><span>PLY 网格</span></div>')
                                recon_stats = html_component(recon.generate_stats_html(), elem_id="recon-stats-panel")
                pages["three_d"] = three_d_page
                with gr.Row(visible=False, elem_id="records-page") as records_page:
                    with gr.Column(min_width=0, scale=1, elem_id="records-main"):
                        html_component('<div class="records-heading"><h1>记录</h1><p>每次“开始记录”到“停止”存成一条，可以回看、导出。</p></div>')
                        with gr.Row(elem_id="records-tools"):
                            records_search = gr.Textbox(placeholder="搜索对象 ID 或备注", show_label=False, container=False, min_width=130, scale=1, elem_id="records-search")
                            records_model_filter = gr.Dropdown(choices=["全部模型"] + MODEL_CHOICES, value="全部模型", show_label=False, container=False, filterable=False, scale=0, min_width=170, elem_id="records-model-filter")
                            records_refresh = gr.Button("刷新", size="sm", scale=0, min_width=60, elem_id="records-refresh")
                            records_export_selected = gr.DownloadButton("导出所选", interactive=False, size="sm", scale=0, min_width=88, elem_id="records-export-selected")
                        records_count = html_component('<div class="records-count">切换到记录页后读取历史记录</div>', elem_id="records-count")
                        records_table = html_component(records_module.table_html([]), js_on_load=records_module.TABLE_JS, elem_id="records-table")
                    with gr.Column(scale=0, min_width=0, elem_id="records-detail-panel"):
                        records_detail = html_component(records_module.detail_html(), elem_id="records-detail")
                        with gr.Row(elem_id="records-actions"):
                            records_open_replay = gr.Button("打开回看", interactive=False, variant="primary", size="sm", min_width=110, elem_id="records-open-replay")
                            records_export_zip = gr.DownloadButton("导出 ZIP", interactive=False, size="sm", min_width=100, elem_id="records-export-zip")
                        records_notice = gr.Markdown("", elem_id="records-notice")
                pages["records"] = records_page
                with gr.Column(visible=False, elem_id="models-page") as models_page:
                    with gr.Column(min_width=0, elem_id="models-main"):
                        html_component('<div class="models-heading"><h1>模型</h1><p>这里列出已配置模型与待接入方向。各组的模型按统一接口接进来后，会出现在这里和采集页的下拉框里。</p></div>')
                        html_component(render_model_cards(), elem_id="models-cards")
                pages["models"] = models_page
                with gr.Column(visible=False, elem_classes="placeholder-page") as settings_page:
                    gr.Markdown("## 设置")
                    html_component('<div class="empty-page">采集参数当前由 configs/default.yaml 管理。</div>')
                pages["settings"] = settings_page
        bottom = html_component(statusbar(initial), elem_id="statusbar")
        timer = gr.Timer(.25)

    dynamic = [original, detected, verdict, session, curve, top, bottom, connect, start, stop, disconnect,
               export, frame_info, original_label, detected_label, source_kind, replay, source_path, camera_index, model, sample, contact, notes, force_enabled]
    control_event = dict(outputs=dynamic, show_progress="hidden", concurrency_id="controls")
    source_kind.input(source_change, source_kind, [replay, source_path, camera_index, connect], show_progress="hidden")
    replay.input(lambda path: path or "", replay, source_path, show_progress="hidden")
    connect.click(connect_click, [source_kind, source_path, model, confidence, sample, contact, notes, camera_index, force_enabled],
                  outputs=dynamic + [properties], show_progress="minimal", concurrency_id="controls")
    start.click(lambda object_id, index, remark, force: values(engine.start_recording(object_id, index, remark), force),
                [sample, contact, notes, force_enabled], **control_event)
    stop.click(lambda force: values(engine.stop_recording(), force), force_enabled, **control_event)
    disconnect.click(lambda force: values(engine.disconnect(), force), force_enabled, **control_event)
    confidence.input(lambda value, force: values(engine.set_confidence(value), force), [confidence, force_enabled], **control_event)
    model.input(lambda name, force: values(engine.set_model(name), force) | {hint: model_hint(name)},
                [model, force_enabled], outputs=dynamic + [hint], show_progress="minimal", concurrency_id="controls")
    force_enabled.input(lambda force: values(engine.snapshot(), force), force_enabled, **control_event)
    timer.tick(refresh, [force_enabled, notice_state], outputs=dynamic + [notice_state], show_progress="hidden", concurrency_limit=1)
    export.click(export_click, outputs=export_file, show_progress="minimal", concurrency_id="controls")
    view.input(lambda mode: gr.update(visible=mode == "双图"), view, original_panel, show_progress="hidden")
    for key, button in nav.items():
        button.click(partial(navigate, key), outputs=list(pages.values()) + list(nav.values()), show_progress="hidden")
    go_records.click(partial(navigate, "records"), outputs=list(pages.values()) + list(nav.values()), show_progress="hidden")

    records_outputs = [records_table, records_selected, records_model_filter, records_count, records_detail,
                       records_open_replay, records_export_zip, records_export_selected, records_notice]
    records_inputs = [records_selected, records_search, records_model_filter]
    records_event = dict(inputs=records_inputs, outputs=records_outputs, show_progress="hidden", concurrency_id="records")
    records_refresh.click(refresh_records, **records_event)
    # change also handles paste and Chinese input; this Textbox is never updated by outputs.
    records_search.change(refresh_records, trigger_mode="always_last", **records_event)
    records_model_filter.input(refresh_records, **records_event)
    records_table.select_record(select_record, **records_event)
    nav["records"].click(refresh_records, **records_event)
    go_records.click(refresh_records, **records_event)
    records_replay_outputs = list(dict.fromkeys(dynamic + list(pages.values()) + list(nav.values())
                                                + [properties, confidence, hint, records_notice]))
    records_open_replay.click(open_record_replay, inputs=[records_selected, force_enabled], outputs=records_replay_outputs,
                              show_progress="minimal", concurrency_id="controls")

    recon_selection_outputs = [mesh_viewer, recon_title, recon_stats, mesh_placeholder, mesh_download, recon_selected]
    rebuild_outputs = [raw_list, raw_selected, raw_hint, raw_tabs, scan_info, rebuild_control, rebuild_name,
                       rebuild_config, rebuild_notice, rebuild_start, rebuild_stop, rebuild_retry, rebuild_clear,
                       rebuild_state, rebuild_progress, rebuild_progress_area, rebuild_logs, rebuild_timer,
                       rebuild_log_download, rebuild_logs_accordion, recon_detail, recon_search, recon_filter,
                       project_list, recon_count, recon_list_hint] + recon_selection_outputs
    rebuild_event = dict(outputs=rebuild_outputs, show_progress="hidden", concurrency_id="reconstruction")
    raw_refresh.click(refresh_raw, inputs=raw_selected, **rebuild_event)
    raw_list.input(select_raw, inputs=[raw_list, rebuild_state], **rebuild_event)
    rebuild_start.click(start_rebuild, inputs=[rebuild_name, rebuild_config, raw_selected, rebuild_state], **rebuild_event)
    rebuild_retry.click(start_rebuild, inputs=[rebuild_name, rebuild_config, raw_selected, rebuild_state], **rebuild_event)
    rebuild_stop.click(stop_rebuild, inputs=rebuild_state, **rebuild_event)
    rebuild_clear.click(clear_rebuild, inputs=rebuild_state, **rebuild_event)
    rebuild_suggest.click(recon.suggested_project_name, inputs=raw_selected, outputs=rebuild_name, show_progress="hidden")
    rebuild_timer.tick(poll_rebuild, inputs=rebuild_state, **rebuild_event)
    demo.load(load_rebuild, inputs=raw_selected, **rebuild_event)
    nav["three_d"].click(load_rebuild, inputs=raw_selected, **rebuild_event)

    recon_list_outputs = [project_list, recon_count, recon_list_hint] + recon_selection_outputs
    # 筛选时列表的旧选中值可能已不在新 choices 中，使用 State 避免 Radio 预处理校验冲突。
    recon_inputs = [recon_selected, recon_search, recon_filter]
    recon_event = dict(inputs=recon_inputs, outputs=recon_list_outputs, show_progress="minimal", concurrency_id="reconstruction")
    recon_refresh.click(refresh_reconstruction, **recon_event)
    recon_search.input(refresh_reconstruction, trigger_mode="always_last", **recon_event)
    recon_filter.input(refresh_reconstruction, **recon_event)
    project_list.input(select_project_with_raw, inputs=project_list, outputs=rebuild_outputs,
                       show_progress="minimal", concurrency_id="reconstruction", trigger_mode="always_last")
    nav["three_d"].click(refresh_reconstruction, **recon_event)
    demo.load(refresh_reconstruction, **recon_event)


def create_app():
    from fastapi import FastAPI
    from app.reconstruction_api import register_reconstruction_api
    from contextlib import asynccontextmanager
    @asynccontextmanager
    async def lifespan(app):
        yield
        if engine._reconstruction_manager:
            engine._reconstruction_manager.shutdown()
    api = FastAPI(title="触觉离线重建 API", lifespan=lifespan)
    register_reconstruction_api(api, engine)
    return gr.mount_gradio_app(api, demo, path="/", css=CSS, theme=gr.themes.Base(), footer_links=[],
                               allowed_paths=[str(Path(data_root()) / "projects")])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
