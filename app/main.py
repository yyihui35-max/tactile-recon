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

from app.engine import Engine
from app import reconstruction as recon
from tactile.inference.registry import create_model, list_models
from tactile.io.paths import data_root

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger("tactile.app")
engine = Engine()
CSS = Path(__file__).with_name("workbench.css").read_text(encoding="utf-8")
MODEL_CHOICES = list_models()
PAGES = ("capture", "records", "three_d", "models", "settings")


def esc(value):
    return html.escape(str(value if value is not None else "—"), quote=True)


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


initial = engine.snapshot()
with gr.Blocks(title="触觉感知与检测", analytics_enabled=False, fill_width=True) as demo:
    notice_state = gr.State("")
    recon_selected = gr.State(None)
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
                    html_component('<div class="recon-page-heading"><h1>三维重建</h1><p>浏览触觉扫描的离线重建结果</p></div>')
                    with gr.Row(elem_id="recon-layout"):
                        with gr.Column(scale=3, min_width=230, elem_id="recon-sidebar"):
                            with gr.Row(elem_id="recon-list-heading"):
                                html_component('<h2>项目列表</h2>')
                                recon_refresh = gr.Button("刷新列表", size="sm", min_width=72, scale=0)
                            recon_count = html_component(elem_id="recon-count")
                            recon_search = gr.Textbox(placeholder="搜索项目名称…", show_label=False, container=False, elem_id="recon-search")
                            recon_filter = gr.Dropdown(choices=["全部项目", "已完成", "进行中", "原始数据"], value="全部项目", show_label=False, container=False, elem_id="recon-filter", filterable=False)
                            project_list = gr.Radio(choices=[], value=None, show_label=False, container=False, elem_id="project-list")
                            recon_list_hint = html_component(elem_id="recon-list-hint")
                        with gr.Column(scale=7, min_width=0, elem_id="recon-detail"):
                            with gr.Row(elem_id="recon-view-heading"):
                                recon_title = html_component(recon.project_header())
                                mesh_download = gr.DownloadButton("下载 PLY", visible=False, size="sm", min_width=88, scale=0)
                            with gr.Column(elem_id="recon-stage", min_width=0):
                                mesh_viewer = gr.Model3D(label="3D 网格", show_label=False, container=False, interactive=False,
                                                        height=400, clear_color=(.122, .118, .114, 1), elem_id="mesh-viewer")
                                mesh_placeholder = html_component(recon.empty_view(), elem_id="recon-placeholder")
                            html_component('<div class="recon-view-help"><span>拖拽旋转 · 滚轮缩放 · 右键平移</span><span>PLY 网格</span></div>')
                            recon_stats = html_component(recon.generate_stats_html(), elem_id="recon-stats-panel")
                pages["three_d"] = three_d_page
                for key, title, message in (
                    ("records", "记录", "还没有接入记录列表。可先在采集页完成记录并导出 ZIP。"),
                    ("models", "模型", ""),
                    ("settings", "设置", "采集参数当前由 configs/default.yaml 管理。"),
                ):
                    with gr.Column(visible=False, elem_classes="placeholder-page") as page:
                        gr.Markdown("## " + title)
                        if key == "models":
                            cards = ''.join('<div class="model-card"><h2>{}</h2><span class="tag ready">已配置</span><p>{}</p></div>'.format(esc(name), model_hint(name)) for name in MODEL_CHOICES)
                            cards += ''.join('<div class="model-card"><h2>{}</h2><span class="tag">待接入</span><p>{}</p></div>'.format(name, text) for name, text in (
                                ("水果分类", "触觉图像 → 整体类别"), ("触诊检测", "触觉图像 → 分类结果"), ("硬度估计", "触觉图像与接触力 → 硬度")))
                            html_component('<div class="model-grid">{}</div>'.format(cards))
                        else:
                            html_component('<div class="empty-page">{}</div>'.format(esc(message)))
                    pages[key] = page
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

    recon_selection_outputs = [mesh_viewer, recon_title, recon_stats, mesh_placeholder, mesh_download, recon_selected]
    recon_list_outputs = [project_list, recon_count, recon_list_hint] + recon_selection_outputs
    # 筛选时列表的旧选中值可能已不在新 choices 中，使用 State 避免 Radio 预处理校验冲突。
    recon_inputs = [recon_selected, recon_search, recon_filter]
    recon_event = dict(inputs=recon_inputs, outputs=recon_list_outputs, show_progress="minimal", concurrency_id="reconstruction")
    recon_refresh.click(refresh_reconstruction, **recon_event)
    recon_search.input(refresh_reconstruction, trigger_mode="always_last", **recon_event)
    recon_filter.input(refresh_reconstruction, **recon_event)
    project_list.input(reconstruction_selection, inputs=project_list, outputs=recon_selection_outputs,
                       show_progress="minimal", concurrency_id="reconstruction", trigger_mode="always_last")
    nav["three_d"].click(refresh_reconstruction, **recon_event)
    demo.load(refresh_reconstruction, **recon_event)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", inbrowser=True, css=CSS, theme=gr.themes.Base(), footer_links=[],
                allowed_paths=[str(Path(data_root()) / "projects")])
