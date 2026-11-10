"""GelSight 触觉图像检测前端。"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# 必须在导入 OpenCV 前设置，避免 macOS 摄像头权限弹窗被后台线程吞掉。
os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")

import logging
import gradio as gr

from tactile.inference.registry import list_models
from app.engine import Engine

logger = logging.getLogger("tactile.app")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
engine = Engine()


def connect_click(source_kind, path, model_name, confidence, sample_id, camera_index):
    """连接输入并返回首屏状态。"""
    state = engine.connect(source_kind, path or "", sample_id or "", model_name, confidence,
                           int(camera_index or 0))
    return render(state)


def record_start():
    return render(engine.start_recording())


def record_stop():
    return render(engine.stop_recording())


def disconnect_click():
    return render(engine.disconnect())


def refresh():
    return render(engine.snapshot())


def confidence_change(value):
    """立即更新当前模型置信度。"""
    return render(engine.set_confidence(value))


def export_click():
    try:
        return engine.export_zip(), "导出完成"
    except Exception as error:
        logger.exception("导出失败")
        return None, "导出失败：{}".format(error)


def render(state):
    """把引擎快照整理为 Gradio 组件值。"""
    result = state["result"]
    if result is None:
        result_text = "暂无检测结果"
    else:
        boxes = "、".join("{}（{:.3f}）".format(box.label, box.confidence) for box in result.boxes) or "无目标框"
        details = ["类别 / 框：{}".format(boxes)]
        if result.label is not None:
            details.append("整体类别：{}".format(result.label))
        if result.confidence is not None:
            details.append("置信度：{:.3f}".format(result.confidence))
        if result.value is not None:
            details.append("数值：{} {}".format(result.value, result.value_unit or ""))
        result_text = "\n\n".join(details)
    elapsed = "—" if state["inference_ms"] is None else "{:.1f} ms".format(state["inference_ms"])
    status = ("**状态：** {}  \n**帧率：** {:.1f} FPS  ·  **已记录检测帧：** {} / **已采集帧：** {}  ·  "
              "**项目文件夹：** `{}`  \n**样本 ID：** {}  ·  **帧号：** {}  ·  **单帧推理：** {}".format(
                  state["status"], state["fps"], state["recorded_frames"], state["captured_frames"],
                  state["project_dir"], state["sample_id"], state["frame_index"], elapsed))
    if state["warning"]:
        status += "\n\n⚠️ " + state["warning"]
    elif state["error"]:
        status += "\n\n⚠️ " + state["error"]
    return state["image"], state["annotated"], result_text, status


with gr.Blocks(title="GelSight 触觉感知与检测") as demo:
    gr.Markdown("# GelSight 触觉感知与检测")
    with gr.Row():
        source_kind = gr.Radio(["实时", "回放"], value="回放", label="采集源")
        source_path = gr.Textbox(label="回放路径（视频、图片文件夹或 raw/ 扫描文件夹）", placeholder="输入路径")
        model_dropdown = gr.Dropdown(choices=list_models(), value=list_models()[0], label="模型")
        confidence = gr.Slider(0.01, 0.99, value=0.25, step=0.01, label="置信度阈值")
        sample_id = gr.Textbox(label="样本 ID")
        camera_index = gr.Number(label="摄像头编号", value=0, precision=0, visible=False)
    with gr.Row():
        connect_button = gr.Button("打开数据", variant="primary")
        start_button = gr.Button("开始记录")
        stop_button = gr.Button("停止记录")
        disconnect_button = gr.Button("断开")
    with gr.Row():
        original = gr.Image(label="触觉原图", type="numpy")
        detected = gr.Image(label="模型检测图", type="numpy")
        result_box = gr.Markdown("暂无检测结果")
    gr.Markdown("### 接触力与时间序列\n同步曲线待接入")
    status_box = gr.Markdown("**状态：** 未连接")
    with gr.Row():
        export_button = gr.Button("导出 detect/ ZIP")
        export_file = gr.File(label="下载导出文件")
        export_status = gr.Markdown()
    timer = gr.Timer(0.1)

    source_kind.change(
        lambda value: (
            gr.update(value="连接设备" if value == "实时" else "打开数据"),
            gr.update(visible=value == "实时"),
        ),
        inputs=source_kind,
        outputs=[connect_button, camera_index],
    )
    confidence.change(confidence_change, inputs=confidence,
                      outputs=[original, detected, result_box, status_box])
    connect_button.click(connect_click, [source_kind, source_path, model_dropdown, confidence, sample_id,
                                         camera_index],
                         [original, detected, result_box, status_box])
    start_button.click(record_start, outputs=[original, detected, result_box, status_box])
    stop_button.click(record_stop, outputs=[original, detected, result_box, status_box])
    disconnect_button.click(disconnect_click, outputs=[original, detected, result_box, status_box])
    timer.tick(refresh, outputs=[original, detected, result_box, status_box], show_progress="hidden")
    export_button.click(export_click, outputs=[export_file, export_status])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", inbrowser=True)
