"""检测前端后台引擎：采集、记录和推理都在独立于 Gradio 的线程中运行。"""

import json
import logging
import os
import shutil
import threading
import tempfile
import time
import datetime
from importlib.metadata import PackageNotFoundError, version

import cv2
import numpy as np
import yaml

from tactile.capture.camera import FileSource, ScanWriter, open_camera, to_processing_size
from tactile.capture.sources import ImageFolderSource
from tactile.inference.base import Sample
from tactile.inference.registry import create_model
from tactile.io import project as proj_io
from tactile.io.paths import REPO_ROOT, data_root, rel_to_data_root

logger = logging.getLogger("tactile.app")


class Engine:
    """维护单个采集/回放会话的最新画面、结果和状态。"""

    def __init__(self, image_interval_s=1.0):
        self._reconstruction_manager = None
        self.image_interval_s = float(image_interval_s)
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._capture_thread = None
        self._inference_thread = None
        self._source = None
        self._source_kind = None
        self._source_path = None
        self._model = None
        self._sample_id = None
        self._confidence = 0.25
        self._latest_frame = None
        self._latest_index = -1
        self._pending_index = -1
        self._result = None
        self._annotated = None
        self._error = ""
        self._status = "未连接"
        self._fps = 0.0
        self._captured = 0
        self._recorded = 0
        self._recording = False
        self._started_at = 0.0
        self._last_inference_ms = None
        self._warning = ""
        self._project_dir = None
        self._detect_dir = None
        self._jsonl = None
        self._scan_writer = None
        self._last_capture_times = []
        self._source_fps = 25.0
        self._config = None
        self._capture_config = None
        self._sensor_config = None
        self._native_size = (None, None)
        self._raw_crop = "none"
        self._raw_relative_path = None
        self._raw_frame_index = 0
        self._latest_record_index = None
        self._first_recording_frame = None
        self._record_duration_s = 0.0
        self._result_frame = None
        self._result_index = -1
        self._inference_revision = 0
        self._mm_per_px = None
        self._scale_verified = False
        self._scale_size = None
        self._contact_index = 1
        self._notes = ""
        self._version = proj_io.git_short_hash()

    def connect(self, source_kind, path="", sample_id="", model_name="", confidence=0.25, camera_index=0,
                contact_index=1, notes=""):
        """打开摄像头或回放来源，加载模型并预热后启动两个工作线程。"""
        self.disconnect()
        self._set_state("正在连接…", "")
        self._mm_per_px = None
        self._scale_verified = False
        self._scale_size = None
        try:
            if source_kind == "实时":
                os.environ.setdefault("OPENCV_AVFOUNDATION_SKIP_AUTH", "1")
                self._config = self._load_default_config()
                self._capture_config = self._config["capture"]
                self._sensor_config = self._config["sensor"]
                self._mm_per_px = float(self._capture_config["mm_per_px"])
                self._scale_size = (int(self._capture_config["width"]), int(self._capture_config["height"]))
                native_size = tuple(int(value) for value in self._capture_config["default_native"])
                source = open_camera(int(camera_index), native_size)
                native_width = int(source.get(cv2.CAP_PROP_FRAME_WIDTH)) or native_size[0]
                native_height = int(source.get(cv2.CAP_PROP_FRAME_HEIGHT)) or native_size[1]
                self._native_size = (native_width, native_height)
                for _ in range(int(self._capture_config["warmup_frames"])):
                    ok, _frame = source.read()
                    if not ok:
                        raise RuntimeError("摄像头预热时读不到画面，请检查权限或设备")
                fps = 25.0
                source_path = "camera"
            else:
                if not path:
                    raise ValueError("请填写视频、图片文件夹或 raw 扫描文件夹路径")
                source_path = os.path.abspath(os.path.expanduser(path))
                if os.path.isdir(source_path):
                    video_path = os.path.join(source_path, "video.avi")
                    gelslam_video_path = os.path.join(source_path, "gelsight.avi")
                    if os.path.isfile(video_path):
                        source = FileSource(video_path)
                    elif os.path.isfile(gelslam_video_path):
                        source = FileSource(gelslam_video_path)
                    else:
                        source = ImageFolderSource(source_path, self.image_interval_s)
                elif os.path.isfile(source_path):
                    source = FileSource(source_path)
                else:
                    raise FileNotFoundError("路径不存在：" + source_path)
                self._read_scale(source_path)
                fps = float(getattr(source, "fps", 25.0) or 25.0)
                width = int(getattr(source, "width", 320) or 320)
                height = int(getattr(source, "height", 240) or 240)

            model = create_model(model_name)
            if hasattr(model, "conf"):
                model.conf = float(confidence)
            model.load()
            if not getattr(model, "needs_force", False):
                black = np.zeros((240, 320, 3), dtype=np.uint8)
                model.predict(Sample([black] * max(1, int(model.n_frames)), None, None, -1))
                logger.info("模型 %s 已加载并完成预热", model_name)
        except Exception as error:
            try:
                source.release()
            except (NameError, AttributeError):
                pass
            self._set_state("连接失败：{}".format(error), str(error))
            logger.exception("连接或模型预热失败")
            return self.snapshot()

        with self._condition:
            self._source = source
            self._source_kind = source_kind
            self._source_path = source_path
            self._source_fps = fps if fps > 0 else 25.0
            self._model = model
            self._sample_id = sample_id or None
            self._contact_index = max(1, int(contact_index or 1))
            self._notes = str(notes or "")
            self._record_duration_s = 0.0
            self._result_frame = None
            self._result_index = -1
            self._project_dir = None
            self._detect_dir = None
            self._inference_revision += 1
            self._confidence = float(confidence)
            self._latest_frame = None
            self._latest_index = -1
            self._pending_index = -1
            self._result = None
            self._annotated = None
            self._error = ""
            self._warning = ""
            self._captured = 0
            self._recorded = 0
            self._fps = 0.0
            self._last_inference_ms = None
            self._raw_frame_index = 0
            self._latest_record_index = None
            self._first_recording_frame = None
            self._raw_relative_path = None
            self._status = "已连接，等待画面"
            self._stop_event.clear()
            self._capture_thread = threading.Thread(target=self._capture_loop, name="tactile-capture", daemon=True)
            self._inference_thread = threading.Thread(target=self._inference_loop, name="tactile-inference", daemon=True)
            self._capture_thread.start()
            self._inference_thread.start()
        return self.snapshot()

    def _read_scale(self, source_path):
        """仅从来源元信息读取物理尺度，不给普通图片假定毫米单位。"""
        folder = source_path if os.path.isdir(source_path) else os.path.dirname(source_path)
        meta_path = os.path.join(folder, "meta.yaml")
        config_path = os.path.join(folder, "config.yaml")
        metadata_path = meta_path if os.path.isfile(meta_path) else config_path
        if not os.path.isfile(metadata_path):
            return
        with open(metadata_path, encoding="utf-8") as handle:
            meta = yaml.safe_load(handle) or {}
        device = meta.get("device_config", {}) if "device_config" in meta else meta
        scale = device.get("mm_per_px", device.get("ppmm"))
        if scale is not None and float(scale) > 0:
            self._mm_per_px = float(scale)
            self._scale_verified = bool(meta.get("mm_per_px_verified", False))
            width = device.get("width", device.get("imgw"))
            height = device.get("height", device.get("imgh"))
            if width and height:
                self._scale_size = (int(width), int(height))

    def set_model(self, name):
        """连接后切换模型；加载成功后原子替换，失败保留当前模型。"""
        with self._lock:
            if self._recording:
                return self.snapshot()
            if self._source is None:
                return self.snapshot()
            confidence = self._confidence
        try:
            model = create_model(name)
            if hasattr(model, "conf"):
                model.conf = confidence
            model.load()
            if not getattr(model, "needs_force", False):
                model.predict(Sample([np.zeros((240, 320, 3), dtype=np.uint8)] * max(1, int(model.n_frames)),
                                     None, None, -1))
            with self._condition:
                self._model = model
                self._result = None
                self._annotated = None
                self._error = ""
                self._inference_revision += 1
                self._condition.notify_all()
        except Exception as error:
            with self._lock:
                self._error = "切换模型失败：{}".format(error)
            logger.exception("切换模型失败")
        return self.snapshot()

    def _load_default_config(self):
        """读取仓库默认配置，避免实时采集参数散落在前端代码中。"""
        config_path = os.path.join(REPO_ROOT, "configs", "default.yaml")
        with open(config_path, "r", encoding="utf-8") as config_file:
            return yaml.safe_load(config_file)

    def set_confidence(self, confidence):
        """更新当前模型的置信度阈值，并同步到当前记录的 run.yaml。"""
        value = float(confidence)
        with self._lock:
            self._confidence = value
            self._inference_revision += 1
            self._condition.notify_all()
            if self._model is not None and hasattr(self._model, "conf"):
                self._model.conf = value
            if self._recording and self._detect_dir and os.path.isfile(os.path.join(self._detect_dir, "run.yaml")):
                run_path = os.path.join(self._detect_dir, "run.yaml")
                with open(run_path, "r", encoding="utf-8") as config_file:
                    run_config = yaml.safe_load(config_file) or {}
                run_config["confidence_threshold"] = value
                with open(run_path, "w", encoding="utf-8") as config_file:
                    yaml.safe_dump(run_config, config_file, allow_unicode=True, sort_keys=False)
        return self.snapshot()

    def start_recording(self, sample_id=None, contact_index=None, notes=None):
        """开始保存检测结果；实时模式也用 ScanWriter 逐帧写入 raw/。"""
        with self._lock:
            if self._source is None:
                self._error = "请先连接设备或打开数据"
                return self.snapshot()
            if self._recording:
                return self.snapshot()
            if sample_id is not None:
                self._sample_id = sample_id or None
            if contact_index is not None:
                self._contact_index = max(1, int(contact_index or 1))
            if notes is not None:
                self._notes = str(notes)
            try:
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                source_name = os.path.basename(self._source_path.rstrip(os.sep)) or "camera"
                safe_name = "".join(char if char.isalnum() or char in "-_" else "_" for char in source_name)
                root = data_root()
                project_name = "{}_det_{}".format(safe_name[:40], stamp)
                self._project_dir = os.path.join(root, "projects", project_name)
                os.makedirs(os.path.join(self._project_dir, "detect", "annotated"), exist_ok=False)
                self._detect_dir = os.path.join(self._project_dir, "detect")
                self._jsonl = open(os.path.join(self._detect_dir, "detections.jsonl"), "a", encoding="utf-8")
                if self._source_kind == "实时":
                    object_name = "".join(char if char.isalnum() or char in "-_" else "_"
                                           for char in (self._sample_id or "live")) or "live"
                    self._raw_dir = next_scan_folder(object_name)
                    self._raw_relative_path = rel_to_data_root(self._raw_dir)
                    self._scan_writer = ScanWriter(self._raw_dir, int(self._capture_config["width"]),
                                                   int(self._capture_config["height"]), 25.0)
                    self._raw_frame_index = 0
                config = {
                    "sample_id": self._sample_id,
                    "contact_index": self._contact_index,
                    "notes": self._notes,
                    "model": self._model.name,
                    "weights": getattr(self._model, "weights", None),
                    "confidence_threshold": self._confidence,
                    "source": self._raw_relative_path or rel_to_data_root(self._source_path),
                    "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
                }
                try:
                    config["ultralytics_version"] = version("ultralytics")
                except PackageNotFoundError:
                    config["ultralytics_version"] = None
                with open(os.path.join(self._detect_dir, "run.yaml"), "w", encoding="utf-8") as f:
                    yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
                with open(os.path.join(self._project_dir, "project.yaml"), "w", encoding="utf-8") as f:
                    yaml.safe_dump({"raw": self._raw_relative_path or rel_to_data_root(self._source_path),
                                    "created": config["started_at"]}, f, allow_unicode=True)
                self._recording = True
                self._recorded = 0
                self._started_at = time.monotonic()
                self._record_duration_s = 0.0
                self._status = "记录中"
                self._error = ""
            except Exception as error:
                self._error = "开始记录失败：{}".format(error)
                self._status = self._error
                logger.exception("开始记录失败")
            return self.snapshot()

    def stop_recording(self):
        """停止记录并关闭项目文件。"""
        with self._lock:
            self._finish_recording()
            if self._source is not None:
                self._status = "已连接"
            return self.snapshot()

    def disconnect(self):
        """停止线程、关闭来源和正在写入的文件。"""
        self._stop_event.set()
        with self._condition:
            self._condition.notify_all()
        for thread in (self._capture_thread, self._inference_thread):
            if thread and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=2.0)
        with self._lock:
            self._finish_recording()
            if self._source is not None:
                self._source.release()
            self._source = None
            self._model = None
            self._capture_thread = None
            self._inference_thread = None
            if not self._error:
                self._status = "未连接"
        return self.snapshot()

    def _finish_recording(self):
        if self._recording:
            self._record_duration_s = time.monotonic() - self._started_at
        if self._scan_writer is not None:
            try:
                self._scan_writer.close({"sensor": "GelSight Mini", "serial": None,
                                         "mm_per_px": float(self._capture_config["mm_per_px"]),
                                         "mm_per_px_verified": False,
                                         "width": int(self._capture_config["width"]),
                                         "height": int(self._capture_config["height"]),
                                         "native_width": self._native_size[0],
                                         "native_height": self._native_size[1], "crop": self._raw_crop,
                                         "fps": None, "calibration": self._capture_config["calibration"],
                                         "background_frames": int(self._sensor_config["background_frames"]),
                                         "operator": "手持",
                                         "recorded_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
                                         "code_version": proj_io.git_short_hash(),
                                         "notes": "前端实时检测记录", "ground_truth": None})
            except Exception:
                logger.exception("关闭 raw 录制失败")
            self._scan_writer = None
        if self._jsonl is not None:
            self._jsonl.close()
            self._jsonl = None
        self._recording = False

    def _capture_loop(self):
        times = []
        try:
            while not self._stop_event.is_set():
                ok, frame = self._source.read()
                if not ok:
                    with self._lock:
                        self._status = "回放结束" if self._source_kind == "回放" else "采集已停止"
                    break
                if self._source_kind == "实时":
                    raw_frame = frame
                    frame, crop = to_processing_size(frame, int(self._capture_config["width"]),
                                                     int(self._capture_config["height"]))
                else:
                    raw_frame = frame
                    crop = "none"
                index = self._captured
                with self._condition:
                    self._latest_frame = frame.copy()
                    self._latest_index = index
                    self._latest_record_index = index if self._source_kind != "实时" else None
                    self._pending_index = index
                    self._captured += 1
                    now = time.monotonic()
                    times.append(now)
                    times = [value for value in times if now - value < 2.0]
                    self._fps = (len(times) - 1) / max(times[-1] - times[0], 1e-6) if len(times) > 1 else 0.0
                    if self._recording and self._scan_writer is not None:
                        if self._source_kind == "实时":
                            if self._raw_frame_index == 0:
                                self._scan_writer.save_native(raw_frame)
                            self._latest_record_index = self._raw_frame_index
                            if self._raw_frame_index == 0:
                                self._first_recording_frame = (frame.copy(), self._raw_frame_index, index)
                            self._raw_crop = crop
                            self._raw_frame_index += 1
                        self._scan_writer.write(frame)
                    self._condition.notify_all()
                # 文件视频用源帧率节流；图片来源自己在 read() 内等待。
                if isinstance(self._source, FileSource) and self._source_fps > 0:
                    self._stop_event.wait(1.0 / self._source_fps)
        except Exception as error:
            logger.exception("采集线程失败")
            with self._lock:
                self._error = str(error)
                self._status = "采集失败：{}".format(error)

    def _inference_loop(self):
        consumed = -1
        revision = -1
        while not self._stop_event.is_set():
            with self._condition:
                self._condition.wait_for(lambda: self._stop_event.is_set() or self._pending_index > consumed
                                         or self._inference_revision != revision, timeout=0.5)
                if self._stop_event.is_set():
                    break
                if self._latest_frame is None:
                    revision = self._inference_revision
                    continue
                if self._pending_index <= consumed and self._inference_revision == revision:
                    continue
                fresh_frame = self._pending_index > consumed
                revision = self._inference_revision
                if self._recording and self._recorded == 0 and self._first_recording_frame is not None:
                    frame, record_index, frame_index = self._first_recording_frame
                    frame = frame.copy()
                    self._first_recording_frame = None
                else:
                    frame = self._latest_frame.copy()
                    frame_index = self._latest_index
                    record_index = self._latest_record_index
                consumed = frame_index
                model = self._model
                recording = self._recording
            try:
                if getattr(model, "needs_force", False):
                    with self._lock:
                        self._warning = "该模型需要力数据"
                        self._result = None
                        self._annotated = frame
                        self._status = self._warning
                    continue
                sample = Sample(frames=[frame] * max(1, int(model.n_frames)), forces_N=None,
                                sample_id=self._sample_id, frame_index=frame_index)
                start = time.perf_counter()
                result = model.predict(sample)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                annotated = draw_result(frame, result)
                with self._lock:
                    if model is not self._model or revision != self._inference_revision:
                        continue
                    self._result = result
                    self._result_frame = frame
                    self._result_index = frame_index
                    self._annotated = annotated
                    self._last_inference_ms = elapsed_ms
                    self._warning = ""
                    if fresh_frame and self._recording and self._jsonl is not None and record_index is not None:
                        output_index = record_index if self._source_kind == "实时" else frame_index
                        self._jsonl.write(json.dumps(result_row(output_index, (time.monotonic() - self._started_at),
                                                                self._sample_id, model.name, elapsed_ms, result),
                                                             ensure_ascii=False) + "\n")
                        self._jsonl.flush()
                        self._recorded += 1
                        cv2.imwrite(os.path.join(self._detect_dir, "annotated", "f{:06d}.jpg".format(output_index)), annotated)
                    if self._status not in ("回放结束", "采集已停止") and not self._status.startswith("采集失败"):
                        self._status = "记录中" if self._recording else "运行中"
            except Exception as error:
                logger.exception("推理失败")
                with self._lock:
                    self._error = str(error)
                    self._status = "推理失败：{}".format(error)

    @property
    def reconstruction_tasks(self):
        from app.task_manager import TaskManager
        with self._lock:
            if self._reconstruction_manager is None:
                self._reconstruction_manager = TaskManager()
            return self._reconstruction_manager

    def start_reconstruction(self, input_dir, project_name, config="default.yaml"):
        with self._lock:
            if self._recording:
                from app.task_manager import ReconstructionError
                raise ReconstructionError("请先停止采集记录，再启动离线重建", "busy")
        return self.reconstruction_tasks.submit(input_dir, project_name, config)

    def reconstruction_progress(self, task_id):
        return self.reconstruction_tasks.get_progress(task_id)

    def stop_reconstruction(self, task_id):
        return self.reconstruction_tasks.cancel(task_id)

    def export_zip(self):
        """把当前项目的 detect/ 子目录打包，返回 zip 路径。"""
        with self._lock:
            if self._recording:
                self._finish_recording()
            detect_dir = self._detect_dir
        if not detect_dir or not os.path.isdir(detect_dir):
            raise RuntimeError("还没有可导出的记录，请先开始记录并处理至少一帧")
        export_dir = tempfile.mkdtemp(prefix="tactile_export_")
        project_name = os.path.basename(os.path.normpath(self._project_dir))
        archive_base = os.path.join(export_dir, project_name + "_detect")
        return shutil.make_archive(archive_base, "zip", root_dir=self._project_dir, base_dir="detect")

    def snapshot(self):
        """返回页面刷新所需的最新画面、检测结果和状态副本。"""
        with self._lock:
            result = self._result
            image = self._result_frame if self._result_frame is not None else self._latest_frame
            size = (image.shape[1], image.shape[0]) if image is not None else None
            scale = self._mm_per_px if self._scale_size in (None, size) else None
            return {
                "connected": self._source is not None,
                "source_active": bool(self._capture_thread and self._capture_thread.is_alive()),
                "recording": self._recording,
                "record_duration_s": time.monotonic() - self._started_at if self._recording else self._record_duration_s,
                "source_kind": self._source_kind,
                "source_path": self._source_path,
                "model_name": self._model.name if self._model else None,
                "confidence": self._confidence,
                "contact_index": self._contact_index,
                "mm_per_px": scale,
                "scale_verified": self._scale_verified,
                "image_size": size,
                "version": self._version,
                "image": display_image(image),
                "annotated": display_image(self._annotated),
                "result": result,
                "status": self._status,
                "error": self._error,
                "warning": self._warning,
                "fps": self._fps,
                "captured_frames": self._captured,
                "recorded_frames": self._recorded,
                "project_dir": self._project_dir or "—",
                "frame_index": self._result_index if self._result_frame is not None else self._latest_index,
                "inference_ms": self._last_inference_ms,
                "sample_id": self._sample_id or "—",
            }

    def _set_state(self, status, error):
        with self._lock:
            self._status = status
            self._error = error


def display_image(image):
    """供页面展示的缩放图；不修改用于记录或推理的原始画面。"""
    if image is None:
        return None
    height, width = image.shape[:2]
    if width > 640:
        image = cv2.resize(image, (640, int(height * 640 / width)))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def next_scan_folder(object_name):
    """生成 raw/<日期>_<对象><两位序号> 路径，避免覆盖已有原始数据。"""
    raw_dir = os.path.join(data_root(), "raw")
    os.makedirs(raw_dir, exist_ok=True)
    date_text = datetime.datetime.now().strftime("%Y%m%d")
    index = 1
    while True:
        folder = os.path.join(raw_dir, "{}_{}{:02d}".format(date_text, object_name, index))
        if not os.path.exists(folder):
            return folder
        index += 1
        if index > 99:
            raise RuntimeError("同一天同一对象已经有 99 个文件夹了，先清理 raw/ 再录")


def draw_result(frame, result):
    """在图像副本上画主题橙色检测框；导出图片使用相同配色。"""
    image = frame.copy()
    height, width = image.shape[:2]
    color = (87, 119, 217)  # #D97757，OpenCV 使用 BGR。
    for box in result.boxes:
        x1, y1, x2, y2 = (int(round(value)) for value in box.xyxy)
        x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width - 1))
        y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height - 1))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        text = "{} {:.2f}".format(box.label, box.confidence)
        (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        top = max(0, y1 - text_height - baseline - 6)
        cv2.rectangle(image, (x1, top), (min(width - 1, x1 + text_width + 6), top + text_height + baseline + 6), color, -1)
        cv2.putText(image, text, (x1 + 3, top + text_height + 3), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def result_row(frame_index, elapsed_s, sample_id, model_name, inference_ms, result):
    """按接口约定 4.9 整理单帧检测结果。"""
    return {"frame_index": int(frame_index), "t_s": round(float(elapsed_s), 6), "sample_id": sample_id,
            "model": model_name, "inference_ms": round(float(inference_ms), 3),
            "boxes": [{"xyxy": [float(v) for v in box.xyxy], "label": box.label,
                       "confidence": float(box.confidence)} for box in result.boxes],
            "label": result.label, "confidence": result.confidence, "value": result.value,
            "value_unit": result.value_unit}
