"""单并发离线任务：子进程隔离算法、原子状态文件、可中止及有界日志。"""
import atexit
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid

import yaml

from app.reconstruction import inspect_raw_scan
from tactile.io.paths import REPO_ROOT, data_root

EVENT_PREFIX = "TACTILE_EVENT "
ACTIVE = {"pending", "running", "cancelling"}


class ReconstructionError(ValueError):
    def __init__(self, message, code="invalid_input"):
        super().__init__(message)
        self.code = code


@dataclass
class ReconstructionTask:
    task_id: str
    input_dir: str
    project_dir: str
    config: str
    total_frames: int
    status: str = "pending"
    progress: float = 0.0
    current_stage: str = "sensor"
    current_frame: int = 0
    stage_progress: dict = field(default_factory=lambda: dict.fromkeys(("sensor", "registration", "meshing"), 0.0))
    stage_elapsed_s: dict = field(default_factory=lambda: dict.fromkeys(("sensor", "registration", "meshing"), 0.0))
    logs: deque = field(default_factory=lambda: deque(maxlen=200))
    error: str | None = None
    result: dict | None = None
    started_at: float = field(default_factory=time.monotonic)
    elapsed_s: float = 0.0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    process: object = None
    thread: object = None
    cancel_requested: bool = False
    lease: object = None

    def snapshot(self):
        elapsed = time.monotonic() - self.started_at if self.status in ACTIVE else self.elapsed_s
        # 只有逐帧阶段估算 ETA；最终覆盖图/网格开销没有可靠预测，不伪造倒计时。
        eta = elapsed * (1 - self.progress) / self.progress if self.status == "running" and .03 < self.progress < .75 else None
        return {"task_id": self.task_id, "status": self.status, "input_dir": self.input_dir,
                "project_name": Path(self.project_dir).name, "project_dir": self.project_dir, "config": self.config,
                "progress": self.progress, "current_stage": self.current_stage, "stage_progress": dict(self.stage_progress),
                "stage_elapsed_s": dict(self.stage_elapsed_s), "current_frame": self.current_frame,
                "total_frames": self.total_frames, "elapsed_s": round(elapsed, 2), "estimated_remaining_s": eta,
                "logs": list(self.logs), "error": self.error, "result": deepcopy(self.result), "created_at": self.created_at,
                "log_path": str(Path(self.project_dir) / "logs" / "reconstruction.log")}


class TaskManager:
    def __init__(self, root=None, config_dir=None, max_concurrent=1):
        if max_concurrent != 1:
            raise ValueError("当前仅支持 1 个并发任务")
        self.root = Path(root).resolve() if root else None
        self.config_dir = Path(config_dir or Path(REPO_ROOT) / "configs").resolve()
        self.tasks = {}
        self._lock = threading.RLock()
        self._recover_interrupted()
        atexit.register(self.shutdown)

    def _recover_interrupted(self):
        base = self._root() / "projects"
        if not base.is_dir():
            return
        try:
            lease = self._lease()
        except ReconstructionError:
            return  # 另一个服务仍持有任务锁。
        try:
            for path in base.glob("*/reconstruction_task.json"):
                if path.parent.is_symlink():
                    continue
                try:
                    saved = json.loads(path.read_text())
                    if saved.get("status") in ACTIVE:
                        saved.update(status="failed", error="重建服务已重启，上一任务中断；请使用新项目名重试。")
                        temp = path.with_suffix(".tmp")
                        temp.write_text(json.dumps(saved, ensure_ascii=False, indent=2))
                        temp.replace(path)
                except (OSError, ValueError):
                    continue
        finally:
            lease.close()

    def _root(self):
        return self.root or Path(data_root()).resolve()

    def _lease(self):
        base = self._root() / "projects"
        base.mkdir(parents=True, exist_ok=True)
        lease = (base / ".reconstruction.lock").open("a+")
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lease.close()
            raise ReconstructionError("已有重建任务正在运行，请等待完成或先停止", "busy")
        return lease

    def _config(self, name):
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".yaml"):
            raise ReconstructionError("配置文件必须位于 configs/ 下")
        config = self.config_dir / name
        warning = None
        if not config.is_file():
            warning = f"配置文件不存在：configs/{name}，已使用 default.yaml"
            config = self.config_dir / "default.yaml"
        if config.is_symlink() or config.resolve().parent != self.config_dir or not config.is_file():
            raise ReconstructionError("配置文件不存在或路径无效")
        try:
            value = yaml.safe_load(config.read_text())
            if not isinstance(value, dict) or not isinstance(value.get("sensor"), dict) or not isinstance(value.get("registration"), dict) or "track" not in value["registration"]:
                raise ValueError("缺少 sensor / registration 参数")
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise ReconstructionError(f"配置文件无效：{exc}") from exc
        return config, warning

    def submit(self, input_dir, project_name, config="default.yaml"):
        with self._lock:
            if any(t.status in ACTIVE for t in self.tasks.values()):
                raise ReconstructionError("已有重建任务正在运行，请等待完成或先停止", "busy")
            if not isinstance(project_name, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,120}", project_name):
                raise ReconstructionError("项目名不能为空，只允许字母、数字、下划线，最长 120 字符")
            raw_root = (self._root() / "raw").resolve()
            folder = Path(input_dir)
            if not folder.is_absolute():
                folder = raw_root / folder
            if folder.is_symlink() or folder.resolve().parent != raw_root or not folder.is_dir():
                raise ReconstructionError("数据无效：请选择 raw/ 下的原始扫描目录")
            info = inspect_raw_scan(folder)
            if info["error"]:
                raise ReconstructionError(info["error"])
            # 启动前核验标定和物理参数，避免创建一个注定失败的任务。
            meta = yaml.safe_load((folder / "meta.yaml").read_text())
            try:
                for key in ("mm_per_px", "width", "height"):
                    if not math.isfinite(float(meta[key])) or not float(meta[key]) > 0:
                        raise ValueError(f"{key} 必须大于 0")
                calibration = Path(meta["calibration"])
                if not calibration.is_absolute():
                    calibration = self._root() / calibration
                if not calibration.is_file():
                    raise ValueError(f"找不到标定模型 {calibration}")
            except (KeyError, TypeError, ValueError) as exc:
                raise ReconstructionError(f"数据无效：{exc}") from exc
            config_path, warning = self._config(config)
            lease = self._lease()
            project = self._root() / "projects" / project_name
            try:
                if project.exists() or project.is_symlink():
                    raise ReconstructionError("项目名已存在，请修改；可使用“生成可用名称”", "project_exists")
                if shutil.disk_usage(project.parent).free < 200 * 1024**2:
                    raise ReconstructionError("磁盘空间不足（至少需要约 200 MB）", "disk_full")
                project.mkdir()  # 原子占用名称，禁止覆盖已有项目。
                (project / "logs").mkdir()
                task = ReconstructionTask(uuid.uuid4().hex, str(folder.resolve()), str(project), str(config_path), info["n_frames"], lease=lease)
                if warning:
                    task.logs.append(warning)
                self.tasks[task.task_id] = task
                self._persist(task)
                task.thread = threading.Thread(target=self._run, args=(task,), daemon=True, name=f"rebuild-{task.task_id[:8]}")
                task.thread.start()
                return task.snapshot()
            except Exception:
                lease.close()
                raise

    def _persist(self, task):
        path = Path(task.project_dir) / "reconstruction_task.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(task.snapshot(), ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)

    def _command(self, task):
        return [sys.executable, "-u", "-m", "app.reconstruction_worker", task.input_dir, task.project_dir, task.config]

    def _run(self, task):
        outcome = "failed"
        failure = None
        try:
            with (Path(task.project_dir) / "logs/reconstruction.log").open("a", encoding="utf-8") as logfile:
                for line in task.logs:
                    logfile.write(line + "\n")
                with self._lock:
                    if task.cancel_requested:
                        return
                    env = os.environ.copy()
                    env["TACTILE_DATA"] = str(self._root())
                    env["PYTHONDONTWRITEBYTECODE"] = "1"
                    env["TACTILE_PARENT_PID"] = str(os.getpid())
                    env["TACTILE_LOG_LEVEL"] = "DEBUG"
                    task.process = subprocess.Popen(self._command(task), cwd=REPO_ROOT, env=env,
                                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                    text=True, encoding="utf-8", errors="replace", bufsize=1)
                    task.status = "running"
                    self._persist(task)
                for line in task.process.stdout:
                    with self._lock:
                        if line.startswith(EVENT_PREFIX):
                            event = json.loads(line[len(EVENT_PREFIX):])
                            if event["type"] == "progress":
                                stage = event["stage"]
                                task.current_stage = stage
                                task.stage_progress[stage] = max(task.stage_progress[stage], min(1.0, max(0.0, event["progress"])))
                                task.stage_elapsed_s[stage] = event.get("elapsed_s", task.stage_elapsed_s[stage])
                                task.current_frame = event.get("current_frame", task.current_frame)
                                task.total_frames = event.get("total_frames", task.total_frames)
                                weighted = sum(task.stage_progress[s] * w for s, w in (("sensor", .45), ("registration", .35), ("meshing", .2)))
                                task.progress = min(.99, max(task.progress, weighted))
                            elif event["type"] == "result":
                                task.result = event["result"]
                            elif event["type"] == "error":
                                task.error = event["error"]
                            self._persist(task)
                        else:
                            logfile.write(line)
                            logfile.flush()
                            task.logs.append(line.rstrip()[:4000])
                code = task.process.wait()
                with self._lock:
                    if not task.cancel_requested:
                        if code != 0 or not task.result or not (Path(task.project_dir) / "registration/baseline_mesh.ply").is_file():
                            raise RuntimeError(task.error or f"重建进程异常退出（{code}），请查看完整日志")
                        outcome = "completed"
        except Exception as exc:
            failure = f"重建失败：{exc}"
            with self._lock:
                task.logs.append(failure)
                try:
                    with (Path(task.project_dir) / "logs/reconstruction.log").open("a", encoding="utf-8") as stream:
                        stream.write(failure + "\n")
                except OSError:
                    pass
        finally:
            if task.process and task.process.poll() is None:
                task.process.terminate()
                try:
                    task.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    task.process.kill()
                    task.process.wait()
            if task.process and task.process.stdout:
                task.process.stdout.close()
            # 状态查询与终态落盘共用一把锁，调用方看到终态时列表也已可读。
            with self._lock:
                task.status = outcome
                task.error = failure
                if outcome == "completed":
                    task.progress = 1.0
                if task.cancel_requested:
                    task.status = "cancelled"
                    task.error = None
                    task.logs.append("重建已停止，保留部分结果和日志；重试将使用新项目名。")
                task.elapsed_s = time.monotonic() - task.started_at
                try:
                    self._persist(task)
                finally:
                    if task.lease:
                        task.lease.close()

    def get_progress(self, task_id):
        with self._lock:
            task = self.tasks.get(task_id)
            if not task:
                if isinstance(task_id, str) and re.fullmatch(r"[a-f0-9]{32}", task_id):
                    for path in (self._root() / "projects").glob("*/reconstruction_task.json"):
                        if path.parent.is_symlink():
                            continue
                        try:
                            saved = json.loads(path.read_text())
                            if saved.get("task_id") == task_id:
                                saved["log_path"] = str(path.parent / "logs/reconstruction.log")
                                return saved
                        except (OSError, ValueError):
                            continue
                raise KeyError("任务不存在，请刷新页面")
            return task.snapshot()

    def active_task(self):
        with self._lock:
            return next((t.snapshot() for t in self.tasks.values() if t.status in ACTIVE), None)

    def cancel(self, task_id):
        with self._lock:
            task = self.tasks.get(task_id)
            if not task:
                raise KeyError("任务不存在")
            if task.status in ACTIVE:
                task.cancel_requested = True
                task.status = "cancelling"
                if task.process and task.process.poll() is None:
                    task.process.terminate()
                    def ensure_stopped(process):
                        try:
                            process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            process.kill()
                    threading.Thread(target=ensure_stopped, args=(task.process,), daemon=True).start()
                self._persist(task)
            return task.snapshot()

    def shutdown(self):
        with self._lock:
            active = [t for t in self.tasks.values() if t.status in ACTIVE]
        for task in active:
            self.cancel(task.task_id)
        for task in active:
            if task.thread and task.thread is not threading.current_thread():
                task.thread.join(timeout=5)
