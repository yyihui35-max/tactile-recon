"""与 Gradio 使用同一任务管理器的本地 HTTP API。"""
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.reconstruction import list_raw_scans
from app.task_manager import ReconstructionError


class StartReconstruction(BaseModel):
    input_dir: str
    project_name: str
    config: str = "default.yaml"


def register_reconstruction_api(app, engine):
    def call(function, *args):
        try:
            return function(*args)
        except ReconstructionError as exc:
            code = 409 if exc.code in {"busy", "project_exists"} else 507 if exc.code == "disk_full" else 400
            raise HTTPException(code, detail={"code": exc.code, "message": str(exc)}) from exc
        except KeyError as exc:
            raise HTTPException(404, detail="任务不存在") from exc
        except OSError as exc:
            raise HTTPException(500, detail=f"文件读写失败：{exc}") from exc

    @app.get("/api/raw_scans", tags=["离线重建"])
    def raw_scans():
        return {"scans": list_raw_scans()}

    @app.post("/api/reconstruction/start", tags=["离线重建"], status_code=202)
    def start(body: StartReconstruction):
        return call(engine.start_reconstruction, body.input_dir, body.project_name, body.config)

    @app.get("/api/reconstruction/active", tags=["离线重建"])
    def active():
        return {"task": engine.reconstruction_tasks.active_task()}

    @app.get("/api/reconstruction/progress/{task_id}", tags=["离线重建"])
    def progress(task_id: str):
        return call(engine.reconstruction_progress, task_id)

    @app.post("/api/reconstruction/cancel/{task_id}", tags=["离线重建"])
    def cancel(task_id: str):
        return call(engine.stop_reconstruction, task_id)

    @app.get("/api/reconstruction/logs/{task_id}", tags=["离线重建"])
    def logs(task_id: str):
        task = call(engine.reconstruction_progress, task_id)
        if not Path(task["log_path"]).is_file():
            raise HTTPException(404, detail="日志尚未生成")
        return FileResponse(task["log_path"], media_type="text/plain", filename=task["project_name"] + ".log")
