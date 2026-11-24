"""后台进程协议：JSON 行推送进度；普通日志仍由 pipeline 写入文件。"""
import json
import logging
import os
import threading
import time
import sys
import traceback

PREFIX = "TACTILE_EVENT "


def emit(**event):
    print(PREFIX + json.dumps(event, ensure_ascii=False), flush=True)


def main():
    parent = int(os.environ.get("TACTILE_PARENT_PID", "0"))
    if parent:
        def watch_parent():
            while True:
                if os.getppid() != parent:
                    os._exit(130)
                time.sleep(1)
        threading.Thread(target=watch_parent, daemon=True).start()
    try:
        from tactile.pipeline import load_config, run
        def progress(stage, fraction, log_line="", **details):
            emit(type="progress", stage=stage, progress=fraction, log_line=log_line, **details)
            if log_line:
                logging.getLogger("tactile.pipeline").info(log_line)
        result = run(sys.argv[1], sys.argv[2], load_config(sys.argv[3]), progress_callback=progress)
        emit(type="result", result=result)
    except Exception as exc:
        traceback.print_exc()
        emit(type="error", error=str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
