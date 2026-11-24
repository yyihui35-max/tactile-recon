"""总流程：按顺序调用各模块，一个函数跑完 读取 -> 局部形貌 -> 配准 -> 融合 -> 缺陷。

目前（v0）只做到配准：读视频 → 局部形貌 → 跟踪/关键帧/回环/位姿图 → GelSLAM 原法拼网格。
"""
import datetime
import glob
import logging
import json
import os
import time

import cv2
import yaml

from tactile.io import project as proj_io
from tactile.io.paths import REPO_ROOT
from tactile.io.scan import iter_video_frames, read_scan
from tactile.registration import RegistrationSession
from tactile.sensor import LocalShapeEstimator, frame_arrays_mm

logger = logging.getLogger("tactile.pipeline")

DEFAULT_CONFIG_PATH = os.path.join(REPO_ROOT, "configs", "default.yaml")


def load_config(path=None):
    """读参数文件，默认 configs/default.yaml。"""
    with open(path or DEFAULT_CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def setup_logging(log_dir):
    """统一配置日志：logger "tactile" 下所有模块同时写到终端（INFO）和 logs/run_*.log（DEBUG）。

    :return: 日志文件路径。
    """
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S.log"))
    root = logging.getLogger("tactile")
    root.setLevel(logging.DEBUG)
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setLevel(os.environ.get("TACTILE_LOG_LEVEL", "INFO"))
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)
    root.propagate = False
    return log_path


def run(input_dir, project_dir, config, progress_callback=None):
    """跑一次处理：读输入 → 局部形貌 → 配准 → 写项目文件夹。

    :param input_dir: 输入文件夹（raw/<扫描名>/ 或 GelSLAM 数据集的物体文件夹）。
    :param project_dir: 输出的项目文件夹（不存在会新建；已存在则覆盖本流程写的文件）。
    :param config: 参数字典（load_config() 的结果）。
    :param progress_callback: 可选 callback(stage, progress, log_line, **details)，每 50 帧及阶段边界通知。
    :return: 字典，含各阶段耗时和关键帧数等摘要。
    """
    proj_io.make_project_dirs(project_dir)
    log_path = setup_logging(os.path.join(project_dir, "logs"))
    logger.info("项目文件夹 %s，日志 %s", project_dir, log_path)
    t_start = time.time()

    scan = read_scan(input_dir, (config.get("tracking_eval") or {}).get("calibration"))
    proj_io.write_config_used(project_dir, config)
    proj_io.write_project_yaml(project_dir, scan.input_dir, scan.mm_per_px, scan.width, scan.height)

    cap = cv2.VideoCapture(scan.video_path)
    total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    def report(stage, progress, line="", **details):
        if progress_callback:
            progress_callback(stage, progress, line, total_frames=total_frames, **details)
    report("sensor", 0, "正在加载标定模型", current_frame=0)

    # 局部形貌 + 配准，逐帧进行
    background_image = None
    if scan.background_path is not None:
        background_image = cv2.imread(scan.background_path)
        if background_image is None:
            raise IOError(f"读不了背景图 {scan.background_path}")
    estimator = LocalShapeEstimator(scan.calibration_path, scan.mm_per_px, config["sensor"], scan.background_frames,
                                    background_image=background_image)
    session = RegistrationSession(scan.mm_per_px, config["registration"])
    t_sensor = 0.0
    t_reg = 0.0
    n_frames = 0
    for fid, image in iter_video_frames(scan):
        n_frames += 1
        t0 = time.time()
        frame = estimator.process(image)
        t1 = time.time()
        t_sensor += t1 - t0
        if frame is not None:
            session.process_frame(frame, fid)
        t_reg += time.time() - t1
        if n_frames % 50 == 0:
            logger.info("已处理 %d 帧，关键帧 %d 个", n_frames, session.keyframedb.size())
            ratio = min(.99, n_frames / total_frames) if total_frames else 0
            report("sensor", ratio, current_frame=n_frames, elapsed_s=t_sensor)
            report("registration", ratio * .95, current_frame=n_frames, elapsed_s=t_reg)
    logger.info("视频读完：共 %d 帧", n_frames)

    if not n_frames:
        raise ValueError("视频无法解码，未读取到任何帧")
    total_frames = n_frames
    report("sensor", 1, "形貌计算完成", current_frame=n_frames, elapsed_s=t_sensor)
    report("registration", .95, "正在整理覆盖图", current_frame=n_frames, elapsed_s=t_reg)
    t0 = time.time()
    mesh_started = None
    def finalize_progress(stage, progress, line):
        nonlocal mesh_started
        if stage == "meshing" and mesh_started is None:
            mesh_started = time.time()
        elapsed = time.time() - mesh_started if stage == "meshing" else t_reg + time.time() - t0
        report(stage, progress, line, elapsed_s=elapsed)
    result = session.finalize(progress_callback=finalize_progress)
    t_reg += (mesh_started or time.time()) - t0
    report("meshing", .9, "正在保存关键帧与网格")

    # 写 local/（旧的 kf_*.npz 先删掉，免得关键帧变少时残留）
    for old in glob.glob(os.path.join(project_dir, "local", "kf_*.npz")):
        os.remove(old)
    for kf in session.keyframedb.keyframes:
        arrays = frame_arrays_mm(kf, scan.mm_per_px)
        proj_io.write_keyframe_npz(proj_io.keyframe_npz_path(project_dir, kf.kid), **arrays)
    proj_io.write_keyframes_csv(os.path.join(project_dir, "local", "keyframes.csv"), result["keyframes"])

    # 写 registration/
    reg_dir = os.path.join(project_dir, "registration")
    proj_io.write_poses_csv(os.path.join(reg_dir, "poses.csv"), result["poses"])
    proj_io.write_edges_csv(os.path.join(reg_dir, "edges.csv"), result["edges"])
    proj_io.write_mesh_ply(os.path.join(reg_dir, "baseline_mesh.ply"), result["vertices_mm"], result["faces"])
    # 跟踪评测用（接口约定 v0.5）：位姿图起点系，不做世界系变换
    proj_io.write_poses_csv(os.path.join(reg_dir, "poses_odometry.csv"), result["poses_odometry"])
    proj_io.write_frame_poses_csv(os.path.join(reg_dir, "frame_poses.csv"), result["frame_poses"], n_frames)
    proj_io.write_frame_poses_csv(os.path.join(reg_dir, "frame_poses_odometry.csv"),
                                  result["frame_poses_odometry"], n_frames)

    summary = {
        "n_frames": n_frames,
        "n_keyframes": len(result["keyframes"]),
        "n_vertices": int(len(result["vertices_mm"])),
        "n_faces": int(len(result["faces"])),
        "runtime_s": {"sensor": round(t_sensor, 1), "registration": round(t_reg, 1),
                      "meshing": round(time.time() - (mesh_started or t0), 1),
                      "total": round(time.time() - t_start, 1)},
    }
    with open(os.path.join(reg_dir, "summary.json"), "w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    report("meshing", 1, "结果保存完成", elapsed_s=time.time() - (mesh_started or t0))
    logger.info("完成：%s", summary)
    return summary
