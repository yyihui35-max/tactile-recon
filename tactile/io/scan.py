"""读取一次扫描的输入：我们自己的 raw/ 格式，以及 GelSLAM 数据集格式。

两种格式都读成同一个 ScanInfo，后面的模块不用关心数据来自哪里。
"""
import logging
import os
from dataclasses import dataclass

import cv2
import yaml

from tactile.io.paths import resolve_in_data_root

logger = logging.getLogger("tactile.io")


@dataclass
class ScanInfo:
    """一次扫描的基本信息（和接口约定第三部分 meta.yaml 对应）。

    background_frames 为 None 时，由 sensor 模块用配置里的默认值（GelSLAM 原版固定取前 10 帧）。
    background_path 不为 None 时，直接用这张图当背景，不再拿开头的帧求平均（跟踪数据集第 0 帧就在接触）。
    """

    input_dir: str          # 输入文件夹
    video_path: str         # 视频文件
    calibration_path: str   # 标定模型 nnmodel.pth 的绝对路径
    mm_per_px: float        # 每像素多少毫米
    width: int              # 处理用图像宽
    height: int             # 处理用图像高
    fps: float
    background_frames: int | None
    source: str             # "gelslam_dataset"、"raw" 或 "tracking_dataset"
    background_path: str | None = None   # 背景图路径；None 表示用开头若干帧求平均


def read_gelslam_dataset(input_dir):
    """读 GelSLAM 数据集格式的文件夹（gelsight.avi + config.yaml）。

    对应关系见接口约定第六部分：ppmm → mm_per_px，imgw/imgh → width/height，
    calibration_model_path 相对 config.yaml 所在文件夹。
    """
    input_dir = os.path.abspath(input_dir)
    config_path = os.path.join(input_dir, "config.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    device = config["device_config"]
    calib = device["calibration_model_path"]
    if not os.path.isabs(calib):
        calib = os.path.join(os.path.dirname(config_path), calib)
    return ScanInfo(
        input_dir=input_dir,
        video_path=os.path.join(input_dir, "gelsight.avi"),
        calibration_path=os.path.normpath(calib),
        mm_per_px=float(device["ppmm"]),
        width=int(device["imgw"]),
        height=int(device["imgh"]),
        fps=float(device.get("framerate", 25)),
        background_frames=None,
        source="gelslam_dataset",
    )


def read_raw_scan(input_dir):
    """读我们自己的 raw/<扫描名>/ 格式（video.avi + meta.yaml）。

    meta.yaml 里 calibration 是相对数据根目录的路径。
    """
    input_dir = os.path.abspath(input_dir)
    with open(os.path.join(input_dir, "meta.yaml"), "r") as f:
        meta = yaml.safe_load(f)
    return ScanInfo(
        input_dir=input_dir,
        video_path=os.path.join(input_dir, "video.avi" if os.path.isfile(os.path.join(input_dir, "video.avi")) else "gelsight.avi"),
        calibration_path=os.path.normpath(resolve_in_data_root(meta["calibration"])),
        mm_per_px=float(meta["mm_per_px"]),
        width=int(meta["width"]),
        height=int(meta["height"]),
        fps=float(meta.get("fps", 25)),
        background_frames=meta.get("background_frames"),
        source="raw",
    )


TRACKING_MM_PER_PX = 0.0634   # 跟踪数据集没有 config.yaml，按 GelSLAM 默认 ppmm（论文第 V 节同一传感器设置）
TRACKING_FPS = 25.0           # 论文第 V 节：GelSight Mini 25 Hz


def read_tracking_episode(input_dir, calibration_path):
    """读 GelSLAM 跟踪数据集的一段（tracking_dataset/<物体><编号>/）。

    文件夹里有 gelsight.avi、background.png、true_start_T_currs.npy（真值），没有 config.yaml，
    所以标定模型路径要从外面传进来（作者用的是 gelsight3，见任务卡 10）。
    视频第 0 帧就已经在接触，必须用 background.png 当背景。

    :param input_dir: 段文件夹。
    :param calibration_path: 标定模型 nnmodel.pth 路径（绝对路径，或相对数据根目录）。
    """
    input_dir = os.path.abspath(input_dir)
    video_path = os.path.join(input_dir, "gelsight.avi")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"打不开视频 {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return ScanInfo(
        input_dir=input_dir,
        video_path=video_path,
        calibration_path=os.path.normpath(resolve_in_data_root(calibration_path)),
        mm_per_px=TRACKING_MM_PER_PX,
        width=width,
        height=height,
        fps=TRACKING_FPS,
        background_frames=None,
        source="tracking_dataset",
        background_path=os.path.join(input_dir, "background.png"),
    )


def read_scan(input_dir, tracking_calibration=None):
    """自动判断输入文件夹的格式并读取。

    有 meta.yaml 按 raw 读；有 config.yaml 按 GelSLAM 重建数据集读；
    有 true_start_T_currs.npy 按 GelSLAM 跟踪数据集读（这时必须给 tracking_calibration，
    一般是配置文件 tracking_eval.calibration）。
    """
    if os.path.isfile(os.path.join(input_dir, "meta.yaml")):
        scan = read_raw_scan(input_dir)
    elif os.path.isfile(os.path.join(input_dir, "config.yaml")):
        scan = read_gelslam_dataset(input_dir)
    elif os.path.isfile(os.path.join(input_dir, "true_start_T_currs.npy")):
        if not tracking_calibration:
            raise ValueError("跟踪数据集没有 config.yaml，需要在配置文件 tracking_eval.calibration 里指定标定模型")
        scan = read_tracking_episode(input_dir, tracking_calibration)
    else:
        raise FileNotFoundError(f"{input_dir} 里没有 meta.yaml、config.yaml 或 true_start_T_currs.npy，认不出格式")
    if scan.background_path is not None and not os.path.isfile(scan.background_path):
        raise FileNotFoundError(f"找不到背景图 {scan.background_path}")
    if not os.path.isfile(scan.video_path):
        raise FileNotFoundError(f"找不到视频 {scan.video_path}")
    if not os.path.isfile(scan.calibration_path):
        raise FileNotFoundError(f"找不到标定模型 {scan.calibration_path}")
    logger.info("输入格式 %s，视频 %s", scan.source, scan.video_path)
    logger.info("标定模型 %s，mm_per_px=%.4f，图像 %dx%d", scan.calibration_path,
                scan.mm_per_px, scan.width, scan.height)
    if scan.background_path is not None:
        logger.info("背景图 %s（第 0 帧起每帧都处理）", scan.background_path)
    return scan


def iter_video_frames(scan):
    """逐帧读视频，产出 (帧号, BGR 图像)。帧号从 0 开始，就是视频里的第几帧。

    GelSLAM 原版先把整段视频读进内存再处理，这里改成边读边处理，结果相同、省内存。
    如果视频尺寸和 ScanInfo 里的宽高不一致，缩放到 ScanInfo 的大小（GelSLAM 数据集本来就一致，不会缩放）。
    """
    cap = cv2.VideoCapture(scan.video_path)
    if not cap.isOpened():
        raise IOError(f"打不开视频 {scan.video_path}")
    warned = False
    fid = 0
    try:
        while True:
            ret, image = cap.read()
            if not ret:
                break
            if image.shape[1] != scan.width or image.shape[0] != scan.height:
                if not warned:
                    logger.warning("视频尺寸 %dx%d 和设定 %dx%d 不一致，逐帧缩放",
                                   image.shape[1], image.shape[0], scan.width, scan.height)
                    warned = True
                image = cv2.resize(image, (scan.width, scan.height))
            yield fid, image
            fid += 1
    finally:
        cap.release()
