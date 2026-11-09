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
    """

    input_dir: str          # 输入文件夹
    video_path: str         # 视频文件
    calibration_path: str   # 标定模型 nnmodel.pth 的绝对路径
    mm_per_px: float        # 每像素多少毫米
    width: int              # 处理用图像宽
    height: int             # 处理用图像高
    fps: float
    background_frames: int | None
    source: str             # "gelslam_dataset" 或 "raw"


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
        video_path=os.path.join(input_dir, "video.avi"),
        calibration_path=os.path.normpath(resolve_in_data_root(meta["calibration"])),
        mm_per_px=float(meta["mm_per_px"]),
        width=int(meta["width"]),
        height=int(meta["height"]),
        fps=float(meta.get("fps", 25)),
        background_frames=meta.get("background_frames"),
        source="raw",
    )


def read_scan(input_dir):
    """自动判断输入文件夹的格式并读取。有 meta.yaml 按 raw 读，有 config.yaml 按 GelSLAM 数据集读。"""
    if os.path.isfile(os.path.join(input_dir, "meta.yaml")):
        scan = read_raw_scan(input_dir)
    elif os.path.isfile(os.path.join(input_dir, "config.yaml")):
        scan = read_gelslam_dataset(input_dir)
    else:
        raise FileNotFoundError(f"{input_dir} 里既没有 meta.yaml 也没有 config.yaml，认不出格式")
    if not os.path.isfile(scan.video_path):
        raise FileNotFoundError(f"找不到视频 {scan.video_path}")
    if not os.path.isfile(scan.calibration_path):
        raise FileNotFoundError(f"找不到标定模型 {scan.calibration_path}")
    logger.info("输入格式 %s，视频 %s", scan.source, scan.video_path)
    logger.info("标定模型 %s，mm_per_px=%.4f，图像 %dx%d", scan.calibration_path,
                scan.mm_per_px, scan.width, scan.height)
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
