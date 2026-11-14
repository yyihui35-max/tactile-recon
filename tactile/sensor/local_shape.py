"""局部形貌：单帧 GelSight 图像 → 梯度 G、高度 H、接触掩码 C、法向 N、曲率 L。

是对 gs_sdk.Reconstructor 和 normalflow.utils.Frame 的一层包装，算法本身原样调用作者代码。
另外把 GelSLAM tracker 里"开头若干帧求平均当背景"的逻辑挪到了这里（tracker.py 第 95-131 行）。

单位：H 和 gs_sdk 一样以【像素】为单位（配准算法内部按像素用），写文件时再乘 mm_per_px。
"""
import logging

import numpy as np
from gs_sdk.gs_reconstruct import Reconstructor
from normalflow.utils import Frame

logger = logging.getLogger("tactile.sensor")


class LocalShapeEstimator:
    """逐帧计算局部形貌。

    用法：每来一帧调用 process(image)。前 background_frames 帧用来估计背景，返回 None；
    之后每帧返回一个 normalflow 的 Frame 对象（属性 G、H、C、N、L、is_contacted）。
    如果给了 background_image，就直接用它当背景，第 0 帧起每帧都返回 Frame。
    """

    def __init__(self, calibration_path, mm_per_px, sensor_config, background_frames=None, background_image=None):
        """
        :param calibration_path: 标定模型 nnmodel.pth 路径。
        :param mm_per_px: 每像素多少毫米。
        :param sensor_config: 配置文件里 sensor: 一节（字典）。
        :param background_frames: 背景帧数；None 时用 sensor_config["background_frames"]。
        :param background_image: (h, w, 3) BGR 背景图；给了就不再用开头的帧估计背景。
        """
        self.mm_per_px = mm_per_px
        self.cfg = sensor_config
        self.n_bg = int(background_frames if background_frames is not None
                        else sensor_config["background_frames"])
        # gs_sdk 原版：Reconstructor(model_path, contact_mode="standard", device="cpu")
        self.recon = Reconstructor(calibration_path, contact_mode=sensor_config["contact_mode"])
        self.bg_images = []
        self.bg_image = None
        if background_image is not None:
            self.bg_image = background_image
            self.recon.load_bg(self.bg_image)
            logger.info("背景已载入（外部背景图，%dx%d）", background_image.shape[1], background_image.shape[0])

    @property
    def background_ready(self):
        """背景是否已经估计好。"""
        return self.bg_image is not None

    def process(self, image):
        """处理一帧图像。

        :param image: (h, w, 3) uint8 BGR 图像。
        :return: 背景还没收集够时返回 None；否则返回 Frame（H 单位像素）。
        """
        if self.bg_image is None:
            self.bg_images.append(image)
            if len(self.bg_images) == self.n_bg:
                # 和 GelSLAM 一样：直接求平均（float64），不做接触检查（离线版 skip_background_check=True）
                self.bg_image = np.mean(self.bg_images, axis=0)
                self.recon.load_bg(self.bg_image)
                self.bg_images = []
                logger.info("背景已估计（前 %d 帧求平均）", self.n_bg)
            return None
        G, H, C = self.recon.get_surface_info(
            image,
            self.mm_per_px,
            color_dist_threshold=self.cfg["color_dist_threshold"],
            height_threshold=self.cfg["height_threshold"],
        )
        # Frame 里做了：接触掩码腐蚀、G→N、G→L、判断接触像素数是否够
        return Frame(G, H, C, contact_threshold=self.cfg["contact_threshold"])


def frame_arrays_mm(frame, mm_per_px):
    """把 Frame 转成要写进 local/kf_XXXX.npz 的数组字典，H 换算成 mm。"""
    return {
        "H_mm": frame.H.astype(np.float32) * np.float32(mm_per_px),
        "G": frame.G,
        "N": frame.N,
        "L": frame.L,
        "C": frame.C,
    }
