"""录制用的基础工具：打开 Mac 摄像头、按 gs_sdk 的规则裁剪缩放、写 FFV1 无损视频。

这个文件不 import third_party/gs_sdk/gs_device.py（它只能在 Linux 上用），
其中 resize_crop 是照着它的原版重写的，结果逐像素相同。
"""

import logging
import os
import time

import cv2
import numpy as np
import yaml

logger = logging.getLogger("tactile.capture")

# 刚打开摄像头时经常有黑帧，先读掉这么多帧再交给调用者
_OPEN_DISCARD_FRAMES = 10

# 打不开摄像头时附在异常里的提示
PERMISSION_HINT = (
    "如果是第一次用，请去“系统设置 → 隐私与安全性 → 摄像头”"
    "里允许终端（或你运行脚本的程序），然后重新运行。"
)


def resize_crop(img, imgw, imgh):
    """照 gs_sdk 的 resize_crop 把原始画面裁剪、缩放到 imgw×imgh。

    规则：四边各裁掉 1/7，再为保持宽高比多裁一点，最后用 cv2.resize 缩放。
    这个函数和 gs_sdk/gs_device.py 里的原版逐像素相同。

    :param img: (h, w, 3) 的 BGR 图像。
    :param imgw: 输出宽（例如 320）。
    :param imgh: 输出高（例如 240）。
    :return: (imgh, imgw, 3) 的 BGR 图像。
    """
    # 注意：原版里 border_size_x 是按“行数”（高）算的，border_size_y 是按“列数”（宽）算的
    border_size_x, border_size_y = int(img.shape[0] * (1 / 7)), int(
        np.floor(img.shape[1] * (1 / 7))
    )
    cropped_imgh = img.shape[0] - 2 * border_size_x
    cropped_imgw = img.shape[1] - 2 * border_size_y

    # 为了保持宽高比，再额外裁掉一点
    extra_border_h = 0
    extra_border_w = 0
    if cropped_imgh * imgw / imgh > cropped_imgw + 1e-8:
        extra_border_h = int(cropped_imgh - cropped_imgw * imgh / imgw)
    elif cropped_imgh * imgw / imgh < cropped_imgw - 1e-8:
        extra_border_w = int(cropped_imgw - cropped_imgh * imgw / imgh)

    img = img[
        border_size_x + extra_border_h : img.shape[0] - border_size_x,
        border_size_y + extra_border_w : img.shape[1] - border_size_y,
    ]
    return cv2.resize(img, (imgw, imgh))


def open_camera(index, native_size=None):
    """用 AVFoundation 打开编号为 index 的摄像头。

    Mac 上只能用编号 0、1、2… 试，不能按名字找。打开后会先读掉 10 帧，
    因为刚打开时经常有黑帧。native_size=(宽, 高) 时尝试设置原始分辨率；
    摄像头不一定支持，调用者应该再用 CAP_PROP 读实际大小。

    :return: cv2.VideoCapture 对象。
    :raises RuntimeError: 打不开时，异常信息里带权限提示。
    """
    cap = cv2.VideoCapture(int(index), cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("打不开编号 {} 的摄像头。{}".format(index, PERMISSION_HINT))

    if native_size is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(native_size[0]))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(native_size[1]))

    # 丢掉开头的黑帧；读失败也不在这里报错，交给调用者决定
    for _ in range(_OPEN_DISCARD_FRAMES):
        ok, _frame = cap.read()
        if not ok:
            break
    return cap


class FileSource:
    """把视频文件当成摄像头用，行为模仿 cv2.VideoCapture。

    没有传感器时，用它把一段现成视频“录”一遍。
    """

    def __init__(self, path):
        """打开视频文件，并记下它的宽、高和帧率。"""
        self.path = os.path.abspath(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise RuntimeError("打不开视频文件：{}".format(self.path))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))

    def read(self):
        """读一帧，返回 (是否成功, BGR 图像)；读完返回 (False, None)。"""
        return self.cap.read()

    def release(self):
        """关闭视频文件。"""
        self.cap.release()


def to_processing_size(img, width, height):
    """把原始画面变成处理用的 width×height。

    已经是这个大小就原样返回，裁剪方式记作 "none"；否则调 resize_crop，
    裁剪方式记作 "gs_sdk_resize_crop"。

    :return: (处理后的图像, 裁剪方式字符串)
    """
    if img.shape[1] == int(width) and img.shape[0] == int(height):
        return img, "none"
    return resize_crop(img, int(width), int(height)), "gs_sdk_resize_crop"


class ScanWriter:
    """写一组扫描：新建文件夹、写 FFV1 无损视频、记时间戳、最后写 meta.yaml。

    用法：
        writer = ScanWriter(folder, 320, 240, 25.0)
        writer.save_native(第一张原始画面)
        writer.write(处理成 320×240 的帧)   # 每帧都写
        summary = writer.close(meta)          # 写 timestamps.csv 和 meta.yaml
    """

    def __init__(self, folder, width, height, fps_hint):
        """新建文件夹和 video.avi。

        :param folder: 扫描文件夹，必须不存在（已存在就抛 FileExistsError）。
        :param width: 视频宽（320）。
        :param height: 视频高（240）。
        :param fps_hint: 写进视频文件头的名义帧率；实际帧率最后由时间戳算。
        """
        self.folder = os.path.abspath(folder)
        if os.path.exists(self.folder):
            raise FileExistsError("文件夹已存在，不覆盖：{}".format(self.folder))

        os.makedirs(self.folder)
        self.width = int(width)
        self.height = int(height)
        self.fps_hint = float(fps_hint)
        self.video_path = os.path.join(self.folder, "video.avi")

        fourcc = cv2.VideoWriter_fourcc(*"FFV1")
        self.writer = cv2.VideoWriter(
            self.video_path, fourcc, self.fps_hint, (self.width, self.height)
        )
        if not self.writer.isOpened():
            # 别留下一个空文件夹和一个 0 字节视频
            self.writer.release()
            try:
                os.remove(self.video_path)
            except OSError:
                pass
            try:
                os.rmdir(self.folder)
            except OSError:
                pass
            raise RuntimeError(
                "FFV1 视频写入器打不开。OpenCV 需要带 FFmpeg 支持；"
                "请把这个错误报给主控，不要自己改成别的编码。"
            )

        self.timestamps = []
        self._closed = False

    def write(self, frame):
        """写一帧（必须是 width×height 的 BGR 图），并记下写入时刻。"""
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            raise ValueError(
                "帧大小是 {}×{}，不是 {}×{}".format(
                    frame.shape[1], frame.shape[0], self.width, self.height
                )
            )
        self.writer.write(frame)
        self.timestamps.append(time.perf_counter())

    def save_native(self, img):
        """把录制开始时的原始分辨率画面存成 first_native.png。"""
        path = os.path.join(self.folder, "first_native.png")
        if not cv2.imwrite(path, img):
            raise IOError("写不了 " + path)
        logger.info("原始画面已存：%s（%d×%d）", path, img.shape[1], img.shape[0])
        return path

    def close(self, meta_dict):
        """关视频，写 timestamps.csv 和 meta.yaml。

        meta_dict 里的 fps 如果是 None，就按时间戳算实测帧率并四舍五入到 1 位小数；
        如果是数字（比如 --source 时源视频自己的帧率），就照原样写。

        :return: 摘要字典，含帧数、时长、实测帧率。
        """
        if self._closed:
            raise RuntimeError("这个 ScanWriter 已经关闭过了")
        self._closed = True
        self.writer.release()

        n_frames = len(self.timestamps)
        if n_frames >= 2:
            duration = self.timestamps[-1] - self.timestamps[0]
            measured_fps = (n_frames - 1) / duration if duration > 0 else self.fps_hint
        else:
            duration = 0.0
            measured_fps = self.fps_hint

        fps = meta_dict.get("fps")
        if fps is None:
            meta_dict["fps"] = round(float(measured_fps), 1)
        else:
            meta_dict["fps"] = round(float(fps), 1)

        # timestamps.csv：帧号 + 相对第一帧的秒数
        first = self.timestamps[0] if self.timestamps else 0.0
        timestamp_path = os.path.join(self.folder, "timestamps.csv")
        with open(timestamp_path, "w", encoding="utf-8") as f:
            f.write("frame,t_s\n")
            for index, stamp in enumerate(self.timestamps):
                f.write("{},{:.6f}\n".format(index, stamp - first))

        # meta.yaml：字段顺序按接口约定
        meta_path = os.path.join(self.folder, "meta.yaml")
        with open(meta_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(meta_dict, f, sort_keys=False, allow_unicode=True)

        logger.info("视频：%s（%d 帧）", self.video_path, n_frames)
        logger.info("时间戳：%s", timestamp_path)
        logger.info("采集信息：%s", meta_path)
        return {
            "n_frames": n_frames,
            "duration_s": duration,
            "measured_fps": measured_fps,
        }
