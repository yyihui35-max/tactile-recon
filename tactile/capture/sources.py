"""回放时使用的图片文件夹帧来源。"""

import os
import time

import cv2


class ImageFolderSource:
    """按文件名顺序逐张读取文件夹中的图片，行为与 FileSource 相近。"""

    def __init__(self, path, interval_s=1.0):
        self.path = os.path.abspath(path)
        if not os.path.isdir(self.path):
            raise FileNotFoundError("找不到图片文件夹：" + self.path)
        extensions = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        self.paths = [
            os.path.join(self.path, name)
            for name in sorted(os.listdir(self.path))
            if name.lower().endswith(extensions)
        ]
        if not self.paths:
            raise ValueError("文件夹里没有可读取的图片：" + self.path)
        self.width = 0
        self.height = 0
        self.fps = 1.0 / max(float(interval_s), 0.01)
        self.interval_s = max(float(interval_s), 0.0)
        self._next_time = 0.0
        self._index = 0

    def read(self):
        """每次调用返回一张 BGR 图，读完后返回 (False, None)。"""
        if self._index >= len(self.paths):
            return False, None
        delay = self._next_time - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        image = cv2.imread(self.paths[self._index], cv2.IMREAD_COLOR)
        if image is None:
            raise IOError("打不开图片：" + self.paths[self._index])
        self._index += 1
        self.height, self.width = image.shape[:2]
        self._next_time = time.monotonic() + self.interval_s
        return True, image

    def release(self):
        """图片文件不需要额外关闭。"""
        return None
