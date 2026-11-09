"""局部形貌：标定，以及单帧图像 -> 法向图、高度图、曲率图、接触掩码。"""
import tactile  # noqa: F401  确保 third_party 已加入搜索路径
from tactile.sensor.local_shape import LocalShapeEstimator, frame_arrays_mm
