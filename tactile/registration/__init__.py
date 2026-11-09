"""配准：帧间跟踪、关键帧、回环检测、位姿图优化（从 GelSLAM 移植，去掉 ROS）。"""
import tactile  # noqa: F401  确保 third_party 已加入搜索路径
from tactile.registration.session import RegistrationSession
