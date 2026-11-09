"""帧间跟踪：决定哪些帧是关键帧、什么时候开新跟踪段。从 GelSLAM core/tracker.py 移植。

改动：
- 背景估计挪到 tactile.sensor（tracker 收到的已经是算好的 Frame）。
- ROS 消息换成 NewKeyFrame / FrameResult 两个 dataclass，不再经过 CvBridge。
- 每帧多带一个"视频帧号"，写 keyframes.csv 用。GelSLAM 自己的 fid 只数接触帧，这里改名 contact_fid。
跟踪逻辑（track 函数里的分支）逐行照抄原版第 132-304 行。
"""
import logging
from dataclasses import dataclass

import numpy as np
from normalflow.registration import LoseTrackError, normalflow

logger = logging.getLogger("tactile.registration")


@dataclass
class NewKeyFrame:
    """tracker 新产生的关键帧，代替原版 KeyFrameMsg。

    frame：normalflow 的 Frame（H 像素）；kid：关键帧编号；contact_fid：第几个接触帧（原版的 fid）；
    fid：视频帧号；is_new_trial：是否新段开头；ref_T_curr：本帧 → 上一关键帧，平移单位米。
    """
    frame: object
    kid: int
    contact_fid: int
    fid: int
    is_new_trial: bool
    ref_T_curr: np.ndarray


@dataclass
class FrameResult:
    """当前帧的跟踪结果，代替原版 FrameMsg（离线流程只用来打日志）。"""
    contact_fid: int
    fid: int
    ref_kid: int
    ref_T_curr: np.ndarray


class Tracker:
    """帧间跟踪器。每个接触帧都和"当前参考关键帧"做 NormalFlow 配准。"""

    def __init__(self, mm_per_px, track_config):
        """
        :param mm_per_px: 每像素多少毫米（GelSLAM 里叫 ppmm）。
        :param track_config: 配置里 registration.track 一节，含 scr_threshold、ccs_threshold。
        """
        self.ppmm = mm_per_px
        self.track_config = track_config
        self.prev_in_contact_flag = False
        self.prev_is_keyframe_flag = False
        self.ref_T_prev = np.eye(4, dtype=np.float32)
        self.prev_frame = None
        self.prev_video_fid = -1
        self.curr_kid = -1
        self.ref_frame = None
        self.curr_fid = -1

    def _normalflow(self, frame):
        """当前参考关键帧 → frame 的 NormalFlow 配准，失败抛 LoseTrackError。"""
        return normalflow(
            self.ref_frame.N, self.ref_frame.C, self.ref_frame.H, self.ref_frame.L,
            frame.N, frame.C, frame.H, frame.L,
            np.linalg.inv(self.ref_T_prev),
            self.ppmm,
            scr_threshold=self.track_config["scr_threshold"],
            ccs_threshold=self.track_config["ccs_threshold"],
        )

    def _start_new_trial(self, frame, video_fid, reason):
        """把当前帧设为关键帧并开一个新跟踪段。"""
        self.curr_kid += 1
        logger.info("新跟踪段（%s）：关键帧 kid=%d，视频帧 %d", reason, self.curr_kid, video_fid)
        kf = NewKeyFrame(frame, self.curr_kid, self.curr_fid, video_fid, True, np.eye(4, dtype=np.float32))
        self.prev_in_contact_flag = True
        self.prev_is_keyframe_flag = True
        self.ref_T_prev = np.eye(4, dtype=np.float32)
        self.prev_frame = frame
        self.prev_video_fid = video_fid
        self.ref_frame = frame
        return kf

    def _tracked(self, frame, video_fid, curr_T_ref):
        """当前帧跟踪成功（普通帧，不是关键帧）。"""
        self.prev_in_contact_flag = True
        self.prev_is_keyframe_flag = False
        self.ref_T_prev = np.linalg.inv(curr_T_ref)
        self.prev_frame = frame
        self.prev_video_fid = video_fid
        logger.debug("普通帧：接触帧 %d，视频帧 %d", self.curr_fid, video_fid)

    def track(self, frame, video_fid):
        """跟踪一帧。

        :param frame: sensor 模块算出的 Frame（有 G、H、C、N、L、is_contacted）。
        :param video_fid: 这一帧在视频里的帧号。
        :return: None（没接触）；或 (FrameResult, [NewKeyFrame, ...])，列表里是这一帧新产生的关键帧（0~2 个）。
        """
        if not frame.is_contacted:
            logger.debug("跳过视频帧 %d：没接触", video_fid)
            self.prev_in_contact_flag = False
            return None
        self.curr_fid += 1
        new_kfs = []
        if not self.prev_in_contact_flag:
            # 新接触开始：开新段
            new_kfs.append(self._start_new_trial(frame, video_fid, "新接触"))
        else:
            try:
                self._tracked(frame, video_fid, self._normalflow(frame))
            except LoseTrackError:
                if self.prev_is_keyframe_flag:
                    # 上一帧就是关键帧还跟丢，说明跳变太大：当前帧开新段
                    new_kfs.append(self._start_new_trial(frame, video_fid, "跟踪失败"))
                else:
                    # 把上一帧设为关键帧（不开新段）
                    self.curr_kid += 1
                    logger.info("新关键帧：kid=%d，视频帧 %d", self.curr_kid, self.prev_video_fid)
                    new_kfs.append(NewKeyFrame(self.prev_frame, self.curr_kid, self.curr_fid - 1,
                                               self.prev_video_fid, False, self.ref_T_prev))
                    self.prev_in_contact_flag = True
                    self.prev_is_keyframe_flag = True
                    self.ref_T_prev = np.eye(4, dtype=np.float32)
                    self.ref_frame = self.prev_frame
                    # 再试当前帧能不能跟上新关键帧
                    try:
                        self._tracked(frame, video_fid, self._normalflow(frame))
                    except LoseTrackError:
                        new_kfs.append(self._start_new_trial(frame, video_fid, "跟踪失败"))
        result = FrameResult(self.curr_fid, video_fid, self.curr_kid, self.ref_T_prev)
        return result, new_kfs
