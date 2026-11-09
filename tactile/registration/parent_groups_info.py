"""组（parent group）管理：回环把不同跟踪段连起来时，把它们合并成一组。

从 GelSLAM core/parent_groups_info.py 原样移植（去掉 pickle 存盘）。
parent_groups[段号] = 这一段现在归属的组号；组号就是组里某一段的段号。
"""
import numpy as np


class ParentGroupsInfo:
    """记录每个跟踪段属于哪个组，以及每组有多少关键帧。"""

    def __init__(self):
        self.parent_groups = []
        self.parent_group_sizes = []

    def get_largest_parent_group(self):
        """关键帧最多的组的组号（并列时取编号小的）。"""
        return np.argmax(self.parent_group_sizes)

    def get_parent_group(self, kidx, keyframedb):
        """第 kidx 个关键帧所在的组号。"""
        return self.parent_groups[keyframedb[kidx].trial_group]

    def update_wrt_new_keyframes(self, keyframedb, updated_size, targeted_size):
        """新关键帧入组：新段开头就新建一组，否则所在组大小加一。"""
        for kidx in range(updated_size, targeted_size):
            keyframe = keyframedb[kidx]
            if keyframe.is_new_trial():
                self.parent_groups.append(keyframe.trial_group)
                self.parent_group_sizes.append(1)
            else:
                parent_group = self.parent_groups[keyframe.trial_group]
                self.parent_group_sizes[parent_group] += 1

    def update_wrt_loop_closure(self, keyframedb, tar_kidx, matched_kidxs, updated_size):
        """根据回环结果合并组。parent_groups_info.py 第 65 行，逻辑原样。

        :return: (original_member_kidxs 原来就在合并后组里的关键帧,
                  new_member_kidxs 新并进来的关键帧,
                  other_kidxs 本轮新加但属于别的组的关键帧,
                  removed_trial_groups 被并掉的组号列表)
        """
        tar_parent_group = self.get_parent_group(tar_kidx, keyframedb)
        merging_parent_groups = [tar_parent_group]
        for ref_kidx in matched_kidxs:
            ref_parent_group = self.get_parent_group(ref_kidx, keyframedb)
            if ref_parent_group != tar_parent_group:
                if ref_parent_group not in merging_parent_groups:
                    merging_parent_groups.append(ref_parent_group)

        original_member_kidxs = []
        new_member_kidxs = []
        other_kidxs = []
        removed_trial_groups = []
        if len(merging_parent_groups) > 1:
            merging_parent_group_sizes = []
            for parent_group in merging_parent_groups:
                merging_parent_group_sizes.append(self.parent_group_sizes[parent_group])
            # 合并到最大的那组（并列时取列表里靠前的，也就是目标关键帧所在组）
            new_parent_group = merging_parent_groups[np.argmax(merging_parent_group_sizes)]
            for kidx in range(updated_size):
                parent_group = self.get_parent_group(kidx, keyframedb)
                if parent_group == new_parent_group:
                    original_member_kidxs.append(kidx)
                elif parent_group in merging_parent_groups:
                    new_member_kidxs.append(kidx)
            for kidx in range(updated_size, tar_kidx + 1):
                parent_group = self.get_parent_group(kidx, keyframedb)
                if parent_group in merging_parent_groups:
                    new_member_kidxs.append(kidx)
                else:
                    other_kidxs.append(kidx)
            for i in range(len(self.parent_groups)):
                if self.parent_groups[i] in merging_parent_groups:
                    self.parent_groups[i] = new_parent_group
            self.parent_group_sizes[new_parent_group] = np.sum(merging_parent_group_sizes)
            for parent_group in merging_parent_groups:
                if parent_group != new_parent_group:
                    self.parent_group_sizes[parent_group] = 0
                    removed_trial_groups.append(parent_group)
        else:
            for kidx in range(updated_size):
                parent_group = self.get_parent_group(kidx, keyframedb)
                if parent_group == tar_parent_group:
                    original_member_kidxs.append(kidx)
            for kidx in range(updated_size, tar_kidx + 1):
                parent_group = self.get_parent_group(kidx, keyframedb)
                if parent_group == tar_parent_group:
                    new_member_kidxs.append(kidx)
                else:
                    other_kidxs.append(kidx)
        return original_member_kidxs, new_member_kidxs, other_kidxs, removed_trial_groups
