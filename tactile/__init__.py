"""tactile：触觉大面积形貌重构的算法核心包。不含任何界面代码。"""
import os
import sys

# 把 third_party 加入搜索路径，这样就能直接 import gs_sdk、normalflow（作者原版，不修改）
_THIRD_PARTY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party")
if _THIRD_PARTY not in sys.path:
    sys.path.insert(0, _THIRD_PARTY)
