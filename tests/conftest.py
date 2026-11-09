"""pytest 公共设置：把仓库根目录加入搜索路径，测试里就能 import tactile。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
