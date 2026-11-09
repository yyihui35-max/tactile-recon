"""命令行入口：读一段扫描视频，做局部形貌 + 配准，结果写进项目文件夹。

用法（在 tactile-recon 文件夹里）：
    python scripts/run_registration.py --input <输入文件夹> --project <项目名> [--config configs/default.yaml]

例子：
    python scripts/run_registration.py \
        --input ../TactileData/reference/gelslam_dataset/reconstruction_dataset/bodhi_seed \
        --project bodhi_seed_v0

结果写到 数据根目录/projects/<项目名>/（数据根目录默认 ../TactileData，可用环境变量 TACTILE_DATA 改）。
"""
import os

# 和 GelSLAM 原版一样限制成单线程（gelslam_offline.py 第 3-4 行），必须在 import numpy 之前设置
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tactile import pipeline  # noqa: E402
from tactile.io import project as proj_io  # noqa: E402


def main():
    """解析参数并调用 pipeline.run。"""
    parser = argparse.ArgumentParser(description="局部形貌 + 配准（GelSLAM 离线流程移植版）")
    parser.add_argument("--input", required=True, help="输入文件夹：raw/<扫描名>/ 或 GelSLAM 数据集的物体文件夹")
    parser.add_argument("--project", required=True, help="项目名，结果写到 projects/<项目名>/")
    parser.add_argument("--config", default=None, help="参数文件，默认 configs/default.yaml")
    args = parser.parse_args()

    config = pipeline.load_config(args.config)
    pipeline.run(args.input, proj_io.project_dir(args.project), config)


if __name__ == "__main__":
    main()
