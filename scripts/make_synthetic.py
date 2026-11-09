"""命令行入口：生成一份合成测试数据。

用法：
    python scripts/make_synthetic.py --out <项目文件夹> [--config configs/synthetic.yaml] [--seed 0]
"""

import argparse
import logging
import sys
from pathlib import Path

# 把仓库根目录加进 sys.path，这样脚本能 import tactile 包
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tactile.synthetic import generator

DEFAULT_CONFIG = REPO_ROOT / "configs" / "synthetic.yaml"


def parse_args(argv=None):
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="生成已知答案的合成触觉扫描数据")
    parser.add_argument(
        "--out",
        required=True,
        help="输出项目文件夹，例如 ~/TactileProject/TactileData/projects/20261109_synthetic_v1",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG),
        help="参数文件路径，默认是仓库里的 configs/synthetic.yaml",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="随机种子，同一个 seed 结果相同（默认 0）",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """读参数、生成项目、写日志。"""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger("tactile.synthetic")

    config = generator.load_config(args.config)
    logger.info("参数文件：%s", args.config)
    logger.info("随机种子：%d", args.seed)
    logger.info("输出目录：%s", args.out)

    summary = generator.generate_project(args.out, config, seed=args.seed)

    logger.info(
        "完成：%d 块，耗时 %.2f 秒，输出在 %s",
        summary["n_keyframes"],
        summary["elapsed_s"],
        summary["out_dir"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
