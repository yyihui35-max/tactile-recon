"""批量跑 GelSLAM 数据集的物体，再和作者的网格比较，汇总成表格。

用法（在 tactile-recon 文件夹里）：

    python scripts/batch_compare.py \
        --dataset-root /Volumes/TactileSSD/GelSLAM/extracted \
        --objects bodhi_seed cherry_seed almond --tag v0

数据目录结构（<根目录> 就是 --dataset-root）：

    <根目录>/reconstruction_dataset/<物体名>/{gelsight.avi, config.yaml}
    <根目录>/gelslam_reconstruction_esults/<物体名>.ply    ← 作者的网格，单位米

每个物体做三步：重建（调用 tactile.pipeline.run）→ 和作者网格比距离 → 可选清理中间文件。
某一步出错只把这个物体记成"失败"，接着跑下一个，不会中断整个批次。

结果写到 数据根目录/checks/<YYYYMMDD_HHMMSS>_batch_compare/，里面有三个文件：
batch_compare.csv、batch_compare.md、batch_compare.log。
数据根目录用 tactile.io.paths.data_root() 取，不往数据集所在的外接盘写任何东西。
"""
import os

# 和 GelSLAM 原版一样限制成单线程（gelslam_offline.py 第 3-4 行），必须在 import numpy 之前设置
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import gc  # noqa: E402
import glob  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tactile import pipeline  # noqa: E402
from tactile.io import project as proj_io  # noqa: E402
from tactile.io.paths import data_root  # noqa: E402
from tactile.metrics.mesh_compare import compare_meshes  # noqa: E402

logger = logging.getLogger("tactile.metrics")

# CSV 的列顺序：前面是本次运行的信息，后面是 compare_meshes() 返回的全部字段
SUMMARY_COLUMNS = ["n_frames", "n_keyframes", "runtime_total_s"]
COMPARE_COLUMNS = [
    "n_vertices_mine",
    "n_vertices_ref",
    "center_offset_mm",
    "mine_to_ref_mean_mm",
    "mine_to_ref_median_mm",
    "mine_to_ref_p95_mm",
    "mine_to_ref_max_mm",
    "ref_to_mine_mean_mm",
    "ref_to_mine_median_mm",
    "ref_to_mine_p95_mm",
    "ref_to_mine_max_mm",
    "chamfer_mm",
]
CSV_COLUMNS = ["object", "status", "error"] + SUMMARY_COLUMNS + COMPARE_COLUMNS


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="批量跑 GelSLAM 数据集并和作者网格比较")
    parser.add_argument("--dataset-root", required=True,
                        help="数据集根目录，里面有 reconstruction_dataset/ 和 "
                             "gelslam_reconstruction_esults/")
    parser.add_argument("--objects", nargs="+", required=True, help="要跑的物体名，空格分开")
    parser.add_argument("--tag", required=True, help="项目名后缀，项目名是 ds_<物体>_<tag>")
    parser.add_argument("--skip-existing", action="store_true",
                        help="项目里已经有 baseline_mesh.ply 就跳过重建，只做比较")
    parser.add_argument("--clean-local", action="store_true",
                        help="比较完后删掉项目的 local/kf_*.npz，其他文件不删")
    parser.add_argument("--config", default=None, help="参数文件，默认 configs/default.yaml")
    return parser.parse_args()


def make_output_dir():
    """在 数据根目录/checks/ 下新建带时间戳的文件夹；同一秒已存在就加 _01、_02。"""
    base = os.path.join(data_root(), "checks",
                        datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_batch_compare")
    folder = base
    index = 1
    while os.path.exists(folder):
        folder = "{}_{:02d}".format(base, index)
        index += 1
    os.makedirs(folder)
    return folder


def setup_logging(out_dir):
    """把 logger "tactile.metrics" 的日志同时写到终端和 out_dir/batch_compare.log。

    propagate=False：不让自己的日志再被 pipeline 配置的 "tactile" 日志重复打印一遍。
    """
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    file_handler = logging.FileHandler(os.path.join(out_dir, "batch_compare.log"), encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)


def clean_local_files(proj_dir):
    """删掉项目里的 local/kf_*.npz（关键帧中间文件，很占空间），其他文件一律不动。"""
    removed = 0
    for path in sorted(glob.glob(os.path.join(proj_dir, "local", "kf_*.npz"))):
        try:
            os.remove(path)
            removed += 1
        except OSError as exc:
            logger.warning("删不掉 %s：%s", path, exc)
    logger.info("已删除 %d 个中间文件 %s", removed, os.path.join(proj_dir, "local", "kf_*.npz"))


def process_one(name, dataset_root, tag, config, skip_existing=False, clean_local=False):
    """跑一个物体：重建（或跳过重建）→ 比较 → 可选清理，返回表格的一行。

    任何一步出错都只记在这一行里（status 写"失败"，error 写错误信息），不往上抛，
    这样批次里的其他物体还能接着跑。
    """
    row = {column: "" for column in CSV_COLUMNS}
    row["object"] = name

    input_dir = os.path.join(dataset_root, "reconstruction_dataset", name)
    ref_path = os.path.join(dataset_root, "gelslam_reconstruction_esults", name + ".ply")
    proj_dir = proj_io.project_dir("ds_{}_{}".format(name, tag))
    mesh_path = os.path.join(proj_dir, "registration", "baseline_mesh.ply")

    start = time.time()
    logger.info("[%s] 开始：输入 %s，项目 %s", name, input_dir, proj_dir)
    try:
        if skip_existing and os.path.exists(mesh_path):
            logger.info("[%s] 已有网格，跳过重建：%s", name, mesh_path)
        else:
            summary = pipeline.run(input_dir, proj_dir, config)
            row["n_frames"] = summary["n_frames"]
            row["n_keyframes"] = summary["n_keyframes"]
            row["runtime_total_s"] = summary["runtime_s"]["total"]
            logger.info("[%s] 重建完成：%d 帧，%d 个关键帧，耗时 %.1f 秒",
                        name, row["n_frames"], row["n_keyframes"], row["runtime_total_s"])

        # 比距离前先确认两个文件都在，路径写清楚，出错时一眼能看出缺哪个
        for path in (mesh_path, ref_path):
            if not os.path.exists(path):
                raise FileNotFoundError("找不到网格文件：{}".format(path))
        row.update(compare_meshes(mesh_path, ref_path))
        row["status"] = "成功"
        logger.info("[%s] 比较完成：我→作者平均 %.4f mm，作者→我平均 %.4f mm，Chamfer %.4f mm",
                    name, row["mine_to_ref_mean_mm"], row["ref_to_mine_mean_mm"], row["chamfer_mm"])

        if clean_local:
            clean_local_files(proj_dir)
    except Exception as exc:  # noqa: BLE001 整个批次不能因为一个物体挂掉
        row["status"] = "失败"
        row["error"] = "{}: {}".format(type(exc).__name__, exc)
        logger.exception("[%s] 失败，继续跑下一个物体", name)
    finally:
        # 每个物体跑完都回收一次内存，作者的网格最大有一百多万个顶点
        gc.collect()
        logger.info("[%s] 结束：状态 %s，本物体耗时 %.1f 秒", name, row["status"], time.time() - start)
    return row


def write_csv(path, rows):
    """写 batch_compare.csv，每个物体一行，列见 CSV_COLUMNS。"""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _format_number(value, digits=4):
    """表格里数字的写法：空值写"—"，浮点数按位数保留，整数原样写。"""
    if value == "" or value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    return "{:.{}f}".format(float(value), digits)


def write_markdown(path, rows, run_time, git_hash):
    """写 batch_compare.md：只放 11 列，表格下面注明运行日期和 git 短哈希。"""
    header = ("| 物体 | 状态 | 帧数 | 关键帧 | 耗时(s) | 我的顶点数 | 作者顶点数 "
              "| 我→作者平均 | 作者→我平均 | Chamfer(mm) |")
    lines = [
        "# GelSLAM 数据集批量对比",
        "",
        header,
        "|" + "---|" * 10,
    ]
    for row in rows:
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            row["object"],
            row["status"],
            _format_number(row["n_frames"]),
            _format_number(row["n_keyframes"]),
            _format_number(row["runtime_total_s"], 1),
            _format_number(row["n_vertices_mine"]),
            _format_number(row["n_vertices_ref"]),
            _format_number(row["mine_to_ref_mean_mm"]),
            _format_number(row["ref_to_mine_mean_mm"]),
            _format_number(row["chamfer_mm"]),
        ))

    lines += ["", "> 运行日期：{}；代码版本：{}。".format(run_time, git_hash or "未知")]

    failed = [row for row in rows if row["status"] == "失败"]
    if failed:
        lines += ["", "失败原因："]
        for row in failed:
            lines.append("- {}：{}".format(row["object"], row["error"]))

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    """解析参数，逐个物体跑，最后写 csv 和 md。"""
    args = parse_args()
    dataset_root = os.path.abspath(os.path.expanduser(args.dataset_root))
    if not os.path.isdir(os.path.join(dataset_root, "reconstruction_dataset")):
        raise SystemExit("数据集根目录下找不到 reconstruction_dataset：{}".format(dataset_root))

    out_dir = make_output_dir()
    setup_logging(out_dir)
    config = pipeline.load_config(args.config)
    run_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    git_hash = proj_io.git_short_hash()

    logger.info("批量对比开始：%d 个物体，tag=%s，数据集 %s",
                len(args.objects), args.tag, dataset_root)
    logger.info("输出文件夹 %s", out_dir)

    rows = []
    for name in args.objects:
        rows.append(process_one(name, dataset_root, args.tag, config,
                                skip_existing=args.skip_existing, clean_local=args.clean_local))

    csv_path = os.path.join(out_dir, "batch_compare.csv")
    md_path = os.path.join(out_dir, "batch_compare.md")
    write_csv(csv_path, rows)
    write_markdown(md_path, rows, run_time, git_hash)

    n_ok = sum(1 for row in rows if row["status"] == "成功")
    logger.info("全部结束：成功 %d 个，失败 %d 个", n_ok, len(rows) - n_ok)
    logger.info("表格：%s", md_path)
    logger.info("CSV：%s", csv_path)


if __name__ == "__main__":
    main()
