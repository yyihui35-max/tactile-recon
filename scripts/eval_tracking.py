"""跟踪精度评测：跑 GelSLAM 跟踪数据集的若干段，和动捕真值比，复现论文表 IV。

用法（在 tactile-recon 文件夹里）：

    python scripts/eval_tracking.py --episodes hammer0 small_seed0 --tag v0
    python scripts/eval_tracking.py --episodes all --tag v0 --skip-existing

每段做三步：
1. 用 configs/tracking_eval.yaml（跟踪 CCS 0.85）跑 pipeline.run，项目名 trk_<段名>_<tag>；
   --skip-existing 时如果项目里已有 frame_poses.csv 就跳过。
2. 读真值 true_start_T_currs.npy 和 frame_poses.csv / frame_poses_odometry.csv。
3. 两种方法各算一遍误差：
   - GS-Offline：frame_poses.csv 里 valid=1 且 kept=1 的帧（完整 GelSLAM，回环 + 位姿图优化）。
   - NF-KF：frame_poses_odometry.csv（只靠跟踪链，没有回环）。跟踪段断开时把下一段接在上一段末尾。
   每种方法报 raw（直接比）和 aligned（套用 hammer0 上拟合的手眼变换 X）两行。

手眼变换 X 只在 hammer0 上用 GS-Offline 的逐帧位姿拟合一次，原样用于其他所有段（不每段重拟合）。
如果这次没跑 hammer0，就读 --hand-eye 指定的 json（上次输出文件夹里的 hand_eye.json）。

输出：数据根目录/checks/<YYYYMMDD_HHMMSS>_eval_tracking/
    per_episode.csv、summary.md、hand_eye.json、eval_tracking.log、error_vs_time_<段名>.png
"""
import os

# 和 GelSLAM 原版一样限制成单线程（gelslam_offline.py 第 3-4 行），必须在 import numpy 之前设置
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tactile import pipeline  # noqa: E402
from tactile.io import project as proj_io  # noqa: E402
from tactile.io.paths import REPO_ROOT, data_root  # noqa: E402
from tactile.metrics import tracking_eval as te  # noqa: E402

logger = logging.getLogger("tactile.metrics")

TRACKING_DIR = os.path.join("reference", "gelslam_dataset", "tracking_dataset")
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "configs", "tracking_eval.yaml")
HAND_EYE_EPISODE = "hammer0"
PLOT_EPISODES = ["hammer0", "small_seed0"]
METHODS = ["NF-KF", "GS-Offline"]
CSV_COLUMNS = (["episode", "object", "method", "align", "status", "n_frames", "n_eval", "coverage",
                "n_keyframes", "n_groups"] + te.ERROR_KEYS + ["rot_deg", "trans_mm", "error"])


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="跟踪精度评测（复现 GelSLAM 论文表 IV）")
    parser.add_argument("--episodes", nargs="+", required=True,
                        help="段名，空格分开，如 hammer0 small_seed0；写 all 表示跟踪数据集里全部")
    parser.add_argument("--tag", required=True, help="项目名后缀，项目名是 trk_<段名>_<tag>")
    parser.add_argument("--skip-existing", action="store_true",
                        help="项目里已有 frame_poses.csv 就不重跑 pipeline，只做评测")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="参数文件，默认 configs/tracking_eval.yaml")
    parser.add_argument("--hand-eye", default=None,
                        help="手眼变换 json（这次不含 hammer0 时必须给，用上次输出的 hand_eye.json）")
    return parser.parse_args()


def make_output_dir():
    """在 数据根目录/checks/ 下新建带时间戳的文件夹；同一秒已存在就加 _01、_02。"""
    base = os.path.join(data_root(), "checks", datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_eval_tracking")
    folder, index = base, 1
    while os.path.exists(folder):
        folder = "{}_{:02d}".format(base, index)
        index += 1
    os.makedirs(folder)
    return folder


def setup_logging(out_dir):
    """把 logger "tactile.metrics" 写到终端和 out_dir/eval_tracking.log（pipeline 会重设 "tactile"，这里独立）。"""
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    for h in (logging.FileHandler(os.path.join(out_dir, "eval_tracking.log"), encoding="utf-8"),
              logging.StreamHandler()):
        h.setLevel(logging.INFO)
        h.setFormatter(fmt)
        logger.addHandler(h)


def object_name(episode):
    """段名去掉末尾数字就是物体名：hammer0 → hammer。"""
    return episode.rstrip("0123456789")


def run_episode(episode, tag, config, skip_existing):
    """跑（或跳过）pipeline，读真值和逐帧位姿，返回评测要用的数据。

    :return: 字典 {gt(帧数,4,4 mm), est: {方法: {fid: 4×4}}, n_frames, n_keyframes, n_groups}
    """
    input_dir = os.path.join(data_root(), TRACKING_DIR, episode)
    proj_dir = proj_io.project_dir("trk_{}_{}".format(episode, tag))
    reg_dir = os.path.join(proj_dir, "registration")
    if skip_existing and os.path.isfile(os.path.join(reg_dir, "frame_poses.csv")):
        logger.info("[%s] 已有 frame_poses.csv，跳过 pipeline", episode)
    else:
        summary = pipeline.run(input_dir, proj_dir, config)
        logger.info("[%s] pipeline 完成：%d 帧，%d 个关键帧，%.1f 秒", episode, summary["n_frames"],
                    summary["n_keyframes"], summary["runtime_s"]["total"])
    gt = te.load_ground_truth_mm(os.path.join(input_dir, "true_start_T_currs.npy"))
    rows_opt = proj_io.read_frame_poses_csv(os.path.join(reg_dir, "frame_poses.csv"))
    rows_odo = proj_io.read_frame_poses_csv(os.path.join(reg_dir, "frame_poses_odometry.csv"))
    poses = proj_io.read_poses_csv(os.path.join(reg_dir, "poses.csv"))
    if len(rows_opt) != len(gt):
        logger.warning("[%s] 视频 %d 帧，真值 %d 帧，不一致", episode, len(rows_opt), len(gt))
    est = {
        "GS-Offline": {r["fid"]: r["T"] for r in rows_opt if r["valid"] and r["kept"]},
        "NF-KF": te.chain_segments(rows_odo),
    }
    return {"gt": gt, "est": est, "n_frames": len(rows_opt), "n_keyframes": len(poses),
            "n_groups": len({p["group"] for p in poses}),
            "n_segments": len({r["group"] for r in rows_odo if r["valid"]})}


def evaluate(data, method, X=None):
    """算一种方法的逐帧误差。X 不为 None 时先套手眼变换。

    :return: (fids, 逐帧误差字典, 平均误差字典)
    """
    fids, est_list, gt_list = te.select_frames(data["est"][method], data["gt"])
    if X is not None:
        est_list = te.apply_hand_eye(X, est_list)
    errs = te.frame_errors(est_list, gt_list) if fids else {k: np.array([]) for k in te.ERROR_KEYS + ["rot_deg", "trans_mm"]}
    return fids, errs, te.mean_errors(errs)


def fit_hand_eye_on(data, out_dir):
    """在一段（hammer0）上用 GS-Offline 逐帧位姿拟合手眼变换，写 hand_eye.json。"""
    fids, est_list, gt_list = te.select_frames(data["est"]["GS-Offline"], data["gt"])
    X, info = te.fit_hand_eye(est_list, gt_list)
    info.update({"episode": HAND_EYE_EPISODE, "method": "GS-Offline", "n_frames": len(fids),
                 "X": X.tolist(), "note": "gt ≈ X · est · X⁻¹，平移单位 mm"})
    with open(os.path.join(out_dir, "hand_eye.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    logger.info("手眼变换 X（%s 上拟合，%d 帧）：转角 %.3f°，平移 %.3f mm，rotvec(°)=%s，t(mm)=%s",
                HAND_EYE_EPISODE, len(fids), info["rot_deg"], info["trans_mm"],
                np.round(info["rotvec_deg"], 3).tolist(), np.round(info["t_mm"], 3).tolist())
    return X, info


def plot_error_vs_time(path, episode, curves):
    """画误差随帧号变化的曲线（对应论文图 9）：上图旋转误差，下图平移误差。

    :param curves: {标签: (fids, 逐帧误差字典)}。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for label, (fids, errs) in curves.items():
        axes[0].plot(fids, errs["rot_deg"], label=label, lw=1)
        axes[1].plot(fids, errs["trans_mm"], label=label, lw=1)
    axes[0].set_ylabel("rotation error (deg)")
    axes[1].set_ylabel("translation error (mm)")
    axes[1].set_xlabel("frame")
    axes[0].set_title(episode)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_csv(path, rows):
    """写 per_episode.csv。"""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})


def _fmt(v, digits=2):
    """表格数字：NaN 写"—"。"""
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else "{:.{}f}".format(v, digits)


def _avg(rows, key):
    """对若干行的某一列求平均（跳过 NaN）。"""
    vals = [r[key] for r in rows if isinstance(r[key], float) and not np.isnan(r[key])]
    return float(np.mean(vals)) if vals else float("nan")


def write_summary(path, rows, hand_eye_info, run_time, git_hash):
    """写 summary.md：按物体平均 + 全部平均，和论文表 IV 并列。"""
    ok = [r for r in rows if r["status"] == "成功"]
    objects = sorted({r["object"] for r in ok})
    n_eps = len({r["episode"] for r in ok})
    head = "| 范围 | 方法 | 对齐 | θx(°) | θy(°) | θz(°) | x(mm) | y(mm) | z(mm) | 转角(°) | 平移模(mm) | 覆盖率 |"
    lines = ["# 跟踪精度评测（复现 GelSLAM 论文表 IV）", "",
             "成功 {} 段。误差是对帧平均的绝对误差（MAE），每段先求平均，再按段平均。".format(n_eps), "",
             head, "|" + "---|" * 12]
    for align in ["raw", "aligned"]:
        for scope in objects + ["全部"]:
            for method in METHODS:
                sel = [r for r in ok if r["method"] == method and r["align"] == align
                       and (scope == "全部" or r["object"] == scope)]
                if not sel:
                    continue
                name = "**全部 {} 段**".format(len(sel)) if scope == "全部" else "{}（{} 段）".format(scope, len(sel))
                lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                    name, method, align, " | ".join(_fmt(_avg(sel, k)) for k in te.ERROR_KEYS),
                    _fmt(_avg(sel, "rot_deg")), _fmt(_avg(sel, "trans_mm")), _fmt(_avg(sel, "coverage"))))
    for method in METHODS:
        lines.append("| 论文表 IV（18 物体） | {} | — | {} | — | — | — |".format(
            method, " | ".join(_fmt(v) for v in te.PAPER_TABLE_IV[method])))
    lines += ["", "覆盖率 = 参与评测的帧数 / 视频总帧数（GS-Offline 只算 kept=1 的帧）。", ""]
    if hand_eye_info:
        lines += ["手眼变换 X（{} 上用 GS-Offline 拟合，{} 帧，套用到所有段）：转角 {:.3f}°，平移 {:.3f} mm；"
                  "rotvec(°) = {}，t(mm) = {}。".format(
                      hand_eye_info["episode"], hand_eye_info["n_frames"], hand_eye_info["rot_deg"],
                      hand_eye_info["trans_mm"], np.round(hand_eye_info["rotvec_deg"], 3).tolist(),
                      np.round(hand_eye_info["t_mm"], 3).tolist()), ""]
    lines += ["## 每段", "", "| 段 | 方法 | 对齐 | 帧数 | 评测帧 | 关键帧 | 组数 | 转角(°) | 平移模(mm) | θx | θy | θz | x | y | z |",
              "|" + "---|" * 15]
    for r in rows:
        if r["status"] != "成功":
            lines.append("| {} | {} | {} | 失败：{} |||||||||||".format(r["episode"], r["method"], r["align"], r["error"]))
            continue
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["episode"], r["method"], r["align"], r["n_frames"], r["n_eval"], r["n_keyframes"], r["n_groups"],
            _fmt(r["rot_deg"]), _fmt(r["trans_mm"]), " | ".join(_fmt(r[k]) for k in te.ERROR_KEYS)))
    lines += ["", "> 运行日期：{}；代码版本：{}。".format(run_time, git_hash or "未知")]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    """逐段跑 pipeline 和评测，最后写 csv、md、曲线图。"""
    args = parse_args()
    root = os.path.join(data_root(), TRACKING_DIR)
    episodes = sorted(os.listdir(root)) if args.episodes == ["all"] else args.episodes
    episodes = [e for e in episodes if os.path.isdir(os.path.join(root, e))]
    # hammer0 必须最先跑，因为别的段要用它拟合出的 X
    if HAND_EYE_EPISODE in episodes:
        episodes.remove(HAND_EYE_EPISODE)
        episodes.insert(0, HAND_EYE_EPISODE)

    out_dir = make_output_dir()
    setup_logging(out_dir)
    config = pipeline.load_config(args.config)
    run_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    git_hash = proj_io.git_short_hash()
    logger.info("跟踪评测开始：%d 段，tag=%s，参数 %s，输出 %s", len(episodes), args.tag, args.config, out_dir)
    logger.info("跟踪 CCS 阈值 %s，回环 CCS 阈值 %s", config["registration"]["track"]["ccs_threshold"],
                config["registration"]["pose_graph"]["ccs_threshold"])

    X, hand_eye_info = None, None
    if HAND_EYE_EPISODE not in episodes:
        if not args.hand_eye:
            raise SystemExit("这次没有 {}，需要用 --hand-eye 指定上次的 hand_eye.json".format(HAND_EYE_EPISODE))
        with open(args.hand_eye, "r", encoding="utf-8") as f:
            hand_eye_info = json.load(f)
        X = np.array(hand_eye_info["X"])

    rows = []
    for ep in episodes:
        t0 = time.time()
        base = {"episode": ep, "object": object_name(ep)}
        try:
            data = run_episode(ep, args.tag, config, args.skip_existing)
            if ep == HAND_EYE_EPISODE:
                X, hand_eye_info = fit_hand_eye_on(data, out_dir)
            curves = {}
            for method in METHODS:
                for align, Xa in [("raw", None), ("aligned", X)]:
                    fids, errs, mean = evaluate(data, method, Xa)
                    row = dict(base, method=method, align=align, status="成功", n_frames=data["n_frames"],
                               n_eval=len(fids), coverage=len(fids) / max(data["n_frames"], 1),
                               n_keyframes=data["n_keyframes"],
                               n_groups=data["n_groups"] if method == "GS-Offline" else data["n_segments"],
                               error="", **mean)
                    rows.append(row)
                    curves["{} {}".format(method, align)] = (fids, errs)
                    logger.info("[%s] %-10s %-7s 评测 %d/%d 帧：转角 %.2f°，平移 %.3f mm；6DoF %s",
                                ep, method, align, len(fids), data["n_frames"], mean["rot_deg"], mean["trans_mm"],
                                [round(mean[k], 2) for k in te.ERROR_KEYS])
            if ep in PLOT_EPISODES:
                plot_error_vs_time(os.path.join(out_dir, "error_vs_time_{}.png".format(ep)), ep, curves)
        except Exception as exc:  # noqa: BLE001 一段失败不影响其他段
            logger.exception("[%s] 失败，继续下一段", ep)
            for method in METHODS:
                for align in ["raw", "aligned"]:
                    rows.append(dict(base, method=method, align=align, status="失败",
                                     error="{}: {}".format(type(exc).__name__, exc)))
        finally:
            gc.collect()
            logger.info("[%s] 结束，耗时 %.1f 秒", ep, time.time() - t0)

    write_csv(os.path.join(out_dir, "per_episode.csv"), rows)
    write_summary(os.path.join(out_dir, "summary.md"), rows, hand_eye_info, run_time, git_hash)
    logger.info("全部结束。表格：%s", os.path.join(out_dir, "summary.md"))


if __name__ == "__main__":
    main()
