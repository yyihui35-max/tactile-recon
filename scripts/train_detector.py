"""训练 NEU-DET 的 YOLO26n 检测模型。

用法（在仓库根目录）：
    python scripts/train_detector.py
    python scripts/train_detector.py --epochs 30 --batch 16

输出：
    TactileData/models/neu_det_yolo26n/run/       ultralytics 的完整训练输出
    TactileData/models/neu_det_yolo26n/best.pt    复制出来的最好权重
    TactileData/models/neu_det_yolo26n/metrics.json
"""

import argparse
import json
import logging
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tactile.io.paths import data_root  # noqa: E402

logger = logging.getLogger("tactile.inference")

MODEL_NAME = "neu_det_yolo26n"


def resolve_pretrained(model_arg):
    """把 --model 解析成权重文件路径；给的是名字（如 yolo26n.pt）就先下载到数据目录。"""
    if os.path.isfile(os.path.expanduser(model_arg)) or model_arg.startswith(("http://", "https://")):
        return os.path.abspath(os.path.expanduser(model_arg))

    from ultralytics.utils.downloads import attempt_download_asset

    pretrained_dir = os.path.join(data_root(), "models", "pretrained")
    os.makedirs(pretrained_dir, exist_ok=True)
    target = os.path.join(pretrained_dir, model_arg)

    if not os.path.isfile(target):
        logger.info("下载预训练权重 %s 到 %s", model_arg, pretrained_dir)
        old_cwd = os.getcwd()
        try:
            os.chdir(pretrained_dir)  # 让 ultralytics 下载到数据目录，不落在仓库里
            attempt_download_asset(model_arg)
        finally:
            os.chdir(old_cwd)

    if not os.path.isfile(target):
        raise FileNotFoundError("下载后仍找不到预训练权重：{}".format(target))
    return target


def main():
    """解析参数、训练、验证、写 metrics.json。"""
    parser = argparse.ArgumentParser(description="训练 NEU-DET YOLO 检测模型")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--imgsz", type=int, default=320, help="训练图像边长")
    parser.add_argument("--batch", type=int, default=16, help="批大小")
    parser.add_argument("--model", default="yolo26n.pt", help="预训练权重名或路径")
    parser.add_argument("--device", default="mps", help="mps / cpu")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--data", default=None,
                        help="data.yaml；默认 数据根目录/datasets/neu_det_yolo/data.yaml")
    parser.add_argument("--overwrite", action="store_true",
                        help="models/<模型>/run 已存在时先删掉（只删训练输出）")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import torch
    import ultralytics
    from ultralytics import YOLO

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("这台机器没有可用的 MPS，不能按任务卡用 device=mps 训练")

    data_yaml = os.path.abspath(args.data) if args.data else os.path.join(
        data_root(), "datasets", "neu_det_yolo", "data.yaml"
    )
    if not os.path.isfile(data_yaml):
        raise FileNotFoundError(
            "找不到 {}，先运行 scripts/prepare_neu_det.py".format(data_yaml)
        )

    model_dir = os.path.join(data_root(), "models", MODEL_NAME)
    run_dir = os.path.join(model_dir, "run")
    if args.overwrite and os.path.exists(run_dir):
        logger.warning("删掉旧的训练输出：%s", run_dir)
        shutil.rmtree(run_dir)
    os.makedirs(model_dir, exist_ok=True)

    weights = resolve_pretrained(args.model)
    logger.info("预训练权重：%s", weights)
    logger.info("数据：%s", data_yaml)
    logger.info("开始训练：epochs=%d，imgsz=%d，batch=%d，device=%s，seed=%d",
                args.epochs, args.imgsz, args.batch, args.device, args.seed)

    model = YOLO(weights)
    train_start = time.perf_counter()
    model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        seed=args.seed,
        project=model_dir,
        name="run",
        exist_ok=False,
        verbose=True,
    )
    train_seconds = time.perf_counter() - train_start

    # Ultralytics 在 run/ 已存在时会自动建 run2、run3……，以它实际用的目录为准
    trainer = getattr(model, "trainer", None)
    actual_run_dir = str(trainer.save_dir) if trainer is not None and trainer.save_dir else run_dir
    logger.info("本次训练输出：%s", actual_run_dir)

    best_path = os.path.join(actual_run_dir, "weights", "best.pt")
    if not os.path.isfile(best_path):
        raise FileNotFoundError("训练结束但找不到 {}".format(best_path))
    final_weights = os.path.join(model_dir, "best.pt")
    shutil.copy2(best_path, final_weights)
    logger.info("最好权重已复制到：%s", final_weights)

    # 用最好权重在验证集上重新算一遍指标，顺便拿到每类 AP
    logger.info("在验证集上计算指标……")
    val_model = YOLO(best_path)
    val_start = time.perf_counter()
    metrics = val_model.val(
        data=data_yaml,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=model_dir,
        name="val",
        exist_ok=True,
    )
    val_seconds = time.perf_counter() - val_start

    box = metrics.box
    names = metrics.names
    per_class = {}
    for index, class_index in enumerate(box.ap_class_index):
        class_index = int(class_index)
        class_name = names[class_index] if isinstance(names, dict) else names[class_index]
        per_class[class_name] = {
            "AP50": float(box.ap50[index]),
            "AP50_95": float(box.ap[index]),
        }

    summary = {
        "model": MODEL_NAME,
        "ultralytics": ultralytics.__version__,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "seed": args.seed,
        "pretrained": os.path.relpath(weights, data_root()),
        "weights": os.path.relpath(final_weights, data_root()),
        "train_seconds": round(train_seconds, 1),
        "val_seconds": round(val_seconds, 1),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "per_class": per_class,
    }

    metrics_path = os.path.join(model_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("mAP50：%.4f，mAP50-95：%.4f", summary["mAP50"], summary["mAP50_95"])
    for class_name, values in per_class.items():
        logger.info("  %-16s AP50=%.4f  AP50-95=%.4f",
                    class_name, values["AP50"], values["AP50_95"])
    logger.info("训练耗时：%.1f 秒（验证 %.1f 秒）", train_seconds, val_seconds)
    logger.info("指标：%s", metrics_path)
    if summary["mAP50"] < 0.5:
        logger.warning("mAP50 只有 %.3f（< 0.5），按任务卡不要自己调参，把结果报回主控",
                       summary["mAP50"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
