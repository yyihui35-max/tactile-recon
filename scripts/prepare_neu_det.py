"""把 NEU-DET 的 Pascal VOC xml 标注转成 YOLO 检测格式。

用法（在仓库根目录）：
    python scripts/prepare_neu_det.py
    python scripts/prepare_neu_det.py --input ../TactileData/reference/NEU-DET --overwrite

脚本不假定目录结构：递归找所有 xml，再按 xml 里的 <filename> 和图片文件名配对。
数据里 train / validation 的划分原样保留。输出写到 数据根目录/datasets/neu_det_yolo/。
"""

import argparse
import glob
import logging
import os
import shutil
import sys
import xml.etree.ElementTree as ET

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tactile.io.paths import data_root  # noqa: E402

logger = logging.getLogger("tactile.inference")

# 类别顺序固定，不能改；YOLO 的类别编号就是这里的下标
CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def find_dataset_root(explicit=None):
    """找数据集根目录。

    不给 --input 时，依次找 reference/neu_det_kaggle、reference/NEU-DET、reference/neu_det。
    这台机器上用户下载的文件夹叫 NEU-DET，所以也要认得。
    """
    if explicit:
        path = os.path.abspath(os.path.expanduser(explicit))
        if not os.path.isdir(path):
            raise FileNotFoundError("找不到数据集目录：" + path)
        return path

    reference = os.path.join(data_root(), "reference")
    for name in ["neu_det_kaggle", "NEU-DET", "neu_det"]:
        path = os.path.join(reference, name)
        if os.path.isdir(path):
            logger.info("使用数据集目录：%s", path)
            return path
    raise FileNotFoundError(
        "在 {} 下没找到 neu_det_kaggle / NEU-DET / neu_det".format(reference)
    )


def split_of(path, root):
    """从路径里判断属于 train 还是 val；判断不出返回 None。"""
    relative_parts = os.path.relpath(path, root).split(os.sep)
    for part in relative_parts:
        lower = part.lower()
        if lower in ("train", "training"):
            return "train"
        if lower in ("validation", "valid", "val"):
            return "val"
    return None


def index_images(root):
    """递归找所有图片，按 train/val 和文件名（不含扩展名）建索引。"""
    images = {"train": {}, "val": {}}
    ignored = 0
    for dir_path, _dir_names, file_names in os.walk(root):
        for file_name in file_names:
            if not file_name.lower().endswith(IMAGE_EXTENSIONS):
                continue
            full_path = os.path.join(dir_path, file_name)
            split = split_of(full_path, root)
            if split is None:
                ignored += 1
                continue
            stem = os.path.splitext(file_name)[0]
            if stem in images[split]:
                raise ValueError(
                    "{} 划分里有重名图片 {}：{} 和 {}".format(
                        split, stem, images[split][stem], full_path
                    )
                )
            images[split][stem] = full_path
    if ignored:
        logger.warning("有 %d 张图片不在 train/validation 下，已忽略", ignored)
    for split in ("train", "val"):
        logger.info("%s 图片：%d 张", split, len(images[split]))
    return images


def parse_voc_xml(xml_path):
    """读一个 VOC xml，返回 (文件名, 宽, 高, [(类别, xmin, ymin, xmax, ymax), ...])。"""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    file_name = root.findtext("filename")
    if not file_name:
        file_name = os.path.splitext(os.path.basename(xml_path))[0] + ".jpg"

    size = root.find("size")
    if size is None:
        raise ValueError("{} 没有 <size>，读不出图像宽高".format(xml_path))
    width = int(float(size.findtext("width")))
    height = int(float(size.findtext("height")))

    objects = []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        box = obj.find("bndbox")
        if name is None or box is None:
            continue
        objects.append((
            name,
            float(box.findtext("xmin")),
            float(box.findtext("ymin")),
            float(box.findtext("xmax")),
            float(box.findtext("ymax")),
        ))
    return file_name, width, height, objects


def voc_box_to_yolo(xmin, ymin, xmax, ymax, width, height):
    """把一个 VOC 框换成 YOLO 的 (cx, cy, w, h)，都是 0–1 的归一化值。

    先把框裁到图像范围内，再算中心点和宽高。裁完是空框（宽或高 ≤ 0）时抛 ValueError。
    """
    x1 = max(0.0, min(float(xmin), float(width)))
    x2 = max(0.0, min(float(xmax), float(width)))
    y1 = max(0.0, min(float(ymin), float(height)))
    y2 = max(0.0, min(float(ymax), float(height)))

    if x2 <= x1 or y2 <= y1:
        raise ValueError("框被裁成空框：{} {} {} {}".format(xmin, ymin, xmax, ymax))

    center_x = (x1 + x2) / 2.0 / width
    center_y = (y1 + y2) / 2.0 / height
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height
    return center_x, center_y, box_width, box_height


def default_output_dir():
    """返回输出的数据集根目录 data_root()/datasets/neu_det_yolo。"""
    return os.path.join(data_root(), "datasets", "neu_det_yolo")


def main():
    """命令行入口：找数据、配对、转换、写 data.yaml。"""
    parser = argparse.ArgumentParser(description="NEU-DET VOC → YOLO")
    parser.add_argument("--input", default=None,
                        help="数据集根目录；默认自动找 reference/neu_det_kaggle 或 NEU-DET")
    parser.add_argument("--out", default=None,
                        help="输出目录；默认 数据根目录/datasets/neu_det_yolo")
    parser.add_argument("--overwrite", action="store_true",
                        help="输出目录已存在时先删掉（只删这个生成目录）")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    dataset_root = find_dataset_root(args.input)
    out_dir = os.path.abspath(args.out) if args.out else default_output_dir()

    if os.path.exists(out_dir):
        if not args.overwrite:
            raise FileExistsError(
                "输出目录已存在：{}。确认是上次生成的就加 --overwrite".format(out_dir)
            )
        logger.warning("删掉旧的输出目录：%s", out_dir)
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        os.makedirs(os.path.join(out_dir, "images", split))
        os.makedirs(os.path.join(out_dir, "labels", split))

    images = index_images(dataset_root)
    xml_paths = sorted(glob.glob(os.path.join(dataset_root, "**", "*.xml"), recursive=True))
    logger.info("找到 xml：%d 个", len(xml_paths))

    used_images = {"train": set(), "val": set()}
    missing_images = []
    unknown_split = []
    paired = 0
    box_count = 0
    per_class = {split: {name: 0 for name in CLASS_NAMES} for split in ("train", "val")}

    for xml_path in xml_paths:
        split = split_of(xml_path, dataset_root)
        if split is None:
            unknown_split.append(xml_path)
            continue

        file_name, width, height, objects = parse_voc_xml(xml_path)
        stem = os.path.splitext(os.path.basename(file_name))[0]
        image_path = images[split].get(stem)
        if image_path is None:
            missing_images.append(xml_path)
            continue

        lines = []
        for name, xmin, ymin, xmax, ymax in objects:
            if name not in CLASS_NAMES:
                raise ValueError(
                    "{} 里有不认识的类别 {!r}。允许的类别：{}".format(
                        xml_path, name, CLASS_NAMES
                    )
                )
            try:
                center_x, center_y, box_w, box_h = voc_box_to_yolo(
                    xmin, ymin, xmax, ymax, width, height
                )
            except ValueError as error:
                logger.warning("%s：跳过 %s 的一个框（%s）", xml_path, name, error)
                continue
            class_id = CLASS_NAMES.index(name)
            lines.append(
                "{} {:.6f} {:.6f} {:.6f} {:.6f}".format(
                    class_id, center_x, center_y, box_w, box_h
                )
            )
            per_class[split][name] += 1
            box_count += 1

        # 复制图片、写同名 txt；没有框的图也保留（YOLO 允许空标签）
        target_image = os.path.join(out_dir, "images", split, os.path.basename(image_path))
        shutil.copy2(image_path, target_image)
        label_path = os.path.join(out_dir, "labels", split, stem + ".txt")
        with open(label_path, "w", encoding="utf-8") as f:
            if lines:
                f.write("\n".join(lines) + "\n")

        used_images[split].add(stem)
        paired += 1

    # 没配上的图片
    missing_labels = 0
    for split in ("train", "val"):
        unused = sorted(set(images[split].keys()) - used_images[split])
        missing_labels += len(unused)
        if unused:
            logger.warning("%s 有 %d 张图片没有对应 xml，例如：%s",
                           split, len(unused), unused[:5])

    if paired == 0:
        raise RuntimeError("一对都没配上，检查数据目录结构")

    data = {
        "path": os.path.abspath(out_dir),
        "train": "images/train",
        "val": "images/val",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    data_path = os.path.join(out_dir, "data.yaml")
    with open(data_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

    logger.info("配对成功：%d 对；xml 找不到图：%d；图找不到 xml：%d；框：%d 个",
                paired, len(missing_images), missing_labels, box_count)
    if unknown_split:
        logger.warning("有 %d 个 xml 不在 train/validation 下，已忽略", len(unknown_split))
    for split in ("train", "val"):
        logger.info("%s 各类别框数：%s", split, per_class[split])
    logger.info("输出：%s", out_dir)
    logger.info("data.yaml：%s", data_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
