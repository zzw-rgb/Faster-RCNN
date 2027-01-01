import random
import xml.etree.ElementTree as ET
from pathlib import Path

from config import CLASSES_PATH, DATASET_DIR


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def read_classes(classes_path=CLASSES_PATH):
    with Path(classes_path).open(encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def read_image_ids(dataset_dir=DATASET_DIR, split="train"):
    split_file = Path(dataset_dir) / "ImageSets" / "Main" / f"{split}.txt"
    if not split_file.exists():
        raise FileNotFoundError(f"找不到数据集划分文件: {split_file}")
    with split_file.open(encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def find_image_path(dataset_dir, image_id):
    images_dir = Path(dataset_dir) / "JPEGImages"
    for suffix in IMAGE_EXTENSIONS:
        image_path = images_dir / f"{image_id}{suffix}"
        if image_path.exists():
            return image_path
    raise FileNotFoundError(f"找不到图片: {images_dir / image_id}.*")


def parse_annotation(dataset_dir, image_id, class_names, skip_difficult=True):
    annotation_path = Path(dataset_dir) / "Annotations" / f"{image_id}.xml"
    if not annotation_path.exists():
        raise FileNotFoundError(f"找不到标注文件: {annotation_path}")

    root = ET.parse(annotation_path).getroot()
    boxes = []

    for obj in root.findall("object"):
        difficult_node = obj.find("difficult")
        difficult = int(difficult_node.text) if difficult_node is not None else 0
        class_name = obj.findtext("name", default="").strip()

        if skip_difficult and difficult == 1:
            continue
        if class_name not in class_names:
            continue

        box = obj.find("bndbox")
        if box is None:
            continue

        xmin = int(float(box.findtext("xmin", default="0")))
        ymin = int(float(box.findtext("ymin", default="0")))
        xmax = int(float(box.findtext("xmax", default="0")))
        ymax = int(float(box.findtext("ymax", default="0")))

        if xmax <= xmin or ymax <= ymin:
            continue

        boxes.append((xmin, ymin, xmax, ymax, class_names.index(class_name)))

    return boxes


def build_annotation_line(dataset_dir, image_id, class_names):
    image_path = find_image_path(dataset_dir, image_id).resolve()
    boxes = parse_annotation(dataset_dir, image_id, class_names)
    box_text = " ".join(",".join(map(str, box)) for box in boxes)
    return f"{image_path} {box_text}".strip()


def load_voc_annotation_lines(dataset_dir=DATASET_DIR, split="train", class_names=None, classes_path=CLASSES_PATH):
    class_names = class_names or read_classes(classes_path)
    return [
        build_annotation_line(dataset_dir, image_id, class_names)
        for image_id in read_image_ids(dataset_dir, split)
    ]


def write_annotation_file(output_path, dataset_dir=DATASET_DIR, split="train", class_names=None, classes_path=CLASSES_PATH):
    lines = load_voc_annotation_lines(dataset_dir, split, class_names, classes_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def create_image_sets(dataset_dir=DATASET_DIR, trainval_percent=0.9, train_percent=0.9, seed=0):
    dataset_dir = Path(dataset_dir)
    annotation_dir = dataset_dir / "Annotations"
    save_dir = dataset_dir / "ImageSets" / "Main"
    save_dir.mkdir(parents=True, exist_ok=True)

    image_ids = sorted(path.stem for path in annotation_dir.glob("*.xml"))
    if not image_ids:
        raise ValueError(f"没有在 {annotation_dir} 找到 XML 标注文件")

    rng = random.Random(seed)
    indices = list(range(len(image_ids)))
    trainval_count = int(len(indices) * trainval_percent)
    train_count = int(trainval_count * train_percent)
    trainval_indices = set(rng.sample(indices, trainval_count))
    train_indices = set(rng.sample(list(trainval_indices), train_count))

    splits = {"all": image_ids, "trainval": [], "train": [], "val": [], "test": []}
    for idx, image_id in enumerate(image_ids):
        if idx in trainval_indices:
            splits["trainval"].append(image_id)
            if idx in train_indices:
                splits["train"].append(image_id)
            else:
                splits["val"].append(image_id)
        else:
            splits["test"].append(image_id)

    for split, ids in splits.items():
        (save_dir / f"{split}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    return {split: len(ids) for split, ids in splits.items()}
