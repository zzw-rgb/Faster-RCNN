import argparse
from collections import Counter
from pathlib import Path

from config import CLASSES_PATH, DATASET_DIR
from utils.voc import (
    create_image_sets,
    load_voc_annotation_lines,
    parse_annotation,
    read_classes,
    read_image_ids,
    write_annotation_file,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare VOC ImageSets and annotation txt files.")
    parser.add_argument("--mode", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--dataset-path", default=str(DATASET_DIR))
    parser.add_argument("--classes-path", default=str(CLASSES_PATH))
    parser.add_argument("--trainval-percent", type=float, default=0.9)
    parser.add_argument("--train-percent", type=float, default=0.9)
    return parser.parse_args()


def print_class_count(dataset_path, class_names, split):
    counter = Counter()
    for image_id in read_image_ids(dataset_path, split):
        for *_, class_id in parse_annotation(dataset_path, image_id, class_names):
            counter[class_names[class_id]] += 1

    print(f"{split} images: {len(read_image_ids(dataset_path, split))}")
    for class_name in class_names:
        print(f"{class_name}: {counter[class_name]}")


def main():
    args = parse_args()
    dataset_path = Path(args.dataset_path)
    class_names = read_classes(args.classes_path)

    if args.mode in (0, 1):
        counts = create_image_sets(
            dataset_path,
            trainval_percent=args.trainval_percent,
            train_percent=args.train_percent,
        )
        print("Generated ImageSets:")
        for split, count in counts.items():
            print(f"{split}: {count}")

    if args.mode in (0, 2):
        for split in ("train", "val"):
            output_path = dataset_path / f"{split}_annotations.txt"
            lines = write_annotation_file(output_path, dataset_path, split, class_names)
            print(f"Generated {output_path}: {len(lines)} lines")
            print_class_count(dataset_path, class_names, split)

        if not load_voc_annotation_lines(dataset_path, "train", class_names):
            raise ValueError("训练集中没有可用目标，请检查 classes.txt 与 XML 标签名是否一致。")


if __name__ == "__main__":
    main()
