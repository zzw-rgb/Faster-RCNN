import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from config import CLASSES_PATH, DATASET_DIR, DEFAULT_MODEL_PATH, MAP_OUTPUT_DIR
from model.detector import FRCNN
from utils.utils import get_classes
from utils.utils_map import get_coco_map, get_map
from utils.voc import find_image_path, read_image_ids


def parse_args():
    parser = argparse.ArgumentParser(description="Calculate VOC/COCO mAP for the current VOC dataset.")
    parser.add_argument("--mode", type=int, default=0, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--dataset-path", default=str(DATASET_DIR))
    parser.add_argument("--classes-path", default=str(CLASSES_PATH))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--split", default="val")
    parser.add_argument("--map-out-path", default=str(MAP_OUTPUT_DIR))
    parser.add_argument("--min-overlap", type=float, default=0.5)
    parser.add_argument("--confidence", type=float, default=0.02)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--map-vis", action="store_true")
    parser.add_argument("--no-cuda", action="store_true")
    return parser.parse_args()


def write_ground_truth(dataset_path, image_id, class_names, output_dir):
    output_path = Path(output_dir) / "ground-truth" / f"{image_id}.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    root = ET.parse(Path(dataset_path) / "Annotations" / f"{image_id}.xml").getroot()
    with output_path.open("w", encoding="utf-8") as new_f:
        for obj in root.findall("object"):
            difficult_flag = False
            difficult = obj.findtext("difficult")
            if difficult is not None and int(difficult) == 1:
                difficult_flag = True

            obj_name = obj.findtext("name", default="").strip()
            if obj_name not in class_names:
                continue

            bndbox = obj.find("bndbox")
            left = bndbox.findtext("xmin")
            top = bndbox.findtext("ymin")
            right = bndbox.findtext("xmax")
            bottom = bndbox.findtext("ymax")

            suffix = " difficult" if difficult_flag else ""
            new_f.write(f"{obj_name} {left} {top} {right} {bottom}{suffix}\n")


def main():
    args = parse_args()
    dataset_path = Path(args.dataset_path)
    map_out_path = Path(args.map_out_path)
    image_ids = read_image_ids(dataset_path, args.split)
    class_names, _ = get_classes(args.classes_path)

    for sub_dir in ("ground-truth", "detection-results", "images-optional"):
        (map_out_path / sub_dir).mkdir(parents=True, exist_ok=True)

    if args.mode in (0, 1):
        print("Load model.")
        frcnn = FRCNN(
            model_path=args.model_path,
            classes_path=args.classes_path,
            confidence=args.confidence,
            nms_iou=args.nms_iou,
            cuda=not args.no_cuda,
        )
        print("Load model done.")

        print("Get predict result.")
        for image_id in tqdm(image_ids):
            image_path = find_image_path(dataset_path, image_id)
            image = Image.open(image_path)
            if args.map_vis:
                image.save(map_out_path / "images-optional" / f"{image_id}.jpg")
            frcnn.get_map_txt(image_id, image, class_names, map_out_path)
        print("Get predict result done.")

    if args.mode in (0, 2):
        print("Get ground truth result.")
        for image_id in tqdm(image_ids):
            write_ground_truth(dataset_path, image_id, class_names, map_out_path)
        print("Get ground truth result done.")

    if args.mode in (0, 3):
        print("Get map.")
        get_map(args.min_overlap, True, score_threhold=args.score_threshold, path=str(map_out_path))
        print("Get map done.")

    if args.mode == 4:
        print("Get coco map.")
        get_coco_map(class_names=class_names, path=str(map_out_path))
        print("Get coco map done.")


if __name__ == "__main__":
    main()
