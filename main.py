import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from config import CLASSES_PATH, DEFAULT_MODEL_PATH, IMAGE_DIR, OUTPUT_DIR
from model.detector import FRCNN


# 支持批量预测的常见图片后缀。
IMAGE_SUFFIXES = (".bmp", ".dib", ".png", ".jpg", ".jpeg", ".pbm", ".pgm", ".ppm", ".tif", ".tiff")


def parse_args():
    """解析推理命令行参数。"""
    parser = argparse.ArgumentParser(description="Faster R-CNN ResNet50 inference entry.")

    # mode 控制推理方式：单图、视频、FPS 测试或文件夹批量预测。
    parser.add_argument("--mode", default="predict", choices=["predict", "video", "fps", "dir_predict"])

    # 模型与类别配置。默认读取 config.py 中定义的路径。
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--classes-path", default=str(CLASSES_PATH))
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--nms-iou", type=float, default=0.3)
    parser.add_argument("--no-cuda", action="store_true")

    # 单张图片预测参数。
    parser.add_argument("--image", default=None, help="单张图片路径；不传则进入交互输入。")
    parser.add_argument("--output", default=None, help="单张图片预测结果保存路径；不传则直接弹窗显示。")
    parser.add_argument("--crop", action="store_true", help="保存检测框裁剪出来的目标。")
    parser.add_argument("--count", action="store_true", help="统计每个类别的检测数量。")

    # 视频或摄像头预测参数。
    parser.add_argument("--video-path", default="0", help="0 表示摄像头，也可以传入视频文件路径。")
    parser.add_argument("--video-save-path", default="", help="视频结果保存路径；为空则不保存。")
    parser.add_argument("--video-fps", type=float, default=25.0)

    # FPS 测试参数。
    parser.add_argument("--test-interval", type=int, default=100)
    parser.add_argument("--fps-image-path", default=str(IMAGE_DIR / "test.jpg"))

    # 文件夹批量预测参数。
    parser.add_argument("--dir-origin-path", default=str(IMAGE_DIR))
    parser.add_argument("--dir-save-path", default=str(OUTPUT_DIR))
    return parser.parse_args()


def create_detector(args):
    """创建 ResNet50 Faster R-CNN 检测器。"""
    return FRCNN(
        model_path=args.model_path,
        classes_path=args.classes_path,
        confidence=args.confidence,
        nms_iou=args.nms_iou,
        cuda=not args.no_cuda,
    )


def detect_one(frcnn, image_path, crop=False, count=False, output_path=None):
    """预测单张图片，并按需保存或显示结果。"""
    image = Image.open(image_path)
    result = frcnn.detect_image(image, crop=crop, count=count)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.save(output_path, quality=95, subsampling=0)
        print(f"Saved result to {output_path}")
    else:
        result.show()


def run_predict(frcnn, args):
    """单图预测：支持命令行传入图片，也支持循环输入图片路径。"""
    if args.image:
        detect_one(frcnn, args.image, args.crop, args.count, args.output)
        return

    while True:
        image_path = input("Input image filename, or q to quit: ").strip()
        if image_path.lower() in {"q", "quit", "exit"}:
            break
        try:
            detect_one(frcnn, image_path, args.crop, args.count, args.output)
        except Exception as exc:
            print(f"Open or detect error: {exc}")


def run_video(frcnn, args):
    """视频或摄像头预测，按 Esc 退出。"""
    import cv2

    video_path = 0 if args.video_path == "0" else args.video_path
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频源: {args.video_path}")

    writer = None
    if args.video_save_path:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        size = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        writer = cv2.VideoWriter(args.video_save_path, fourcc, args.video_fps, size)

    fps = 0.0
    while True:
        t1 = time.time()
        ok, frame = capture.read()
        if not ok:
            break

        # OpenCV 读取的是 BGR，模型预测前需要转为 RGB/PIL。
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = Image.fromarray(np.uint8(frame))
        frame = np.array(frcnn.detect_image(frame))

        # OpenCV 显示和保存时再转回 BGR。
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        fps = (fps + (1.0 / (time.time() - t1))) / 2
        frame = cv2.putText(frame, f"fps= {fps:.2f}", (0, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("video", frame)
        if writer is not None:
            writer.write(frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    capture.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


def run_fps(frcnn, args):
    """用指定图片重复推理，估算单张图片平均耗时和 FPS。"""
    image = Image.open(args.fps_image_path)
    tact_time = frcnn.get_FPS(image, args.test_interval)
    print(f"{tact_time} seconds, {1 / tact_time} FPS, @batch_size 1")


def run_dir_predict(frcnn, args):
    """遍历文件夹内的图片并保存检测结果。"""
    origin_dir = Path(args.dir_origin_path)
    save_dir = Path(args.dir_save_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    image_paths = [path for path in origin_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES]
    for image_path in tqdm(image_paths):
        image = Image.open(image_path)
        result = frcnn.detect_image(image)
        result.save(save_dir / f"{image_path.stem}.png", quality=95, subsampling=0)


def main():
    args = parse_args()
    frcnn = create_detector(args)

    if args.mode == "predict":
        run_predict(frcnn, args)
    elif args.mode == "video":
        run_video(frcnn, args)
    elif args.mode == "fps":
        run_fps(frcnn, args)
    elif args.mode == "dir_predict":
        run_dir_predict(frcnn, args)


if __name__ == "__main__":
    main()
