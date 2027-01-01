import colorsys
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import ImageDraw, ImageFont

from config import CLASSES_PATH, DEFAULT_MODEL_PATH
from model.frcnn import FasterRCNN
from utils.utils import cvtColor, get_classes, get_new_img_size, preprocess_input, resize_image, show_config
from utils.utils_bbox import DecodeBox


class FRCNN:
    _defaults = {
        "model_path": str(DEFAULT_MODEL_PATH),
        "classes_path": str(CLASSES_PATH),
        "confidence": 0.5,
        "nms_iou": 0.3,
        "anchors_size": [8, 16, 32],
        "font_path": "",
        "cuda": True,
    }

    @classmethod
    def get_defaults(cls, name):
        if name in cls._defaults:
            return cls._defaults[name]
        return "Unrecognized attribute name '" + name + "'"

    def __init__(self, **kwargs):
        self.__dict__.update(self._defaults)
        for name, value in kwargs.items():
            setattr(self, name, value)
            self._defaults[name] = value

        self.cuda = bool(self.cuda and torch.cuda.is_available())
        self.class_names, self.num_classes = get_classes(self.classes_path)

        self.std = torch.Tensor([0.1, 0.1, 0.2, 0.2]).repeat(self.num_classes + 1)[None]
        if self.cuda:
            self.std = self.std.cuda()
        self.bbox_util = DecodeBox(self.std, self.num_classes)

        hsv_tuples = [(x / self.num_classes, 1.0, 1.0) for x in range(self.num_classes)]
        self.colors = [colorsys.hsv_to_rgb(*x) for x in hsv_tuples]
        self.colors = [(int(r * 255), int(g * 255), int(b * 255)) for r, g, b in self.colors]

        self.generate()
        show_config(**self._defaults)

    def generate(self):
        model_path = Path(self.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"找不到权重文件: {model_path}\n"
                "请先运行 python train.py 训练，或通过 --model-path 指定已有 .pth 权重。"
            )

        self.net = FasterRCNN(self.num_classes, "predict", anchor_scales=self.anchors_size)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net.load_state_dict(torch.load(model_path, map_location=device))
        self.net = self.net.eval()
        print(f"{model_path} model, anchors, and classes loaded.")

        if self.cuda:
            self.net = nn.DataParallel(self.net)
            self.net = self.net.cuda()

    def _font(self, image):
        size = np.floor(3e-2 * image.size[1] + 0.5).astype("int32")
        if self.font_path and Path(self.font_path).exists():
            return ImageFont.truetype(font=self.font_path, size=size)
        return ImageFont.load_default()

    @staticmethod
    def _text_size(draw, text, font):
        if hasattr(draw, "textbbox"):
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
            return np.array([right - left, bottom - top])
        return np.array(draw.textsize(text, font))

    def _prepare_image(self, image):
        image_shape = np.array(np.shape(image)[0:2])
        input_shape = get_new_img_size(image_shape[0], image_shape[1])
        image = cvtColor(image)
        image_data = resize_image(image, [input_shape[1], input_shape[0]])
        image_data = np.expand_dims(
            np.transpose(preprocess_input(np.array(image_data, dtype="float32")), (2, 0, 1)),
            0,
        )
        return image, image_shape, input_shape, torch.from_numpy(image_data)

    def _predict_boxes(self, images, image_shape, input_shape):
        if self.cuda and not images.is_cuda:
            images = images.cuda()

        roi_cls_locs, roi_scores, rois, _ = self.net(images)
        return self.bbox_util.forward(
            roi_cls_locs,
            roi_scores,
            rois,
            image_shape,
            input_shape,
            nms_iou=self.nms_iou,
            confidence=self.confidence,
        )

    def detect_image(self, image, crop=False, count=False):
        image, image_shape, input_shape, images = self._prepare_image(image)

        with torch.no_grad():
            results = self._predict_boxes(images, image_shape, input_shape)
            if len(results[0]) <= 0:
                return image

            top_label = np.array(results[0][:, 5], dtype="int32")
            top_conf = results[0][:, 4]
            top_boxes = results[0][:, :4]

        font = self._font(image)
        thickness = int(max((image.size[0] + image.size[1]) // np.mean(input_shape), 1))

        if count:
            print("top_label:", top_label)
            classes_nums = np.zeros([self.num_classes])
            for i in range(self.num_classes):
                num = np.sum(top_label == i)
                if num > 0:
                    print(self.class_names[i], ":", num)
                classes_nums[i] = num
            print("classes_nums:", classes_nums)

        if crop:
            for i, _ in list(enumerate(top_label)):
                top, left, bottom, right = self._clip_box(top_boxes[i], image.size)
                dir_save_path = "img_crop"
                os.makedirs(dir_save_path, exist_ok=True)
                crop_image = image.crop([left, top, right, bottom])
                crop_image.save(os.path.join(dir_save_path, f"crop_{i}.png"), quality=95, subsampling=0)
                print(f"save crop_{i}.png to {dir_save_path}")

        for i, c in list(enumerate(top_label)):
            top, left, bottom, right = self._clip_box(top_boxes[i], image.size)
            label = f"{self.class_names[int(c)]} {top_conf[i]:.2f}"

            draw = ImageDraw.Draw(image)
            label_size = self._text_size(draw, label, font)
            text_origin = np.array([left, top - label_size[1]]) if top - label_size[1] >= 0 else np.array([left, top + 1])

            for j in range(thickness):
                draw.rectangle([left + j, top + j, right - j, bottom - j], outline=self.colors[c])
            draw.rectangle([tuple(text_origin), tuple(text_origin + label_size)], fill=self.colors[c])
            draw.text(text_origin, label, fill=(0, 0, 0), font=font)
            del draw

        return image

    @staticmethod
    def _clip_box(box, image_size):
        top, left, bottom, right = box
        top = max(0, np.floor(top).astype("int32"))
        left = max(0, np.floor(left).astype("int32"))
        bottom = min(image_size[1], np.floor(bottom).astype("int32"))
        right = min(image_size[0], np.floor(right).astype("int32"))
        return top, left, bottom, right

    def get_FPS(self, image, test_interval):
        image, image_shape, input_shape, images = self._prepare_image(image)

        with torch.no_grad():
            self._predict_boxes(images, image_shape, input_shape)

        t1 = time.time()
        for _ in range(test_interval):
            with torch.no_grad():
                self._predict_boxes(images, image_shape, input_shape)
        t2 = time.time()
        return (t2 - t1) / test_interval

    def get_map_txt(self, image_id, image, class_names, map_out_path):
        output_path = Path(map_out_path) / "detection-results" / f"{image_id}.txt"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        image, image_shape, input_shape, images = self._prepare_image(image)
        with torch.no_grad():
            results = self._predict_boxes(images, image_shape, input_shape)
            if len(results[0]) <= 0:
                output_path.write_text("", encoding="utf-8")
                return

            top_label = np.array(results[0][:, 5], dtype="int32")
            top_conf = results[0][:, 4]
            top_boxes = results[0][:, :4]

        with output_path.open("w", encoding="utf-8") as f:
            for i, c in list(enumerate(top_label)):
                predicted_class = self.class_names[int(c)]
                if predicted_class not in class_names:
                    continue

                top, left, bottom, right = self._clip_box(top_boxes[i], image.size)
                score = str(top_conf[i])
                f.write("%s %s %s %s %s %s\n" % (predicted_class, score[:6], left, top, right, bottom))
