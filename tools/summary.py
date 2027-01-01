import argparse

import torch
from thop import clever_format, profile
from torchsummary import summary

from config import CLASSES_PATH
from model.frcnn import FasterRCNN
from utils.utils import get_classes


def parse_args():
    parser = argparse.ArgumentParser(description="Show Faster R-CNN model summary.")
    parser.add_argument("--classes-path", default=str(CLASSES_PATH))
    parser.add_argument("--input-shape", type=int, nargs=2, default=[600, 600])
    return parser.parse_args()


def main():
    args = parse_args()
    _, num_classes = get_classes(args.classes_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FasterRCNN(num_classes).to(device)
    summary(model, (3, args.input_shape[0], args.input_shape[1]))

    dummy_input = torch.randn(1, 3, args.input_shape[0], args.input_shape[1]).to(device)
    flops, params = profile(model.to(device), (dummy_input,), verbose=False)
    flops = flops * 2
    flops, params = clever_format([flops, params], "%.3f")
    print(f"Total GFLOPS: {flops}")
    print(f"Total params: {params}")


if __name__ == "__main__":
    main()
