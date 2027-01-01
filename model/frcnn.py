import torch.nn as nn

from .classifier import Resnet50RoIHead
from .resnet50 import resnet50
from .rpn import RegionProposalNetwork


class FasterRCNN(nn.Module):
    def __init__(
        self,
        num_classes,
        mode="training",
        feat_stride=16,
        anchor_scales=None,
        ratios=None,
        pretrained=False,
    ):
        super(FasterRCNN, self).__init__()
        self.feat_stride = feat_stride
        anchor_scales = anchor_scales or [8, 16, 32]
        ratios = ratios or [0.5, 1, 2]

        self.extractor, classifier = resnet50(pretrained)
        self.rpn = RegionProposalNetwork(
            1024,
            512,
            ratios=ratios,
            anchor_scales=anchor_scales,
            feat_stride=self.feat_stride,
            mode=mode,
        )
        self.head = Resnet50RoIHead(
            n_class=num_classes + 1,
            roi_size=14,
            spatial_scale=1,
            classifier=classifier,
        )

    def forward(self, x, scale=1.0, mode="forward"):
        if mode == "forward":
            img_size = x.shape[2:]
            base_feature = self.extractor.forward(x)
            _, _, rois, roi_indices, _ = self.rpn.forward(base_feature, img_size, scale)
            roi_cls_locs, roi_scores = self.head.forward(base_feature, rois, roi_indices, img_size)
            return roi_cls_locs, roi_scores, rois, roi_indices

        if mode == "extractor":
            return self.extractor.forward(x)

        if mode == "rpn":
            base_feature, img_size = x
            return self.rpn.forward(base_feature, img_size, scale)

        if mode == "head":
            base_feature, rois, roi_indices, img_size = x
            return self.head.forward(base_feature, rois, roi_indices, img_size)

        raise ValueError(f"Unsupported FasterRCNN forward mode: {mode}")

    def freeze_bn(self):
        for module in self.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
