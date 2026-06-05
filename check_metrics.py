import torch
from utils.metrics import *

pred = torch.tensor([
    [
        [0, 1, 1],
        [1, 2, 2],
        [0, 1, 2],
    ]
])

target = torch.tensor([
    [
        [0, 0, 1],
        [1, 2, 2],
        [0, 0, 255],
    ]
])


print("Pixel Accuracy:", pixel_accuracy(pred, target, ignore_index=255))
print("Per-class IoU:", per_class_iou(pred, target, num_classes=3, ignore_index=255))
print("mIoU:", mean_iou(pred, target, num_classes=3, ignore_index=255))