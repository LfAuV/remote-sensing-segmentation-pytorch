import torch


def pixel_accuracy(pred, target, ignore_index=255):
    valid = target != ignore_index

    correct = (pred == target) & valid
    total = valid.sum()

    if total == 0:
        return 0.0
    
    acc = correct.sum().float() / total.float()
    return acc.item()

def per_class_iou(pred, target, num_classes=7, ignore_index=255):
    valid = target != ignore_index

    ious = []
    for class_id in range(num_classes):
        pred_class  = (pred == class_id) & valid
        target_class = (target == class_id) & valid

        intersection = (pred_class & target_class).sum().float()
        union = (pred_class | target_class).sum().float()

        if union == 0:
            ious.append(float("nan"))
        else:
            ious.append((intersection / union).item())

    return ious


def mean_iou(pred, target, num_classes=7, ignore_index=255):
    ious = per_class_iou(
        pred,
        target,
        num_classes=num_classes,
        ignore_index=ignore_index
    )

    valid_ious = [iou for iou in ious if iou == iou]

    if len(valid_ious) == 0:
        return 0.0
    
    return sum(valid_ious) / len(valid_ious)


