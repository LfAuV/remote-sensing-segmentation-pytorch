import torch
from torch.utils.data import DataLoader
from pathlib import Path
from utils.visualize import save_image_mask
from datasets.loveda import LoveDADataset
from utils.metrics import pixel_accuracy, mean_iou

def main():
    dataset = LoveDADataset(
        root="data/LoveDA",
        split="Train",
        domains=("Urban", "Rural"),
        image_size=512,
        augment=True,
    )

    print(f"Total samples: {len(dataset)}")

    sample = dataset[0]
    image = sample["image"]
    mask = sample["mask"]

    save_dir = Path("outputs/debug")
    save_dir.mkdir(parents=True, exist_ok=True)
    save_image_mask(
        image,
        mask,
        save_path=save_dir / "sample_0.png"
    )

    print("Single sample:")
    print("image shape:", image.shape)
    print("mask shape:", mask.shape)
    print("image dtype:", image.dtype)
    print("mask dtype:", mask.dtype)
    print("mask unique values:", torch.unique(mask))

    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    batch = next(iter(dataloader))

    masks = batch["mask"]

    fake_pred = masks.clone()

    print("fake pred pixel acc:", pixel_accuracy(fake_pred, masks))
    print("fake pred mIoU:", mean_iou(fake_pred, masks))

    print("\nBatch:")
    print("batch image shape:", batch["image"].shape)
    print("batch mask shape:", batch["mask"].shape)
    print("batch mask unique values:", torch.unique(batch["mask"]))


if __name__ == "__main__":
    main()
