import torch
from torch.utils.data import DataLoader

from datasets.loveda import LoveDADataset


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
        pin_memory=True,
    )

    batch = next(iter(dataloader))

    print("\nBatch:")
    print("batch image shape:", batch["image"].shape)
    print("batch mask shape:", batch["mask"].shape)
    print("batch mask unique values:", torch.unique(batch["mask"]))


if __name__ == "__main__":
    main()
