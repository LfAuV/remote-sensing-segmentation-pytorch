from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image
import torch
import random
import numpy as np


class LoveDADataset(Dataset):
    def __init__(
            self, 
            root, 
            split = "Train", 
            domains = {"Urban", "Rural"},
            image_size = 512,
            augment=False):
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.domains = domains
        self.image_size = image_size
        self.augment = augment

        self.samples = []

        for domain in self.domains:
            image_dir = self.root / self.split / domain / "images_png"
            mask_dir = self.root / self.split / domain/ "masks_png"

            if not image_dir.exists():
                raise FileNotFoundError(f"Image directory not found: {image_dir}")
            
            if not mask_dir.exists():
                raise FileNotFoundError(f"Mask directory not found: {mask_dir}")
            
            image_paths = sorted([p for p in image_dir.glob("*.png") if not p.name.startswith("._")])

            for image_path in image_paths:
                mask_path = mask_dir / image_path.name

                if mask_path.exists():
                    self.samples.append((image_path, mask_path))
                else:
                    print(f"[Waring] Mask not found for image: {image_path.name}")
            
        
        if len(self.samples) == 0:
            raise RuntimeError(
                f"No image-mask pairs found in {self.root / split}. "
                f"Please check your LoveDA folder structure."
            )
    
    def __len__(self):
        return len(self.samples)
    

    def _resize(self, image, mask):
        image = image.resize(
            (self.image_size, self.image_size),
            resample = Image.BILINEAR,
        )

        mask = mask.resize(
            (self.image_size, self.image_size),
            resample = Image.NEAREST,
        )

        return image, mask

    def _augment(self, image, mask):
        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        
        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
        
        return image, mask
    
    def _prepare_image(self, image):
        image = np.array(image).astype(np.float32) / 255.0

        # HWC->CHW
        image = image.transpose(2, 0, 1)

        image = torch.from_numpy(image).float()

        return image
    
    def _prepare_mask(self, mask):
        mask = np.array(mask).astype(np.int64)

        new_mask = np.full_like(mask, fill_value=255, dtype=np.int64)

        valid = (mask >= 1) & (mask <= 7)
        
        new_mask[valid] = mask[valid] - 1

        new_mask = torch.from_numpy(new_mask).long()
        return new_mask
    
    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)

        image, mask = self._resize(image, mask)

        if self.augment:
            image, mask = self._augment(image, mask)
        
        image = self._prepare_image(image)
        mask = self._prepare_mask(mask)
        return {
            "image": image,
            "mask": mask,
            "image_path": str(image_path),
            "mask_path": str(mask_path)
        }