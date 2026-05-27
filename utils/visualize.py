import numpy as np
from PIL import Image

LOVEDA_COLORS = np.array([
    [255, 255, 255], #class 0
    [255, 0, 0], #1
    [255, 255, 0],
    [0, 0, 255],
    [159, 129, 183],
    [0, 255, 0],
    [255, 195, 128],
    ],
    dtype=np.uint8
)


def mask2rgb(mask):
    """
    Convert the mask [H, W] to  [H, W, 3]
    """
    mask = mask.cpu().numpy()

    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id in range(7):
        rgb[mask == class_id] = LOVEDA_COLORS[class_id]
    
    rgb[mask == 255] = [0, 0, 0]

    return rgb

def image2rgb(image):
    image = image.cpu().numpy()
    image = image.transpose(1, 2, 0)
    image = np.clip(image, 0, 1)
    image = (image*255).astype(np.uint8)

    return image

def save_image_mask(image, mask, save_path):
    image_rgb = image2rgb(image)
    mask_rgb = mask2rgb(mask)

    canvas = np.concatenate([image_rgb, mask_rgb], axis=1)

    Image.fromarray(canvas).save(save_path)