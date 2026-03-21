from __future__ import annotations

from typing import Any

import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _build_transform(input_size: int):
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode

    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _find_closest_aspect_ratio(
    aspect_ratio: float, target_ratios: list[tuple[int, int]]
) -> tuple[int, int]:
    best = target_ratios[0]
    best_diff = float("inf")
    for r in target_ratios:
        diff = abs(aspect_ratio - (r[0] / r[1]))
        if diff < best_diff:
            best = r
            best_diff = diff
    return best


def _dynamic_preprocess(
    image: Any, image_size: int, use_thumbnail: bool, max_num: int
) -> list[Any]:
    # 参考 InternVL2 官方 README 的实现：按长宽比分块，附加 thumbnail
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    min_num = 1
    max_num = int(max_num)
    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda x: x[0] * x[1],
    )
    target_aspect_ratio = _find_closest_aspect_ratio(aspect_ratio, target_ratios)

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    cols = target_width // image_size
    for i in range(blocks):
        box = (
            (i % cols) * image_size,
            (i // cols) * image_size,
            ((i % cols) + 1) * image_size,
            ((i // cols) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def load_image_from_pil(image: Any, input_size: int = 448, max_num: int = 12) -> torch.Tensor:
    """
    输入 PIL.Image.Image，输出 pixel_values: [n_tiles, 3, H, W]
    """
    transform = _build_transform(input_size=input_size)
    images = _dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(im) for im in images]
    return torch.stack(pixel_values)
