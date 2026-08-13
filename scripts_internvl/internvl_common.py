"""
Shared InternVL3.5-8B utilities: dynamic tiling preprocessing, ChatML prompt
construction, and image-token expansion. Used by finetune_v1-v4.py and the
internvl_inference*.py scripts so all of them treat images/prompts identically.

Preprocessing (build_transform / find_closest_aspect_ratio / dynamic_preprocess /
load_image_tiles) follows the reference implementation from the InternVL model
card (https://huggingface.co/OpenGVLab/InternVL3_5-8B).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode

MODEL_ID = "OpenGVLab/InternVL3_5-8B"
IMAGE_KEY_ORDER = ["optical", "sar", "optical_ms", "thermal", "temporal_before", "temporal_after"]

# InternVL's img_context/img_start/img_end special tokens (already in the shipped tokenizer).
IMG_START_TOKEN = "<img>"
IMG_END_TOKEN = "</img>"
IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"

# Derived from the InternVL3_5-8B config: (force_image_size / patch_size)^2 * downsample_ratio^2
# = (448 / 14)^2 * 0.5^2 = 256. Overridden at runtime from model.num_image_token when available.
NUM_IMAGE_TOKEN = 256

# ChatML template matching InternVL's "internvl2_5" conversation template (used by InternVL3.5's
# Qwen3-based checkpoints), kept short/neutral so it stays identical between train and eval.
SYSTEM_MESSAGE = "You are a helpful assistant for remote sensing image analysis."

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size: int):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = sorted(
        {(i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1)
         if min_num <= i * j <= max_num},
        key=lambda x: x[0] * x[1],
    )

    target_aspect_ratio = find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def load_image_tiles(image_path, input_size=448, max_num=6) -> torch.Tensor:
    """Load an image file and return a (num_tiles, 3, input_size, input_size) tensor."""
    image = Image.open(image_path).convert("RGB")
    transform = build_transform(input_size)
    tiles = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    return torch.stack([transform(tile) for tile in tiles])


def build_multi_image_pixel_values(
    image_paths: Dict[str, str],
    image_root,
    image_key_order: List[str] = IMAGE_KEY_ORDER,
    max_tiles: int = 6,
) -> Tuple[torch.Tensor, List[int]]:
    """Load every present image in `image_key_order` and concatenate their tiles.

    Returns (pixel_values [total_tiles, 3, 448, 448], num_patches_list per image).
    """
    image_root = Path(image_root)
    tiles_per_image = []
    for key in image_key_order:
        p = image_paths.get(key)
        if not p:
            continue
        abs_path = (image_root / p).resolve()
        tiles_per_image.append(load_image_tiles(abs_path, max_num=max_tiles))

    if not tiles_per_image:
        return torch.zeros((0, 3, 448, 448)), []

    num_patches_list = [t.shape[0] for t in tiles_per_image]
    pixel_values = torch.cat(tiles_per_image, dim=0)
    return pixel_values, num_patches_list


def build_multi_image_question(question: str, num_patches_list: List[int]) -> str:
    """Prefix `question` with one `<image>` placeholder per image (labeled when >1)."""
    n = len(num_patches_list)
    if n == 0:
        return question
    if n == 1:
        return f"<image>\n{question}"
    prefix = "".join(f"Image-{i + 1}: <image>\n" for i in range(n))
    return prefix + question


def expand_image_tokens(text: str, num_patches_list: List[int], num_image_token: int = NUM_IMAGE_TOKEN) -> str:
    """Replace each literal `<image>` placeholder (in order) with its expanded token span."""
    for num_patches in num_patches_list:
        image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * num_image_token * num_patches + IMG_END_TOKEN
        text = text.replace("<image>", image_tokens, 1)
    return text


def build_prompt_texts(question: str, answer: Optional[str] = None):
    """Build ChatML text matching InternVL's `internvl2_5` conversation template.

    Returns `prompt_only` if answer is None, else (prompt_only, full_text).
    """
    prompt_only = (
        f"<|im_start|>system\n{SYSTEM_MESSAGE}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    if answer is None:
        return prompt_only
    full_text = prompt_only + f"{answer}<|im_end|>\n"
    return prompt_only, full_text


def extract_images_and_question(messages: List[Dict]) -> Tuple[List[str], str]:
    """Pull ordered image paths and the question text out of a qwen_converter.py-style
    `messages` record (list of {"role": "user", "content": [{"type": "image"/"text", ...}]})."""
    image_paths = []
    text_parts = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        for item in msg.get("content", []):
            if item.get("type") == "image":
                img = item["image"]
                if img.startswith("file://"):
                    img = img[len("file://"):]
                image_paths.append(img)
            elif item.get("type") == "text":
                text_parts.append(item["text"])
    return image_paths, " ".join(text_parts)
