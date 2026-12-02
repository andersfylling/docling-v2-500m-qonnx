"""Convert one rendered image to the native little-endian .page format."""

from pathlib import Path
import struct

import numpy as np
from PIL import Image

from .native import PathArg

IMAGE_TOKEN = 100337
TOKENS_PER_TILE = 64
VOCAB = 133800
MAX_POSITIONS = 32768
TILE_SHAPE = (3, 512, 512)


def load_processor(processor_dir: PathArg):
    from transformers import AutoProcessor

    path = Path(processor_dir).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"local processor directory not found: {path}")
    # The reference used Pillow; don't let an installed torchvision select
    # a different resize backend.
    return AutoProcessor.from_pretrained(path, local_files_only=True, backend="pil")


def prepare_page(image: PathArg, page: PathArg, processor) -> None:
    """Apply the reference prompt and write unpadded prompt IDs and real tiles."""
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "<doclang>"}]}
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    with Image.open(image) as source:
        with source.convert("RGB") as rgb:
            batch = processor(text=prompt, images=rgb, return_tensors="np", fine_route=False)
    if "tile_fine_mask" in batch:
        raise ValueError("expected the coarse image route")

    ids = np.asarray(batch["input_ids"])
    attention_mask = np.asarray(batch["attention_mask"])
    if (
        ids.ndim != 2 or ids.shape[0] != 1 or attention_mask.shape != ids.shape
        or not np.all(attention_mask == 1)
    ):
        raise ValueError("expected one unpadded prompt")
    ids = ids[0]
    if (
        not 0 < ids.size < MAX_POSITIONS or not np.issubdtype(ids.dtype, np.integer)
        or np.any((ids < 0) | (ids >= VOCAB))
    ):
        raise ValueError("invalid prompt IDs or length")

    pixels = np.asarray(batch["pixel_values"])
    tile_mask = np.asarray(batch["pixel_attention_mask"])
    if (
        pixels.ndim != 5 or pixels.shape[0] != 1 or pixels.shape[2:] != TILE_SHAPE
        or tile_mask.shape != pixels.shape[:2] or not np.all((tile_mask == 0) | (tile_mask == 1))
    ):
        raise ValueError("expected one batch of 3×512×512 tiles and a binary tile mask")
    pixels = pixels[tile_mask.astype(bool, copy=False)]
    positions = np.flatnonzero(ids == IMAGE_TOKEN)
    if not len(pixels) or positions.size != len(pixels) * TOKENS_PER_TILE:
        raise ValueError("image placeholders do not match the number of real tiles")
    runs = positions.reshape(-1, TOKENS_PER_TILE)
    if not np.all(np.diff(runs, axis=1) == 1) or not np.all(runs[1:, 0] > runs[:-1, -1] + 1):
        raise ValueError("expected contiguous image placeholders separated by tile boundaries")

    with Path(page).open("wb") as f:
        f.write(struct.pack("<II", ids.size, len(pixels)))
        ids.astype("<i8", copy=False).tofile(f)
        pixels.astype("<f4", copy=False).tofile(f)
