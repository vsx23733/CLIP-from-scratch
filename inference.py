"""Retrieve existing dataset images that best match a structured text prompt."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from constants import (
    COLORS,
    DIRECTIONS,
    EMBED_DIM,
    MAX_LEN,
    PAD,
    SHAPES,
    UNK,
    VOCAB,
    VOCAB_SIZE,
    WORD2ID,
    device,
)
from models import CLIP


def load_model(checkpoint_path: Path) -> CLIP:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        if checkpoint.get("vocab", VOCAB) != VOCAB:
            raise ValueError("The model checkpoint vocabulary does not match constants.py")
        if checkpoint.get("max_len", MAX_LEN) != MAX_LEN:
            raise ValueError("The model checkpoint max_len does not match constants.py")
        state_dict = checkpoint["model"]
        embed_dim = checkpoint.get("embed_dim", EMBED_DIM)
    else:
        state_dict = checkpoint
        embed_dim = EMBED_DIM

    model = CLIP(vocab_size=VOCAB_SIZE, max_len=MAX_LEN, embed_dim=embed_dim).to(device)
    projection_weight = state_dict.get("text_encoder.proj.weight")
    if (
        projection_weight is not None
        and projection_weight.shape != model.text_encoder.proj.weight.shape
    ):
        raise ValueError(
            "This checkpoint uses the old order-insensitive text encoder. "
            "Use a checkpoint trained with the current models.py."
        )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def tokenize_prompt(prompt: str) -> torch.Tensor:
    words = prompt.lower().split()
    valid = (
        len(words) == MAX_LEN
        and words[0] == "a"
        and words[1] in COLORS
        and words[2] in SHAPES
        and words[3] in DIRECTIONS
        and words[4:6] == ["of", "a"]
        and words[6] in COLORS
        and words[7] in SHAPES
    )
    if not valid:
        raise ValueError(
            "Prompt must match: 'a <color> <shape> <direction> of a "
            "<color> <shape>' (for example: 'a red circle left of a blue square')."
        )

    token_ids = [WORD2ID.get(word, WORD2ID[UNK]) for word in words]
    token_ids += [WORD2ID[PAD]] * (MAX_LEN - len(token_ids))
    return torch.tensor(token_ids, dtype=torch.long)


def load_image(path: Path) -> np.ndarray:
    """Convert an RGBA image to RGB over the same white background used in training."""
    image = Image.open(path).convert("RGBA")
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(background, image).convert("RGB"))


@torch.no_grad()
def embed_images(
    model: CLIP, data_root: Path, filenames: list[str], batch_size: int
) -> torch.Tensor:
    embeddings = []
    for start in range(0, len(filenames), batch_size):
        batch_files = filenames[start:start + batch_size]
        batch_images = np.stack([
            load_image(data_root / "images" / filename)
            for filename in batch_files
        ])
        images = torch.from_numpy(batch_images).permute(0, 3, 1, 2).contiguous()
        images = images.float().div_(255.0).to(device)
        embeddings.append(model.encode_image(images).cpu())
    return torch.cat(embeddings)


def retrieve_images(
    model: CLIP,
    prompt: str,
    data_root: Path,
    filenames: list[str],
    top_k: int,
    batch_size: int,
) -> list[tuple[str, float]]:
    if not filenames:
        raise ValueError("No candidate images were selected.")
    if not 1 <= top_k <= len(filenames):
        raise ValueError(f"top_k must be between 1 and {len(filenames)}.")

    prompt_tokens = tokenize_prompt(prompt).unsqueeze(0).to(device)
    image_embeddings = embed_images(model, data_root, filenames, batch_size)
    with torch.no_grad():
        text_embedding = model.encode_text(prompt_tokens).cpu()[0]
    similarities = image_embeddings @ text_embedding
    scores, indices = similarities.topk(top_k)
    return [
        (filenames[index], float(score))
        for index, score in zip(indices.tolist(), scores.tolist())
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Find existing dataset images matching a structured caption."
    )
    parser.add_argument("--query", required=True, help="caption in the trained format")
    parser.add_argument("--data", type=Path, default=Path("clip_dataset"))
    parser.add_argument(
        "--metadata", default="metadata_hard_negatives.json",
        help="metadata file used to select candidate images",
    )
    parser.add_argument(
        "--model", type=Path, default=Path("runs_ordered/seed_4/model.pt")
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--max-images", type=int, default=20000,
        help="maximum number of dataset images to search",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    if args.max_images < 1 or args.batch_size < 1:
        parser.error("--max-images and --batch-size must be positive.")
    if not args.model.is_file():
        parser.error(f"Model checkpoint not found: {args.model}")

    metadata_path = args.data / args.metadata
    if not metadata_path.is_file():
        parser.error(f"Metadata file not found: {metadata_path}")
    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    entries = sorted(
        metadata.items(),
        key=lambda item: int(item[0].split("_")[1].split(".")[0]),
    )[:args.max_images]
    filenames = [filename for filename, _ in entries]

    model = load_model(args.model)
    results = retrieve_images(
        model, args.query, args.data, filenames, args.top_k, args.batch_size
    )
    print(f"Prompt: {args.query}")
    for rank, (filename, score) in enumerate(results, start=1):
        caption = metadata[filename].get("caption", "")
        print(f"{rank}. {filename}  cosine_similarity={score:.4f}  caption={caption}")


if __name__ == "__main__":
    main()
