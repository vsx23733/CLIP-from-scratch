import argparse
import json
import random
from pathlib import Path
from itertools import product

import numpy as np
import torch
from PIL import Image

from models import CLIP
from make_data import generate_colored_image
from constants import *

def load_image(path: str | Path) -> np.ndarray:
    """RGBA png with transparent background -> RGB uint8 on a white background."""
    img = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(bg, img).convert("RGB"), dtype=np.uint8)


def load_model(path_to_model_weights: str):
    checkpoint = torch.load(path_to_model_weights, map_location=device)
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
    if (projection_weight is not None and
            projection_weight.shape != model.text_encoder.proj.weight.shape):
        raise ValueError(
            "This checkpoint uses the old order-insensitive text encoder. "
            "Retrain the model before running these tests."
        )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def tokenize(caption: str) -> torch.Tensor:
    word_ids = [WORD2ID.get(word, WORD2ID[UNK]) for word in caption.lower().split()]
    word_ids = word_ids[:MAX_LEN]
    word_ids += [WORD2ID[PAD]] * (MAX_LEN - len(word_ids))
    return torch.tensor(word_ids, dtype=torch.long)


def load_test_dataset(dataset_path: Path):
    dataset_path = Path(dataset_path)
    with open(dataset_path / "records.json", encoding="utf-8") as file:
        records = json.load(file)
    if not records:
        raise ValueError(f"No test records found in {dataset_path}")

    images = []
    true_captions = []
    false_captions = []
    for filename, captions in records.items():
        images.append(
            torch.from_numpy(load_image(dataset_path / filename).copy())
            .permute(2, 0, 1)
            .contiguous()
        )
        true_captions.append(captions["true_caption"])
        false_captions.append(captions.get("false_caption"))

    return torch.stack(images), true_captions, false_captions


@torch.no_grad()
def embed_images(model, images: torch.Tensor, batch_size: int = 128) -> torch.Tensor:
    model.eval()
    embeddings = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size].float().div(255.0).to(device)
        embeddings.append(model.encode_image(batch).cpu())
    return torch.cat(embeddings)


@torch.no_grad()
def embed_captions(model, captions: list, batch_size: int = 128) -> torch.Tensor:
    model.eval()
    embeddings = []
    for start in range(0, len(captions), batch_size):
        batch = torch.stack(
            [tokenize(caption) for caption in captions[start:start + batch_size]]
        ).to(device)
        embeddings.append(model.encode_text(batch).cpu())
    return torch.cat(embeddings)


def evaluate_caption_swaps(model, dataset_path: Path):
    images, true_captions, false_captions = load_test_dataset(dataset_path)
    if any(caption is None for caption in false_captions):
        raise ValueError(f"Expected true/false caption pairs in {dataset_path}")

    image_embeddings = embed_images(model, images)
    caption_embeddings = embed_captions(model, true_captions + false_captions)
    count = len(true_captions)
    true_scores = (image_embeddings * caption_embeddings[:count]).sum(dim=1)
    false_scores = (image_embeddings * caption_embeddings[count:]).sum(dim=1)
    margins = true_scores - false_scores
    ties = margins.abs() <= 1e-6
    correct = (margins > 1e-6).float() + 0.5 * ties.float()

    return {
        "accuracy": float(correct.mean().item()),
        "tie_rate": float(ties.float().mean().item()),
        "mean_similarity_margin": float(margins.mean().item()),
    }


def evaluate_unseen_retrieval(model, dataset_path: Path):
    images, true_captions, _ = load_test_dataset(dataset_path)
    image_embeddings = embed_images(model, images)
    text_embeddings = embed_captions(model, true_captions)
    similarities = image_embeddings @ text_embeddings.T

    correct = torch.tensor(
        [[image_caption == candidate for candidate in true_captions]
         for image_caption in true_captions],
        dtype=torch.bool,
    )
    results = {}
    top_k = min(5, len(true_captions))
    for name, scores, matches in (
        ("i2t", similarities, correct),
        ("t2i", similarities.T, correct.T),
    ):
        top = scores.topk(top_k, dim=1).indices
        hits = matches.gather(1, top)
        results[f"{name}_R@1"] = float(hits[:, 0].float().mean().item())
        results[f"{name}_R@5"] = float(hits.any(dim=1).float().mean().item())
    return results


def generate_wrong_caption(metadata: dict, swap_type: str):
    true_caption = metadata["caption"]
    shape_1, shape_2 = metadata["shape_1"], metadata["shape_2"]
    color_1, color_2 = metadata["color_1"], metadata["color_2"]
    relationship = metadata["relationship"]

    if swap_type == "color":
        false_caption = f"a {color_2} {shape_1} {relationship} of a {color_1} {shape_2}"
    elif swap_type == "relation":
        false_caption = f"a {color_2} {shape_2} {relationship} of a {color_1} {shape_1}"
    else:
        raise ValueError(f"Unknown swap type: {swap_type}")

    return {
            "true_caption": true_caption,
            "false_caption": false_caption
    }

def generate_caption(metadata: dict):
    shape_1, shape_2 = metadata["shape_1"], metadata["shape_2"]
    color_1, color_2 = metadata["color_1"], metadata["color_2"]
    relationship = metadata["relationship"]

    return f"a {color_1} {shape_1} {relationship} of a {color_2} {shape_2}"



def generate_test1_dataset(n_samples=500, dataset_path=r"C:\Users\axelo\Documents\Back up documents\Documents\PGE5\FUTURE OF AI\CLIP_PROJECT\clip_dataset\test1_dataset"):
    dataset_path = Path(dataset_path)
    dataset_path.mkdir(parents=True, exist_ok=True)

    records = {}

    for i in range(n_samples):
        while True:
            generated_img, generated_metadata = generate_colored_image()
            if generated_metadata["color_1"] != generated_metadata["color_2"]:
                break

        generated_img.save(dataset_path / f"img_{i}.png")

        caption_set = generate_wrong_caption(generated_metadata, swap_type="color")
        records[f"img_{i}.png"] = caption_set

    with open(dataset_path / "records.json", "w") as f:
        json.dump(records, f)


def generate_test2_dataset(n_samples=500, dataset_path=r"C:\Users\axelo\Documents\Back up documents\Documents\PGE5\FUTURE OF AI\CLIP_PROJECT\clip_dataset\test2_dataset"):
    dataset_path = Path(dataset_path)
    dataset_path.mkdir(parents=True, exist_ok=True)

    records = {}

    for i in range(n_samples):
        while True:
            generated_img, generated_metadata = generate_colored_image()
            object_1 = (generated_metadata["color_1"], generated_metadata["shape_1"])
            object_2 = (generated_metadata["color_2"], generated_metadata["shape_2"])
            if object_1 != object_2:
                break

        generated_img.save(dataset_path / f"img_{i}.png")

        caption_set = generate_wrong_caption(generated_metadata, swap_type="relation")
        records[f"img_{i}.png"] = caption_set

    with open(dataset_path / "records.json", "w") as f:
        json.dump(records, f)


def generate_test3_dataset(n_samples=500, dataset_path=r"C:\Users\axelo\Documents\Back up documents\Documents\PGE5\FUTURE OF AI\CLIP_PROJECT\clip_dataset\test3_dataset", seed=0):
    dataset_path = Path(dataset_path)
    dataset_path.mkdir(parents=True, exist_ok=True)

    objects = [
        (color, shape)
        for color in COLORS
        for shape in SHAPES
    ]

    params_list = [
        {
            "fig1": [shape1, color1],
            "fig2": [shape2, color2],
            "relationship": relationship,
        }
        for (color1, shape1), (color2, shape2), relationship
        in product(objects, objects, DIRECTIONS)
        if (color1, shape1) in HELD_OUT or (color2, shape2) in HELD_OUT
    ]

    rng = random.Random(seed)
    rng.shuffle(params_list)
    records = {}

    for i in range(n_samples):
        params = params_list[i % len(params_list)]
        generated_img, generated_metadata = generate_colored_image(params=params)
        generated_img.save(dataset_path / f"img_{i}.png")

        caption = generate_caption(generated_metadata)

        records[f"img_{i}.png"] = {
            "true_caption": caption,
            "false_caption": None,
        }

    with open(dataset_path / "records.json", "w") as f:
        json.dump(records, f)


def main():
    parser = argparse.ArgumentParser(description="Generate test datasets and evaluate a trained CLIP model.")
    parser.add_argument("--model", type=Path, default=Path("runs/seed_0/model.pt"))
    parser.add_argument("--test1-path", type=Path, default=Path("clip_dataset/test1_dataset"))
    parser.add_argument("--test2-path", type=Path, default=Path("clip_dataset/test2_dataset"))
    parser.add_argument("--test3-path", type=Path, default=Path("clip_dataset/test3_dataset"))
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)
    generate_test1_dataset(args.samples, args.test1_path)
    generate_test2_dataset(args.samples, args.test2_path)
    generate_test3_dataset(args.samples, args.test3_path, seed=args.seed)

    model = load_model(args.model)
    results = {
        "color_swap": evaluate_caption_swaps(model, args.test1_path),
        "relation_swap": evaluate_caption_swaps(model, args.test2_path),
        "unseen_combinations": evaluate_unseen_retrieval(model, args.test3_path),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()




