"""
Train the mini-CLIP (models.py) on the shapes dataset produced by make_data.py.

Expected layout (created by make_data.py):
    clip_dataset/images/image_0.png ...
    clip_dataset/metadata.json      {filename: {caption, shape_1, shape_2, color_1, color_2, relationship}}

Usage:
    python train.py                       # default settings, seed 42
    python train.py --seed 1 --epochs 15  # other seed / longer run
"""
import matplotlib
matplotlib.use("Agg")

import os
import sys
import json
import time
import random
import logging
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image

from models import CLIP

# ── vocabulary (must match make_data.py) ─────────────────────────────────────
COLORS = ["red", "green", "blue", "yellow"]
SHAPES = ["circle", "square", "triangle"]
DIRECTIONS = ["left", "right", "up", "down"]

PAD, UNK = "<pad>", "<unk>"
VOCAB = [PAD, UNK, "a", "of"] + COLORS + SHAPES + DIRECTIONS
WORD2ID = {w: i for i, w in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)
MAX_LEN = 8  # "a red circle left of a blue square" -> 8 tokens

# (colour, shape) pairs the model never sees during training.
# An image is held out if EITHER of its two shapes is one of these.
HELD_OUT = {("yellow", "triangle"), ("green", "circle")}


def tokenize(caption: str) -> torch.Tensor:
    ids = [WORD2ID.get(w, WORD2ID[UNK]) for w in caption.lower().split()][:MAX_LEN]
    ids += [WORD2ID[PAD]] * (MAX_LEN - len(ids))
    return torch.tensor(ids, dtype=torch.long)


def is_held_out(meta: dict) -> bool:
    return ((meta["color_1"], meta["shape_1"]) in HELD_OUT or
            (meta["color_2"], meta["shape_2"]) in HELD_OUT)


# ── data loading ─────────────────────────────────────────────────────────────
def load_image(path: str) -> np.ndarray:
    """RGBA png with transparent background -> RGB uint8 on a white background."""
    img = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(bg, img).convert("RGB"), dtype=np.uint8)


def load_split(root, entries):
    """entries: list of (filename, meta). Returns uint8 images (N,3,64,64), tokens (N,L), captions."""
    X = np.stack([load_image(os.path.join(root, "images", fn)) for fn, _ in entries])
    X = torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()          # uint8, saves RAM
    C = torch.stack([tokenize(m["caption"]) for _, m in entries])
    caps = [m["caption"] for _, m in entries]
    return X, C, caps


def to_float(x_uint8: torch.Tensor) -> torch.Tensor:
    return x_uint8.float().div_(255.0)


# ── loss & metrics ───────────────────────────────────────────────────────────
def info_nce_loss(logits: torch.Tensor) -> torch.Tensor:
    """Symmetric contrastive loss: image->text and text->image cross-entropy."""
    targets = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


@torch.no_grad()
def embed(model, X, C, device, batch=512):
    model.eval()
    img, txt = [], []
    for i in range(0, X.size(0), batch):
        img.append(model.encode_image(to_float(X[i:i + batch]).to(device)).cpu())
        txt.append(model.encode_text(C[i:i + batch].to(device)).cpu())
    return torch.cat(img), torch.cat(txt)


def retrieval_recall(img_emb, txt_emb, captions, gallery=100, n_galleries=20, seed=0):
    """
    Recall@1 / @5 in both directions over random galleries of `gallery` images.
    Several images can share the same caption, so a hit counts if the retrieved
    item has the same caption text as the query's ground truth.
    """
    g = torch.Generator().manual_seed(seed)
    cap_ids = {c: i for i, c in enumerate(sorted(set(captions)))}
    labels = torch.tensor([cap_ids[c] for c in captions])
    res = {"i2t_R@1": [], "i2t_R@5": [], "t2i_R@1": [], "t2i_R@5": []}
    for _ in range(n_galleries):
        idx = torch.randperm(img_emb.size(0), generator=g)[:gallery]
        sims = img_emb[idx] @ txt_emb[idx].T            # (gallery images, gallery captions)
        lab = labels[idx]
        same = lab[:, None] == lab[None, :]             # same[i, j]: caption j is correct for image i
        for name, s, ok in (("i2t", sims, same), ("t2i", sims.T, same.T)):
            top = s.topk(5, dim=1).indices
            hits = ok.gather(1, top)
            res[f"{name}_R@1"].append(hits[:, 0].float().mean().item())
            res[f"{name}_R@5"].append(hits.any(dim=1).float().mean().item())
    return {k: float(np.mean(v)) for k, v in res.items()}


# ── plots ────────────────────────────────────────────────────────────────────
def plot_samples(X, captions, filename, n=16):
    fig, axes = plt.subplots(4, 4, figsize=(9, 10))
    for ax, img, cap in zip(axes.flat, X[:n], captions[:n]):
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.set_title(cap, fontsize=7)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(filename, dpi=120)
    plt.close(fig)


def plot_curves(losses, r1s, filename):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(range(1, len(losses) + 1), losses, linewidth=2)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("InfoNCE loss")
    axes[0].set_title("Contrastive training loss")
    axes[1].plot(range(1, len(r1s) + 1), r1s, linewidth=2, color="#DD8452")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Recall@1 (image→text)")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Validation retrieval, gallery of 100")
    fig.tight_layout()
    fig.savefig(filename, dpi=120)
    plt.close(fig)


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="clip_dataset")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-images", type=int, default=30000,
                   help="how many images of the dataset to use (keeps RAM/CPU time reasonable)")
    p.add_argument("--n-test", type=int, default=2000, help="held-out images with familiar combinations")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--out", default="runs")
    args = p.parse_args()

    out_dir = os.path.join(args.out, f"seed_{args.seed}")
    os.makedirs(out_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s  %(message)s",
        handlers=[logging.FileHandler(os.path.join(out_dir, "train.log"), mode="w"),
                  logging.StreamHandler(sys.stdout)],
    )
    log = logging.getLogger(__name__)

    # reproducibility
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    log.info(f"Device: {device}  |  seed {args.seed}")

    # ── Dataset ──────────────────────────────────────────────────────────────
    meta_path = os.path.join(args.data, "metadata.json")
    if not os.path.exists(meta_path):
        sys.exit(f"{meta_path} not found: run `python make_data.py` first.")
    with open(meta_path) as f:
        metadata = json.load(f)

    entries = sorted(metadata.items(), key=lambda kv: int(kv[0].split("_")[1].split(".")[0]))
    entries = entries[:args.max_images]

    unseen = [e for e in entries if is_held_out(e[1])]
    seen = [e for e in entries if not is_held_out(e[1])]
    rng = random.Random(args.seed)
    rng.shuffle(seen)
    test, train = seen[:args.n_test], seen[args.n_test:]
    log.info(f"Images used: {len(entries)}  ->  train {len(train)} | "
             f"test (familiar) {len(test)} | unseen combos {len(unseen)}  (held out: {sorted(HELD_OUT)})")

    # Save the split so the evaluation / "break it" scripts reuse exactly the same images
    with open(os.path.join(out_dir, "split.json"), "w") as f:
        json.dump({"train": [e[0] for e in train], "test": [e[0] for e in test],
                   "unseen": [e[0] for e in unseen], "held_out": sorted(HELD_OUT)}, f)

    t_load = time.time()
    X_tr, C_tr, caps_tr = load_split(args.data, train)
    X_te, C_te, caps_te = load_split(args.data, test)
    log.info(f"Loaded images in {time.time() - t_load:.1f}s  (image tensor {tuple(X_tr.shape[1:])})")
    plot_samples(X_tr, caps_tr, os.path.join(out_dir, "samples.png"))

    # ── Model ────────────────────────────────────────────────────────────────
    model = CLIP(vocab_size=VOCAB_SIZE, max_len=MAX_LEN, embed_dim=args.embed_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"Model parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # ── Training ─────────────────────────────────────────────────────────────
    losses, val_r1 = [], []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(X_tr.size(0))
        epoch_loss, n_batches = 0.0, 0
        for i in range(0, X_tr.size(0), args.batch):
            idx = perm[i:i + args.batch]
            xb = to_float(X_tr[idx]).to(device)
            cb = C_tr[idx].to(device)
            logits, _, _ = model(xb, cb)
            loss = info_nce_loss(logits)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1
        sched.step()

        img_emb, txt_emb = embed(model, X_te, C_te, device)
        rec = retrieval_recall(img_emb, txt_emb, caps_te, seed=args.seed)
        losses.append(epoch_loss / n_batches)
        val_r1.append(rec["i2t_R@1"])
        temp = 1.0 / model.logit_scale.clamp(0, np.log(100.0)).exp().item()
        log.info(f"Epoch {epoch:2d}/{args.epochs}  loss={losses[-1]:.4f}  "
                 f"i2t R@1={rec['i2t_R@1']:.3f}  t2i R@1={rec['t2i_R@1']:.3f}  "
                 f"temp={temp:.4f}  ({time.time() - t0:.0f}s)")
    train_time = time.time() - t0

    # ── Save & final evaluation ──────────────────────────────────────────────
    torch.save({"model": model.state_dict(), "vocab": VOCAB, "max_len": MAX_LEN,
                "embed_dim": args.embed_dim, "seed": args.seed},
               os.path.join(out_dir, "model.pt"))
    plot_curves(losses, val_r1, os.path.join(out_dir, "training_curves.png"))

    img_emb, txt_emb = embed(model, X_te, C_te, device)
    rec = retrieval_recall(img_emb, txt_emb, caps_te, seed=args.seed)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"seed": args.seed, "train_time_s": train_time, "params": n_params, **rec}, f, indent=2)

    log.info("=" * 70)
    log.info(f"Training time : {train_time:.1f}s on {device}")
    log.info("Retrieval on familiar test images (gallery of 100, averaged over 20 galleries):")
    log.info(f"  image->text  R@1 {rec['i2t_R@1']:.3f}   R@5 {rec['i2t_R@5']:.3f}")
    log.info(f"  text->image  R@1 {rec['t2i_R@1']:.3f}   R@5 {rec['t2i_R@5']:.3f}")
    log.info(f"Saved model, split, plots and results to {out_dir}/")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
