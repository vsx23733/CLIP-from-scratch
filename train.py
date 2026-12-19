"""
Train the mini-CLIP (models.py) on the shapes dataset produced by make_data.py.

Expected layout (created by make_data.py):
    clip_dataset/images/image_0.png ...
    clip_dataset/metadata_hard_negatives.json
        {filename: {caption, wrong_caption, shape_1, shape_2, color_1, color_2, relationship}}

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

from constants import *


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
    """Load images and tokenized true/wrong caption pairs for the selected entries."""
    X = np.stack([load_image(os.path.join(root, "images", fn)) for fn, _ in entries])
    X = torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()          # uint8, saves RAM
    C = torch.stack([tokenize(m["caption"]) for _, m in entries])
    D = torch.stack([tokenize(m["wrong_caption"]) for _, m in entries])
    caps = [m["caption"] for _, m in entries]
    wrong_caps = [m["wrong_caption"] for _, m in entries]
    return X, C, D, caps, wrong_caps


def to_float(x_uint8: torch.Tensor) -> torch.Tensor:
    return x_uint8.float().div_(255.0)


# ── loss & metrics ───────────────────────────────────────────────────────────
def info_nce_loss(logits: torch.Tensor) -> torch.Tensor:
    """Symmetric contrastive loss: image->text and text->image cross-entropy."""
    targets = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


def paired_caption_loss(
    positive_logits: torch.Tensor, negative_logits: torch.Tensor
) -> torch.Tensor:
    """Classify each image's true caption above its paired hard-negative caption."""
    pair_logits = torch.stack(
        (positive_logits.diagonal(), negative_logits.diagonal()), dim=1
    )
    targets = torch.zeros(pair_logits.size(0), dtype=torch.long, device=pair_logits.device)
    return F.cross_entropy(pair_logits, targets)


@torch.no_grad()
def evaluate_loss(model, X, C, D, device, batch=128):
    """Evaluate the training objective on a held-out split without gradients."""
    if X.size(0) == 0:
        raise ValueError("Cannot evaluate loss on an empty dataset.")

    model.eval()
    total_loss = 0.0
    for i in range(0, X.size(0), batch):
        xb = to_float(X[i:i + batch]).to(device)
        cb = C[i:i + batch].to(device)
        db = D[i:i + batch].to(device)
        positive_logits, img_emb, _ = model(xb, cb)
        wrong_txt_emb = model.encode_text(db)
        scale = model.logit_scale.clamp(0, np.log(100.0)).exp()
        negative_logits = scale * img_emb @ wrong_txt_emb.T
        loss = info_nce_loss(positive_logits) + paired_caption_loss(
            positive_logits, negative_logits
        )
        total_loss += loss.item() * xb.size(0)
    return total_loss / X.size(0)


@torch.no_grad()
def embed(model, X, C, D, device, batch=512):
    model.eval()
    img, txt, wrong_txt = [], [], []
    for i in range(0, X.size(0), batch):
        img.append(model.encode_image(to_float(X[i:i + batch]).to(device)).cpu())
        txt.append(model.encode_text(C[i:i + batch].to(device)).cpu())
        wrong_txt.append(model.encode_text(D[i:i + batch].to(device)).cpu())
    return torch.cat(img), torch.cat(txt), torch.cat(wrong_txt)


def hard_negative_accuracy(img_emb, true_txt_emb, wrong_txt_emb):
    """Fraction of image-caption pairs where the true caption scores higher."""
    true_scores = (img_emb * true_txt_emb).sum(dim=1)
    wrong_scores = (img_emb * wrong_txt_emb).sum(dim=1)
    margins = true_scores - wrong_scores
    ties = margins.abs() <= 1e-6
    correct = (margins > 1e-6).float() + 0.5 * ties.float()
    return float(correct.mean().item())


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


def plot_curves(losses, val_losses, r1s, filename):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    epochs = range(1, len(losses) + 1)
    axes[0].plot(epochs, losses, linewidth=2, label="Training")
    axes[0].plot(epochs, val_losses, linewidth=2, label="Validation")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Contrastive + hard-negative loss")
    axes[0].set_title("Training and validation loss")
    axes[0].legend()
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
    p.add_argument("--metadata", default="metadata_hard_negatives.json",
                   help="metadata file containing true and wrong captions")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-images", type=int, default=20000,
                   help="how many images of the dataset to use (keeps RAM/CPU time reasonable)")
    p.add_argument("--n-test", type=int, default=2000, help="held-out images with familiar combinations")
    p.add_argument("--epochs", type=int, default=8)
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
    meta_path = os.path.join(args.data, args.metadata)
    if not os.path.exists(meta_path):
        sys.exit(f"{meta_path} not found: generate it with `alter_dataset()` in make_data.py.")
    with open(meta_path) as f:
        metadata = json.load(f)

    missing_wrong_captions = [
        filename for filename, meta in metadata.items()
        if not isinstance(meta.get("caption"), str)
        or not isinstance(meta.get("wrong_caption"), str)
    ]
    if missing_wrong_captions:
        sys.exit(
            f"{meta_path} must contain string caption and wrong_caption fields "
            f"(invalid entry: {missing_wrong_captions[0]})."
        )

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
    X_tr, C_tr, D_tr, caps_tr, _ = load_split(args.data, train)
    X_te, C_te, D_te, caps_te, _ = load_split(args.data, test)
    log.info(f"Loaded images in {time.time() - t_load:.1f}s  (image tensor {tuple(X_tr.shape[1:])})")
    plot_samples(X_tr, caps_tr, os.path.join(out_dir, "samples.png"))

    # ── Model ────────────────────────────────────────────────────────────────
    model = CLIP(vocab_size=VOCAB_SIZE, max_len=MAX_LEN, embed_dim=args.embed_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"Model parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # ── Training ─────────────────────────────────────────────────────────────
    losses, val_losses, val_r1 = [], [], []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(X_tr.size(0))
        epoch_loss = 0.0
        for i in range(0, X_tr.size(0), args.batch):
            idx = perm[i:i + args.batch]
            xb = to_float(X_tr[idx]).to(device)
            cb = C_tr[idx].to(device)
            db = D_tr[idx].to(device)
            logits, img_emb, _ = model(xb, cb)
            wrong_txt_emb = model.encode_text(db)
            scale = model.logit_scale.clamp(0, np.log(100.0)).exp()
            wrong_logits = scale * img_emb @ wrong_txt_emb.T
            loss = info_nce_loss(logits) + paired_caption_loss(logits, wrong_logits)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += loss.item() * idx.numel()
        sched.step()

        validation_loss = evaluate_loss(
            model, X_te, C_te, D_te, device, batch=args.batch
        )
        img_emb, txt_emb, wrong_txt_emb = embed(model, X_te, C_te, D_te, device)
        rec = retrieval_recall(img_emb, txt_emb, caps_te, seed=args.seed)
        hard_neg_acc = hard_negative_accuracy(img_emb, txt_emb, wrong_txt_emb)
        losses.append(epoch_loss / X_tr.size(0))
        val_losses.append(validation_loss)
        val_r1.append(rec["i2t_R@1"])
        temp = 1.0 / model.logit_scale.clamp(0, np.log(100.0)).exp().item()
        log.info(f"Epoch {epoch:2d}/{args.epochs}  train_loss={losses[-1]:.4f}  "
                 f"val_loss={val_losses[-1]:.4f}  "
                 f"i2t R@1={rec['i2t_R@1']:.3f}  t2i R@1={rec['t2i_R@1']:.3f}  "
                 f"hard-negative accuracy={hard_neg_acc:.3f}  "
                 f"temp={temp:.4f}  ({time.time() - t0:.0f}s)")
    train_time = time.time() - t0

    # ── Save & final evaluation ──────────────────────────────────────────────
    torch.save({"model": model.state_dict(), "vocab": VOCAB, "max_len": MAX_LEN,
                "embed_dim": args.embed_dim, "seed": args.seed},
               os.path.join(out_dir, "model.pt"))
    plot_curves(losses, val_losses, val_r1, os.path.join(out_dir, "training_curves.png"))

    img_emb, txt_emb, wrong_txt_emb = embed(model, X_te, C_te, D_te, device)
    rec = retrieval_recall(img_emb, txt_emb, caps_te, seed=args.seed)
    rec["hard_negative_accuracy"] = hard_negative_accuracy(
        img_emb, txt_emb, wrong_txt_emb
    )
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({
            "seed": args.seed,
            "train_time_s": train_time,
            "params": n_params,
            "train_loss_curve": losses,
            "validation_loss_curve": val_losses,
            **rec,
        }, f, indent=2)

    log.info("=" * 70)
    log.info(f"Training time : {train_time:.1f}s on {device}")
    log.info(f"Final validation loss: {val_losses[-1]:.4f}")
    log.info("Retrieval on familiar test images (gallery of 100, averaged over 20 galleries):")
    log.info(f"  image->text  R@1 {rec['i2t_R@1']:.3f}   R@5 {rec['i2t_R@5']:.3f}")
    log.info(f"  text->image  R@1 {rec['t2i_R@1']:.3f}   R@5 {rec['t2i_R@5']:.3f}")
    log.info(f"Saved model, split, plots and results to {out_dir}/")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
