# CLIP from scratch

A small CLIP-style model trained from scratch on synthetic images. It learns to match pictures of two coloured shapes with captions such as `a red circle left of a blue square`. The repo has everything needed to generate the data, train the model, run the evaluation tests and search images with a text prompt.

Built for the *Future of AI (PGE5)* graded lab. No pretrained weights are used.

## What is in the repo

| File | Role |
| --- | --- |
| `make_data.py` | Generates the 64 × 64 images, their captions and one wrong caption per image (hard negatives) |
| `constants.py` | Vocabulary, caption length, held-out colour–shape pairs, device selection |
| `models.py` | Image encoder (small CNN), order-preserving text encoder, CLIP wrapper with learnable temperature |
| `train.py` | Trains with symmetric contrastive loss plus a paired hard-negative loss, then reports retrieval |
| `tests.py` | Builds and runs the three probe tests: colour swap, object/order swap, unseen combinations |
| `inference.py` | Text-to-image search: ranks dataset images against a caption |
| `runs_ordered/seed_3`, `runs_ordered/seed_4` | Trained checkpoints, logs, curves and results of the final model |
| `runs/seed_0` to `seed_2` | Earlier baseline with a mean-pooled text encoder (see the note at the end) |

## 1. Setup

Python 3.10 or newer. Training runs on CPU; CUDA or Apple MPS is used automatically when available.

```bash
git clone https://github.com/vsx23733/CLIP-from-scratch.git
cd CLIP-from-scratch
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Generate the dataset

The dataset is not stored in the repo (`clip_dataset/` is git-ignored). Generate it once:

```bash
python -c "from make_data import generate_dataset, alter_dataset; generate_dataset(n=20000); alter_dataset()"
```

This writes `clip_dataset/images/`, `clip_dataset/metadata.json` and `clip_dataset/metadata_hard_negatives.json`.

- Training uses the first 20,000 images, so `n=20000` is enough and gives exactly the same images as the original run (the generator is seeded with 0).
- The original project generated `n=100000`; use that if you want the full set. It takes longer and needs more disk space.
- Running `python make_data.py` alone only rebuilds the hard-negative file, because `generate_dataset()` is commented out in its `__main__` block.

Each image holds two shapes (circle, square, triangle) in four colours (red, green, blue, yellow), with one placed `left`, `right`, `up` or `down` of the other. Images containing a **green circle** or a **yellow triangle** are held out of training (`HELD_OUT` in `constants.py`).

## 3. Train

```bash
python train.py --seed 4 --out runs_ordered
```

Outputs go to `runs_ordered/seed_4/`: `model.pt`, `train.log`, `results.json`, `split.json`, `training_curves.png` and `samples.png`.

| Option | Default | Meaning |
| --- | --- | --- |
| `--seed` | 42 | Random seed (the report uses 3 and 4) |
| `--out` | `runs` | Output folder; a `seed_<n>` subfolder is created |
| `--epochs` | 8 | Training epochs |
| `--batch` | 128 | Batch size |
| `--lr` | 5e-4 | AdamW learning rate |
| `--max-images` | 20000 | Images taken from the metadata file |
| `--n-test` | 2000 | Familiar held-out images used for validation |
| `--embed-dim` | 64 | Shared embedding size |
| `--data`, `--metadata` | `clip_dataset`, `metadata_hard_negatives.json` | Dataset location |

Seed 4 trained in about 11 minutes on a laptop CPU.

## 4. Run the tests

```bash
python tests.py --model runs_ordered/seed_4/model.pt
```

The script regenerates three 500-example test sets in `clip_dataset/test1_dataset` to `test3_dataset` (seeded with `--seed`, default 0), then prints JSON results:

- `color_swap`: does the image score its true caption above one where the two shapes exchange colours?
- `relation_swap`: same, with the two objects trading places and the direction word kept.
- `unseen_combinations`: Recall@1 and Recall@5, both directions, on images containing a held-out pair.

Always pass `--model`: the default path points to an old baseline checkpoint that the current code refuses to load.

## 5. Search images with a caption (inference)

```bash
python inference.py --query "a red circle left of a blue square" --top-k 5
```

Example output format:

```
Prompt: a red circle left of a blue square
1. image_1234.png  cosine_similarity=0.9812  caption=a red circle left of a blue square
...
```

- The prompt must follow the training template: `a <colour> <shape> <left|right|up|down> of a <colour> <shape>`. Other words (for example `below`) are rejected.
- The model **retrieves** existing images from `clip_dataset/`; it does not generate new ones.
- Options: `--model` (default `runs_ordered/seed_4/model.pt`), `--max-images` (images searched, default 20000), `--top-k`, `--data`, `--metadata`.
- Scores are cosine similarities, not probabilities.

## Results (summary)

| Metric | Baseline, mean-pooled text (seeds 0–2) | Final model (seeds 3–4) |
| --- | --- | --- |
| Familiar image → text R@1 | 86.2 ± 0.7 % | 100 % |
| Colour swap accuracy | 50.0 % (all ties) | 100 % |
| Object/order swap accuracy | 50.0 % (all ties) | 100 % |
| Unseen combos image → text R@1 | 54.1 ± 1.6 % | 100 % |

The baseline averages its word vectors, so swapped captions get identical embeddings. The final model keeps each word in its position and adds hard negatives. Full analysis is in the project report.

## Note on the baseline checkpoints

`runs/seed_0` to `seed_2` were trained with an earlier text encoder that mean-pools token embeddings. The current `models.py` cannot load them. To rerun the baseline, check out commit `4aa7a09`, whose `models.py` contains that encoder.
