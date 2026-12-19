import torch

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


if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")



EMBED_DIM = 64