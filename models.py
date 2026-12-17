import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ImageEncoder(nn.Module):
    def __init__(self, embed_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=3, padding=1), nn.GELU(),
                nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GELU(),
                nn.MaxPool2d(2),
                
                nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GELU(),
                nn.MaxPool2d(2),
                
                nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GELU(),
                nn.MaxPool2d(2),


                nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GELU(),
                nn.Flatten(),
            )
        self.proj = nn.Linear(4096, embed_dim)

    def forward(self, x):
        h = self.conv(x).flatten(1)
        return self.proj(h)

class TextEncoder(nn.Module):
    """Token embed → mean-pool → linear projection."""

    def __init__(self, vocab_size: int, max_len: int, embed_dim: int = 64,
                 hidden: int = 64):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.pos = nn.Embedding(max_len, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.proj = nn.Linear(hidden, embed_dim)

    def forward(self, captions):
        B, T = captions.shape
        pos = torch.arange(T, device=captions.device).unsqueeze(0)
        h = self.tok(captions) + self.pos(pos)
        mask = (captions != 0).float().unsqueeze(-1)
        h = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        h = self.norm(h)
        return self.proj(h)

class CLIP(nn.Module):
    """
    Wraps image encoder, text encoder, and the learnable temperature.

    The temperature is parameterized via a log so it stays positive after
    gradient updates. Clamped to prevent runaway during training.
    """

    def __init__(self, vocab_size, max_len, embed_dim=64):
        super().__init__()
        self.image_encoder = ImageEncoder(embed_dim=embed_dim)
        self.text_encoder = TextEncoder(vocab_size, max_len, embed_dim=embed_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_image(self, images):
        return F.normalize(self.image_encoder(images), dim=-1)

    def encode_text(self, captions):
        return F.normalize(self.text_encoder(captions), dim=-1)

    def forward(self, images, captions):
        img_emb = self.encode_image(images)
        txt_emb = self.encode_text(captions)
        scale = self.logit_scale.clamp(0, math.log(100.0)).exp()
        logits = scale * img_emb @ txt_emb.T
        return logits, img_emb, txt_emb
