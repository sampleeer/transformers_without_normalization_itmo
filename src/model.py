"""Небольшой ViT: 28x28, patch=7, 2 блока, dim=48, heads=3, FFN=96."""
import importlib.util
import sys
from pathlib import Path
import torch
from torch import nn
from .dyt import replace_layer_norm

ROOT = Path(__file__).resolve().parents[1]


def load_official():
    """Импортировать неизменённый файл из зафиксированного checkout авторов."""
    extras = ROOT / ".build" / "extra_packages"
    if extras.exists():
        sys.path.insert(0, str(extras))
    path = ROOT / "third_party" / "DyT" / "dynamic_tanh.py"
    spec = importlib.util.spec_from_file_location("official_dynamic_tanh", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Block(nn.Module):
    def __init__(self, dim=48, heads=3):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class TinyViT(nn.Module):
    def __init__(self, variant="ln", alpha_init=0.5):
        super().__init__()
        self.variant = variant
        self.patch_embed = nn.Conv2d(1, 48, kernel_size=7, stride=7)
        self.cls = nn.Parameter(torch.zeros(1, 1, 48))
        self.position = nn.Parameter(torch.empty(1, 17, 48))
        self.blocks = nn.Sequential(Block(), Block())
        self.final_norm = nn.LayerNorm(48)
        self.head = nn.Linear(48, 10)
        nn.init.trunc_normal_(self.position, std=0.02)
        if variant == "own":
            replace_layer_norm(self, alpha_init)
        elif variant == "official":
            load_official().convert_ln_to_dyt(self)
            for m in self.modules():
                if hasattr(m, "alpha"):
                    m.alpha.data.fill_(alpha_init)
        elif variant == "none":
            def remove(mod):
                for name, child in list(mod.named_children()):
                    if isinstance(child, nn.LayerNorm):
                        setattr(mod, name, nn.Identity())
                    else:
                        remove(child)
            remove(self)
        elif variant != "ln":
            raise ValueError(variant)

    def forward(self, images):
        patches = self.patch_embed(images).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(images.shape[0], -1, -1), patches], dim=1)
        x = self.blocks(x + self.position)
        return self.head(self.final_norm(x)[:, 0])
