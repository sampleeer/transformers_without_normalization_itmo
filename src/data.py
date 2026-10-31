"""MNIST из IDX gzip; фиксированное разделение без доступа к test при обучении."""
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request
import numpy as np
import torch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]


def ensure_data():
    raw = ROOT / "data" / "MNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if not (raw / name).exists():
            urllib.request.urlretrieve("https://ossci-datasets.s3.amazonaws.com/mnist/" + name,
                                       raw / name)
    return raw


def _read(path, image):
    with gzip.open(path, "rb") as f:
        content = f.read()
    if image:
        return np.frombuffer(content, np.uint8, offset=16).reshape(-1, 28, 28).copy()
    return np.frombuffer(content, np.uint8, offset=8).astype(np.int64)


def load_data(n_train=12000, n_val=2000):
    raw = ensure_data()
    x = _read(raw / FILES[0], True)
    y = _read(raw / FILES[1], False)
    # Сначала выбирается стратифицированный pool, затем он делится на train и val.
    pool, _ = train_test_split(np.arange(len(y)), train_size=n_train + n_val,
                               random_state=2025, stratify=y)
    train_idx, val_idx = train_test_split(pool, train_size=n_train, test_size=n_val,
                                         random_state=2025, stratify=y[pool])
    train_x = torch.tensor(x[train_idx], dtype=torch.float32).unsqueeze(1) / 255.0
    mean = train_x.mean().item()
    std = train_x.std(unbiased=False).item()
    def norm(a):
        return (torch.tensor(a, dtype=torch.float32).unsqueeze(1) / 255.0 - mean) / std
    parts = {
        "train": ((train_x - mean) / std, torch.tensor(y[train_idx])),
        "val": (norm(x[val_idx]), torch.tensor(y[val_idx])),
        "test": (norm(_read(raw / FILES[2], True)), torch.tensor(_read(raw / FILES[3], False))),
    }
    manifest = {
        "dataset": "MNIST", "split_seed": 2025, "n_train": n_train, "n_val": n_val,
        "n_test": len(parts["test"][1]), "train_mean": mean, "train_std": std,
        "train_indices_sha256": hashlib.sha256(train_idx.tobytes()).hexdigest(),
        "val_indices_sha256": hashlib.sha256(val_idx.tobytes()).hexdigest(),
        "raw_sha256": {name: hashlib.sha256((raw / name).read_bytes()).hexdigest() for name in FILES},
    }
    return parts, manifest
