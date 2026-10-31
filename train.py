"""Воспроизводимый CPU/GPU эксперимент; python train.py --help."""
import argparse
import csv
import json
import math
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from src.data import load_data
from src.model import TinyViT

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    losses, correct, count = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        count += len(y)
    return {"loss": losses / count, "accuracy": correct / count}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=["ln", "official", "own", "none"])
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--train-size", type=int, default=12000)
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results/main")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    parts, manifest = load_data(args.train_size, args.val_size)
    (out / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
    environment = {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "platform": platform.platform(),
                   "device": args.device, "threads": args.threads,
                   "started_utc": datetime.now(timezone.utc).isoformat(),
                   "official_commit": "aab5dde0bc1bdd4410f687dad404c87b31808f90",
                   "args": vars(args)}
    (out / "environment.json").write_text(json.dumps(environment, indent=2))
    for seed in args.seeds:
        for variant in args.variants:
            stem = f"{variant}_seed{seed}"
            if (out / f"{stem}.json").exists() and not args.overwrite:
                print(f"SKIP {stem}: completed", flush=True)
                continue
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            model = TinyViT(variant).to(args.device)
            params = sum(p.numel() for p in model.parameters())
            # Один seed даёт одинаковые начальные веса backbone для всех вариантов.
            generator = torch.Generator().manual_seed(seed)
            loaders = {name: DataLoader(TensorDataset(*tensors), batch_size=args.batch_size,
                                       shuffle=name == "train", num_workers=0,
                                       generator=generator if name == "train" else None)
                       for name, tensors in parts.items()}
            groups = [{"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": 0.05},
                      {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0}]
            optimizer = torch.optim.AdamW(groups, lr=args.lr)
            best_val, best_epoch = -1.0, -1
            history = []
            start = time.perf_counter()
            for epoch in range(1, args.epochs + 1):
                model.train()
                ep_start = time.perf_counter()
                train_loss, correct, n = 0., 0, 0
                factor = 1.0 if epoch == 1 else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / max(1, args.epochs - 1)))
                for g in optimizer.param_groups:
                    g["lr"] = args.lr * factor
                for x, y in loaders["train"]:
                    x, y = x.to(args.device), y.to(args.device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x)
                    loss = nn.functional.cross_entropy(logits, y)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Nonfinite loss: {stem} epoch={epoch}")
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    train_loss += loss.item() * len(y)
                    correct += (logits.argmax(1) == y).sum().item()
                    n += len(y)
                val = evaluate(model, loaders["val"], args.device)
                row = {"epoch": epoch, "train_loss": train_loss / n, "train_accuracy": correct / n,
                       "val_loss": val["loss"], "val_accuracy": val["accuracy"],
                       "lr": args.lr * factor, "epoch_seconds": time.perf_counter() - ep_start,
                       "alpha": {name: m.alpha.item() for name, m in model.named_modules() if hasattr(m, "alpha")}}
                history.append(row)
                if val["accuracy"] > best_val:
                    best_val, best_epoch = val["accuracy"], epoch
                    torch.save({"model": model.state_dict(), "variant": variant, "seed": seed,
                                "epoch": epoch, "manifest": manifest, "config": vars(args)},
                               checkpoints / f"{stem}.pt")
                print(f"{stem} epoch {epoch:02d}/{args.epochs} train={correct/n:.4f} val={val['accuracy']:.4f} loss={train_loss/n:.4f} sec={row['epoch_seconds']:.1f}", flush=True)
                (out / f"{stem}_history.json").write_text(json.dumps(history, indent=2))
            train_seconds = time.perf_counter() - start
            ckpt = torch.load(checkpoints / f"{stem}.pt", map_location=args.device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            test = evaluate(model, loaders["test"], args.device)
            result = {"variant": variant, "seed": seed, "parameters": params,
                      "best_epoch": best_epoch, "best_val_accuracy": best_val,
                      "test_accuracy": test["accuracy"], "test_loss": test["loss"],
                      "train_seconds": train_seconds, "checkpoint": str((checkpoints / f"{stem}.pt").relative_to(ROOT))}
            (out / f"{stem}.json").write_text(json.dumps(result, indent=2))
            print("RESULT " + json.dumps(result), flush=True)
    rows = [json.loads(f.read_text()) for f in sorted(out.glob("*_seed*.json")) if not f.stem.endswith("_history")]
    if rows:
        with (out / "metrics.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
