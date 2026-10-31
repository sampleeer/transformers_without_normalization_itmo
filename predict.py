"""Пример использования сохранённой модели без повторного обучения."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from src.data import load_data
from src.model import TinyViT

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="results/main/checkpoints/own_seed11.pt")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--test-index", type=int, default=None)
    group.add_argument("--image", type=Path, help="Изображение цифры, светлый штрих на тёмном фоне")
    p.add_argument("--invert", action="store_true", help="Инвертировать белый фон пользовательской картинки")
    args = p.parse_args()
    torch.set_num_threads(2)
    ckpt = torch.load(ROOT / args.checkpoint, map_location="cpu", weights_only=False)
    model = TinyViT(ckpt["variant"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    if args.image:
        a = np.asarray(Image.open(args.image).convert("L").resize((28, 28)), dtype=np.float32) / 255.
        if args.invert:
            a = 1 - a
        m = ckpt["manifest"]
        x = (torch.tensor(a)[None, None] - m["train_mean"]) / m["train_std"]
        expected = None
    else:
        data, _ = load_data(ckpt["manifest"]["n_train"], ckpt["manifest"]["n_val"])
        idx = 0 if args.test_index is None else args.test_index
        x = data["test"][0][idx:idx+1]
        if not len(x):
            raise ValueError("test-index is out of range")
        expected = data["test"][1][idx].item()
    with torch.inference_mode():
        probs = model(x).softmax(1)[0]
    values, classes = probs.topk(3)
    print(json.dumps({"variant": ckpt["variant"], "true_digit": expected,
                      "predicted_digit": classes[0].item(),
                      "top3": [{"digit": c.item(), "softmax_score": round(v.item(), 6)} for c, v in zip(classes, values)],
                      "note": "Softmax scores are not calibrated confidence estimates."}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
