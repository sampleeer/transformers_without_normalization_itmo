"""Сводные метрики, примеры применения, проверка обученных моделей и рисунки."""
import argparse
import csv
import json
import os
import time
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/dyt-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.benchmark import Timer
from torch.utils.data import DataLoader, TensorDataset
from src.data import load_data
from src.model import TinyViT
from train import evaluate

ROOT = Path(__file__).resolve().parent
COLORS = {"ln": "#335C99", "own": "#DF6A32", "official": "#18927C", "none": "#9C708F"}
LABELS = {"ln": "LayerNorm", "own": "DyT (own)", "official": "DyT (official)", "none": "No norm"}


def load_model(variant, seed, out):
    ckpt = torch.load(out / "checkpoints" / f"{variant}_seed{seed}.pt", map_location="cpu", weights_only=False)
    model = TinyViT(variant)
    model.load_state_dict(ckpt["model"])
    return model.eval()


@torch.inference_mode()
def logits(model, x):
    return torch.cat([model(b) for b in x.split(256)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/main")
    args = p.parse_args()
    torch.set_num_threads(2)
    out = ROOT / args.out
    (ROOT / ".build").mkdir(exist_ok=True)
    fig = ROOT / "figures"
    for group in ("training", "predictions", "robustness"):
        (fig / group).mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((out / "metrics.csv").open()))
    variants = [v for v in ["ln", "official", "own", "none"] if any(r["variant"] == v for r in rows)]
    seeds = sorted(set(int(r["seed"]) for r in rows))
    summary = {}
    for v in variants:
        rs = [r for r in rows if r["variant"] == v]
        acc = [100 * float(r["test_accuracy"]) for r in rs]
        summary[v] = {"n_seeds": len(rs), "test_accuracy_mean_pct": np.mean(acc),
                      "test_accuracy_std_pct": np.std(acc, ddof=1),
                      "mean_train_seconds": np.mean([float(r["train_seconds"]) for r in rs]),
                      "parameters": int(rs[0]["parameters"]), "accuracy_per_seed_pct": acc}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "savefig.bbox": "tight"})
    histories = {v: [json.loads((out / f"{v}_seed{s}_history.json").read_text()) for s in seeds] for v in variants}
    f, ax = plt.subplots(1, 2, figsize=(11, 4))
    for v in ["ln", "own", "none"]:
        for i, key in enumerate(["train_loss", "val_accuracy"]):
            a = np.array([[e[key] for e in h] for h in histories[v]])
            if key.endswith("accuracy"):
                a = a * 100
            epochs = np.arange(1, a.shape[1] + 1)
            ax[i].plot(epochs, a.mean(0), color=COLORS[v], label=LABELS[v], lw=2)
            ax[i].fill_between(epochs, a.mean(0) - a.std(0, ddof=1), a.mean(0) + a.std(0, ddof=1), color=COLORS[v], alpha=.13)
    ax[0].set(xlabel="Epoch", ylabel="Train cross-entropy")
    ax[1].set(xlabel="Epoch", ylabel="Validation accuracy, %")
    for a in ax:
        a.legend(frameon=False)
        a.grid(alpha=.15)
    f.tight_layout()
    f.savefig(fig / "training" / "learning_curves.png", dpi=180)
    plt.close(f)
    f, ax = plt.subplots(figsize=(8, 4))
    means = [summary[v]["test_accuracy_mean_pct"] for v in variants]
    std = [summary[v]["test_accuracy_std_pct"] for v in variants]
    ax.bar(range(len(variants)), means, yerr=std, capsize=5, color=[COLORS[v] for v in variants], width=.6)
    ax.set_xticks(range(len(variants)), [LABELS[v] for v in variants])
    ax.set(ylabel="Test accuracy, %", ylim=(min(means) - 4, 100))
    for i, m in enumerate(means):
        ax.text(i, m + std[i] + .3, f"{m:.2f} ± {std[i]:.2f}", ha="center", fontsize=10)
    f.tight_layout()
    f.savefig(fig / "training" / "test_accuracy.png", dpi=180)
    plt.close(f)
    parts, manifest = load_data()
    x, y = parts["test"]
    sample = x[:1000]
    verification = []
    allpred = {}
    for seed in seeds:
        own = load_model("own", seed, out)
        official = load_model("official", seed, out)
        a, b = logits(own, sample), logits(official, sample)
        verification.append({"seed": seed, "n_test_samples": 1000,
                             "max_logit_abs_difference": (a - b).abs().max().item(),
                             "prediction_agreement": (a.argmax(1) == b.argmax(1)).float().mean().item()})
    (out / "trained_equivalence.json").write_text(json.dumps(verification, indent=2))
    # Фиксированный демонстрационный seed, без выбора по test accuracy.
    model = load_model("own", seeds[0], out)
    l = logits(model, x)
    probs = l.softmax(1)
    pred = probs.argmax(1)
    np.savez_compressed(out / "predictions_own_seed11.npz", labels=y.numpy(), predictions=pred.numpy(), probabilities=probs.numpy())
    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y.numpy(), pred.numpy()), 1)
    np.savetxt(out / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    f, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() / 2 else "#18314D")
    ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit", ylabel="True digit")
    f.colorbar(im, ax=ax, shrink=.8)
    f.tight_layout()
    f.savefig(fig / "predictions" / "confusion_matrix.png", dpi=170)
    plt.close(f)
    # По одному правильно распознанному примеру каждого класса, затем первые ошибки.
    selected = [int(torch.where((y == k) & (pred == y))[0][0]) for k in range(10)]
    errors = torch.where(pred != y)[0][:5].tolist()
    selected += errors
    f, axes = plt.subplots(3, 5, figsize=(9, 5.6))
    examples = []
    for ax, idx in zip(axes.flat, selected):
        image = (x[idx, 0] * manifest["train_std"] + manifest["train_mean"]).numpy()
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"true {y[idx].item()} / pred {pred[idx].item()}\np={probs[idx, pred[idx]].item():.2f}",
                     fontsize=10, color="#123C37" if pred[idx] == y[idx] else "#B33E2A")
        ax.axis("off")
        examples.append({"test_index": idx, "true": y[idx].item(), "prediction": pred[idx].item(),
                         "softmax_score": probs[idx, pred[idx]].item(), "correct": bool(pred[idx] == y[idx])})
    f.tight_layout()
    f.savefig(fig / "predictions" / "prediction_examples.png", dpi=180)
    plt.close(f)
    (out / "examples.json").write_text(json.dumps(examples, indent=2))
    # Дополнительный пример использования. Шум добавляется в исходном масштабе [0,1].
    # Один и тот же шум для всех моделей и seed, параметры после обучения не меняются.
    raw = sample * manifest["train_std"] + manifest["train_mean"]
    noise = torch.randn(raw.shape, generator=torch.Generator().manual_seed(1234))
    robustness = []
    for v in ["ln", "own", "none"]:
        for seed in seeds:
            m = load_model(v, seed, out)
            for sigma in [0., .1, .2, .4, .6]:
                noisy = ((raw + sigma * noise).clamp(0, 1) - manifest["train_mean"]) / manifest["train_std"]
                acc = (logits(m, noisy).argmax(1) == y[:1000]).float().mean().item()
                robustness.append({"variant": v, "seed": seed, "sigma": sigma, "accuracy": acc, "n": 1000})
    (out / "robustness.json").write_text(json.dumps(robustness, indent=2))
    f, ax = plt.subplots(figsize=(8, 4))
    for v in ["ln", "own", "none"]:
        sigmas = [0., .1, .2, .4, .6]
        a = np.array([[r["accuracy"] * 100 for r in robustness if r["variant"] == v and r["sigma"] == sigma] for sigma in sigmas])
        ax.errorbar(sigmas, a.mean(1), yerr=a.std(1, ddof=1), marker="o", capsize=3, label=LABELS[v], color=COLORS[v])
    ax.set(xlabel="Gaussian noise standard deviation in [0,1] pixel scale", ylabel="Accuracy, % (1,000 test images)")
    ax.legend(frameon=False)
    ax.grid(alpha=.15)
    f.tight_layout()
    f.savefig(fig / "robustness" / "noise_robustness.png", dpi=180)
    plt.close(f)
    f, ax = plt.subplots(figsize=(8, 4))
    for name in histories["own"][0][0]["alpha"]:
        a = np.array([[e["alpha"][name] for e in h] for h in histories["own"]])
        ax.plot(np.arange(1, a.shape[1]+1), a.mean(0), label=name, lw=2)
    ax.axhline(.5, color="gray", ls="--", lw=1, label="initial alpha")
    ax.set(xlabel="Epoch", ylabel="Learned alpha (mean across 3 seeds)")
    ax.legend(frameon=False, fontsize=9, ncol=2)
    f.tight_layout()
    f.savefig(fig / "training" / "alpha_evolution.png", dpi=180)
    plt.close(f)
    # Только локальный CPU eager inference, без torch.compile и GPU.
    # Измеряется отдельный слой, а не полная сеть.
    from src.dyt import DyT
    timing = []
    for shape in [(64, 17, 48), (8, 128, 768)]:
        t = torch.randn(shape)
        for name, layer in [("ln", torch.nn.LayerNorm(shape[-1])), ("own", DyT(shape[-1]))]:
            layer.eval()
            with torch.inference_mode():
                measured = Timer("layer(t)", globals={"layer": layer, "t": t}, num_threads=2).blocked_autorange(min_run_time=.5)
            timing.append({"variant": name, "shape": list(shape), "median_us": measured.median * 1e6,
                           "iqr_us": measured.iqr * 1e6, "threads": 2, "mode": "CPU float32 eager inference"})
    (out / "layer_benchmark.json").write_text(json.dumps(timing, indent=2))
    payload = {"summary": summary, "equivalence": verification, "robustness": robustness, "timing": timing,
               "histories": histories, "examples": examples}
    (ROOT / ".build" / "presentation_data.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(summary, indent=2))
    print("Figures and application examples saved.")


if __name__ == "__main__":
    main()
