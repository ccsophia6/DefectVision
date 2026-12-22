"""Generate report figures and a cross-run metrics table."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import LABELS


def report(out):
    h = np.genfromtxt(out / "history.csv", delimiter=",", names=True, ndmin=1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, key, title in zip(axes, ["loss", "acc"], ["Cross entropy", "Accuracy"]):
        for group in ("train", "val"):
            ax.plot(h["epoch"], h[group + "_" + key], ".-", label=group)
        ax.set(xlabel="Epoch", ylabel=title)
        ax.legend()
    fig.savefig(out / "curves.png", dpi=160)
    plt.close(fig)
    cm = np.array(json.loads((out / "test.json").read_text())["confusion"])
    fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
    ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set(
        xticks=range(6),
        xticklabels=LABELS,
        yticks=range(6),
        yticklabels=LABELS,
        xlabel="Predicted",
        ylabel="True",
        title=out.name,
    )
    for (r, c), n in np.ndenumerate(cm):
        ax.text(
            c,
            r,
            str(n),
            ha="center",
            va="center",
            color="white" if n > cm.max() / 2 else "black",
        )
    fig.savefig(out / "confusion.png", dpi=160)
    plt.close(fig)
    keys = ["accuracy", "precision", "recall", "macro_f1"]
    with (out.parent / "summary.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["experiment", *keys])
        for p in sorted(out.parent.glob("*/test.json")):
            d = json.loads(p.read_text())
            w.writerow([p.parent.name, *[d[k] for k in keys]])
