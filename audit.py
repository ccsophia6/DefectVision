"""Fixed-seed CPU verification, nearest neighbors and mild blur stress test."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from app import predict
from models import LABELS, build
from train import transform

torch.set_num_threads(4)
root = Path("data/split")
out = Path("results/audit")
out.mkdir(exist_ok=True)
test = sorted((root / "test").glob("*/*.png"))
dev = sorted((root / "train").glob("*/*.png")) + sorted((root / "val").glob("*/*.png"))


def vectors(paths):
    x = np.stack(
        [
            np.asarray(Image.open(p).resize((32, 32), Image.Resampling.BOX), np.float32)
            for p in paths
        ]
    )
    x -= x.mean((1, 2), keepdims=True)
    return x / np.linalg.norm(x.reshape(len(x), -1), axis=1)[:, None, None]


a, b = vectors(test), vectors(dev)
corr = np.maximum.reduce(
    [
        v.reshape(len(a), -1) @ b.reshape(len(b), -1).T
        for v in (a, a[:, ::-1], a[:, :, ::-1], a[:, ::-1, ::-1])
    ]
)
with (out / "neighbors.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["test", "dev", "correlation"])
    for i in np.argsort(-corr.max(1)):
        j = corr[i].argmax()
        w.writerow([test[i], dev[j], corr[i, j]])
print(
    "similarity",
    corr.max(),
    np.median(corr.max(1)),
    (corr.max(1) >= 0.95).sum(),
    flush=True,
)
images = [Image.open(p).convert("L") for p in test]
y = np.array([LABELS.index(p.parent.name) for p in test])
preds = {}
for n in ("resnet18", "cbam", "se"):
    d = Path("runs") / (n + "-42")
    ck = torch.load(d / "best.pt", map_location="cpu", weights_only=True)
    net = build(n)
    net.load_state_dict(ck["state"])
    net.eval()
    for radius in [0, 1.5]:
        with torch.no_grad():
            op = transform(224)
            pr = []
            for i in range(0, len(test), 16):
                x = torch.stack(
                    [
                        op(
                            im.filter(ImageFilter.GaussianBlur(radius))
                            if radius
                            else im
                        )
                        for im in images[i : i + 16]
                    ]
                )
                pr.extend(net(x).argmax(1).tolist())
        preds[f"{n}_{radius}"] = np.array(pr)
        cm = np.zeros((6, 6), int)
        np.add.at(cm, (y, pr), 1)
        print(n, radius, cm.trace(), cm.diagonal(), flush=True)
        if radius == 0:
            assert cm.tolist() == json.loads((d / "test.json").read_text())["confusion"]
with (out / "predictions.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["path", "true", *preds])
    for i, p in enumerate(test):
        w.writerow([p, LABELS[y[i]], *[LABELS[v[i]] for v in preds.values()]])
idx = [np.flatnonzero(preds[n + "_0"] != y)[0] for n in ("resnet18", "cbam")]
for j, i in enumerate(idx):
    im = images[i]
    im.save(out / f"case{j}.png")
    print(test[i])
    for n in ("resnet18", "cbam"):
        prob, heat = predict(Path("runs") / (n + "-42"), im)
        print(n, max(prob, key=prob.get), max(prob.values()))
        heat.save(out / f"case{j}-{n}.png")
