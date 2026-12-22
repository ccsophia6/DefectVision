"""Train on a fixed split and evaluate the best validation checkpoint."""

import argparse
import csv
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms as T

from models import LABELS, NAMES, build


class SteelImages(datasets.ImageFolder):
    """Use dataset IDs even though ASCII order places PS before Pa."""

    def find_classes(self, directory):
        classes, _ = super().find_classes(directory)
        if set(classes) != set(LABELS):
            raise ValueError(classes)
        return list(LABELS), {c: i for i, c in enumerate(LABELS)}


def transform(size, train=False):
    aug = [T.RandomHorizontalFlip(), T.RandomVerticalFlip()] if train else []
    return T.Compose(
        [
            T.Grayscale(3),
            T.Resize((size, size)),
            *aug,
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )


def scores(cm):
    """Use all six classes, assigning zero to undefined metrics."""
    diag = cm.diagonal()
    p = diag / cm.sum(0).clip(1)
    r = diag / cm.sum(1).clip(1)
    f = 2 * p * r / (p + r).clip(1e-12)
    return {
        "accuracy": float(diag.sum() / cm.sum()),
        "precision": float(p.mean()),
        "recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_class": dict(zip(LABELS, np.stack([p, r, f], 1).tolist())),
        "confusion": cm.tolist(),
    }


def epoch(net, loader, device, opt=None):
    net.train(opt is not None)
    cm = np.zeros((6, 6), dtype=int)
    total = 0.0
    with torch.set_grad_enabled(opt is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if opt:
                opt.zero_grad(set_to_none=True)
            logits = net(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            if opt:
                loss.backward()
                opt.step()
            total += loss.item() * len(x)
            np.add.at(cm, (y.cpu().numpy(), logits.argmax(1).cpu().numpy()), 1)
    return total / cm.sum(), scores(cm)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def run(a, name):
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = a.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    out = Path(a.out) / f"{name}-{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    loaders = []
    for split in ("train", "val", "test"):
        ds = SteelImages(
            Path("data/split") / split, transform(a.size, split == "train")
        )
        if tuple(ds.classes) != LABELS:
            raise ValueError(ds.classes)
        if a.quick:
            ds.samples = [next(s for s in ds.samples if s[1] == i) for i in range(6)]
        loaders.append(
            DataLoader(ds, a.batch, shuffle=split == "train", num_workers=a.workers)
        )
    net = build(
        name,
        not (
            a.scratch
            or a.quick
            or a.evaluate
            or (a.resume and (out / "last.pt").exists())
        ),
    ).to(device)
    best_path = out / "best.pt"
    if not a.evaluate:
        cfg = out / "config.json"
        last = out / "last.pt"
        if a.resume and cfg.exists():
            old = json.loads(cfg.read_text())
            for k in ("epochs", "batch", "size", "lr", "quick", "scratch", "workers"):
                if old[k] != getattr(a, k):
                    raise ValueError(f"Resume setting mismatch: {k}")
            if (out / "test.json").exists() and best_path.exists():
                from plots import report

                report(out)
                return
        elif cfg.exists():
            raise FileExistsError(
                f"{out} already exists. Choose another --out or use --evaluate"
            )
        save(
            out / "config.json",
            dict(
                vars(a),
                model=name,
                hardware=torch.cuda.get_device_name()
                if device.startswith("cuda")
                else platform.platform(),
                actual_device=device,
                python=platform.python_version(),
                torch=torch.__version__,
                torchvision=torchvision.__version__,
                cuda=torch.version.cuda,
                parameters=sum(p.numel() for p in net.parameters()),
                counts=[len(l.dataset) for l in loaders],
            ),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
        best = -1
        start_epoch = 1
        history = out / "history.csv"
        if a.resume and last.exists():
            state = torch.load(last, map_location="cpu", weights_only=True)
            net.load_state_dict(state["net"])
            opt.load_state_dict(state["opt"])
            schedule.load_state_dict(state["schedule"])
            torch.set_rng_state(state["rng"])
            if device.startswith("cuda"):
                torch.cuda.set_rng_state(state["cuda_rng"])
            best = state["best"]
            start_epoch = state["epoch"] + 1
            history.write_text(
                "".join(history.read_text().splitlines(True)[:start_epoch])
            )
            del state
        with history.open("a" if start_epoch > 1 else "w") as file:
            log = csv.writer(file)
            if start_epoch == 1:
                log.writerow(
                    [
                        "epoch",
                        "lr",
                        "train_loss",
                        "train_acc",
                        "val_loss",
                        "val_acc",
                        "val_f1",
                        "seconds",
                    ]
                )
            for i in range(start_epoch, a.epochs + 1):
                start = time.monotonic()
                tl, t = epoch(net, loaders[0], device, opt)
                vl, v = epoch(net, loaders[1], device)
                log.writerow(
                    [
                        i,
                        opt.param_groups[0]["lr"],
                        tl,
                        t["accuracy"],
                        vl,
                        v["accuracy"],
                        v["macro_f1"],
                        time.monotonic() - start,
                    ]
                )
                file.flush()
                print(name, i, "validation F1", round(v["macro_f1"], 4), flush=True)
                if v["macro_f1"] > best:
                    best = v["macro_f1"]
                    torch.save(
                        {
                            "model": name,
                            "size": a.size,
                            "labels": LABELS,
                            "epoch": i,
                            "quick": a.quick,
                            "state": net.state_dict(),
                        },
                        best_path,
                    )
                schedule.step()
                # Commit the full training state only at an epoch boundary.
                torch.save(
                    {
                        "net": net.state_dict(),
                        "opt": opt.state_dict(),
                        "schedule": schedule.state_dict(),
                        "best": best,
                        "epoch": i,
                        "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state()
                        if device.startswith("cuda")
                        else None,
                    },
                    out / "last.tmp",
                )
                (out / "last.tmp").replace(last)
    # The held-out split never contributes to checkpoint selection.
    ck = torch.load(best_path, map_location="cpu", weights_only=True)
    if (ck["size"], ck["labels"], ck["quick"], ck["model"]) != (
        a.size,
        LABELS,
        a.quick,
        name,
    ):
        raise ValueError("Checkpoint configuration mismatch")
    net.load_state_dict(ck["state"])
    loss, res = epoch(net, loaders[2], device)
    save(out / "test.json", dict(res, loss=loss, best_epoch=ck["epoch"]))
    from plots import report

    report(out)
    if not a.evaluate:
        (out / "last.pt").unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", choices=NAMES, default=NAMES)
    for key, default in {
        "seed": 42,
        "batch": 32,
        "epochs": 20,
        "size": 224,
        "workers": 0,
        "lr": 0.0003,
        "device": "auto",
        "out": "runs",
    }.items():
        p.add_argument("--" + key, type=type(default), default=default)
    for flag in ("scratch", "quick", "evaluate", "resume"):
        p.add_argument("--" + flag, action="store_true")
    a = p.parse_args()
    if a.quick:
        a.epochs, a.size, a.batch = 1, 64, 6
        if a.out == "runs":
            a.out = "smoke"
    if min(a.epochs, a.batch, a.size, a.lr) <= 0 or a.workers < 0:
        p.error("epochs, batch, size and lr must be positive and workers nonnegative")
    for model in a.models:
        run(a, model)
