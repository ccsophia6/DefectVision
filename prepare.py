"""Download a pinned mirror and create deterministic class folders."""

import hashlib
import io
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from PIL import Image

LABELS = ("Cr", "In", "Pa", "PS", "RS", "Sc")
ROOT = Path("data")
URL = "https://huggingface.co/datasets/newguyme/neu_cls/resolve/a0501f53d4b51d3a85f3a624a5391f439121c1fa/data/"


CHECKSUM = {
    "test": "682303727c84fba41db6edac5773e3ed0e9efe1bb268b72d2a4c7af98559548d",
    "train": "b564124870f8818172ccd2c20bd0d2e48564204cb8162aac4e86dfdd4137ae71",
}


def load(split, count):
    path = ROOT / f"{split}.parquet"
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fL",
                "--retry",
                "3",
                URL + split + "-00000-of-00001.parquet",
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUM[split]:
        raise ValueError(f"Checksum failure: {path}")
    groups = [[] for _ in LABELS]
    for row in pq.read_table(path).to_pylist():
        img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("L")
        if img.size != (200, 200):
            raise ValueError(img.size)
        groups[row["label"]].append(img)
    if any(len(g) != count for g in groups):
        raise ValueError([len(g) for g in groups])
    return groups


def prepare():
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "split").exists():
        print("Reusing data/split")
        return
    rng = random.Random(42)
    seen = {}
    with TemporaryDirectory(dir=ROOT) as tmp:
        for source, n in [("test", 60), ("train", 240)]:
            for label, images in zip(LABELS, load(source, n)):
                rng.shuffle(images)
                kept = 0
                for img in images:
                    key = hashlib.sha256(img.tobytes()).hexdigest()
                    if key in seen:
                        if seen[key] != label:
                            raise ValueError("Conflicting labels for duplicate")
                        continue
                    seen[key] = label
                    split = "val" if source == "train" and kept < 30 else source
                    folder = Path(tmp) / "split" / split / label
                    folder.mkdir(parents=True, exist_ok=True)
                    img.save(folder / f"{key}.png")
                    kept += 1
                print(source, label, kept, "unique")
        (Path(tmp) / "split").rename(ROOT / "split")


if __name__ == "__main__":
    prepare()
