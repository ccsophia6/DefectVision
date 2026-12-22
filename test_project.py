import unittest
from pathlib import Path

import numpy as np
import torch

from models import LABELS, NAMES, build
from train import scores


class ProjectTests(unittest.TestCase):
    def test_scores(self):
        self.assertEqual(scores(np.eye(6))["macro_f1"], 1.0)
        self.assertEqual(scores(np.roll(np.eye(6), 1, axis=0))["macro_f1"], 0.0)

    def test_backbones(self):
        x = torch.randn(2, 3, 64, 64)
        for name in NAMES:
            with self.subTest(name=name):
                net = build(name)
                logits = net(x)
                self.assertEqual(tuple(logits.shape), (2, 6))
                logits.sum().backward()
                self.assertTrue(torch.isfinite(logits).all())
                if name.startswith("cbam"):
                    self.assertIsNotNone(net.layer4.attention.spatial.weight.grad)

    def test_split(self):
        seen = set()
        for split in ("train", "val", "test"):
            for label in LABELS:
                files = list((Path("data/split") / split / label).glob("*.png"))
                self.assertTrue(files)
                for f in files:
                    self.assertNotIn(f.stem, seen)
                    seen.add(f.stem)


if __name__ == "__main__":
    unittest.main()
