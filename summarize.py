"""Verify the 18 formal runs and build tables from the original confusion matrices."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("results")
NAMES = {
    "resnet18": "ResNet18",
    "resnet50": "ResNet50",
    "mobile": "MobileNetV3-Large",
    "se": "SE-ResNet18",
    "cbam": "CBAM（四阶段）",
    "cbam4": "CBAM（仅第四阶段）",
}
CLASSES = ["裂纹", "夹杂物", "斑块", "点蚀", "氧化铁皮压入", "划痕"]
SEEDS = [42, 43, 44]
KEYS = ["accuracy", "precision", "recall", "macro_f1"]


def verify(name, seed):
    path = ROOT / "runs" / f"{name}-{seed}"
    cfg = json.loads((path / "config.json").read_text())
    res = json.loads((path / "test.json").read_text())
    with (path / "history.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert cfg["counts"] == [1259, 180, 360] and not cfg["quick"] and not cfg["scratch"]
    assert cfg["model"] == name and cfg["seed"] == seed and cfg["batch"] == 64
    assert [int(r["epoch"]) for r in rows] == list(range(1, 31))
    assert np.isfinite([[float(v) for v in row.values()] for row in rows]).all()
    best = max(rows, key=lambda r: float(r["val_f1"]))
    assert int(best["epoch"]) == res["best_epoch"]
    cm = np.array(res["confusion"])
    assert cm.shape == (6, 6) and (cm.sum(1) == 60).all()
    diag = cm.diagonal()
    prec = diag / cm.sum(0).clip(1)
    recall = diag / 60
    f1 = 2 * diag / (cm.sum(0) + 60)
    scores = np.array([diag.sum() / 360, prec.mean(), recall.mean(), f1.mean()])
    np.testing.assert_allclose(scores, [res[k] for k in KEYS])
    return {
        "scores": 100 * scores,
        "cm": cm,
        "best": res["best_epoch"],
        "errors": 360 - diag.sum(),
        "params": cfg["parameters"],
        "seconds": sum(float(r["seconds"]) for r in rows),
    }


def main():
    data = {n: [verify(n, s) for s in SEEDS] for n in NAMES}
    scores = {n: np.array([x["scores"] for x in xs]) for n, xs in data.items()}
    rank = sorted(NAMES, key=lambda n: -scores[n][:, 3].mean())
    lines = [
        "# DefectVision · NEU-CLS 独立测试结果",
        "",
        "每组训练 30 轮，以验证集宏 F1 最高的首个轮次选取权重。训练集 1,259 张，验证集 180 张，测试集 360 张，每类 60 张。三次训练使用同一划分，随机种子分别为 42、43、44。",
        "",
        "## 三次实验的均值 ± 样本标准差（%）",
        "",
        "| 模型 | 准确率 | 宏精确率 | 宏召回率 | 宏 F1 | 参数量（百万） | 平均训练秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    with (ROOT / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                *[f"{k}_{t}_pct" for k in KEYS for t in ("mean", "sd")],
                "parameters",
                "mean_seconds",
            ]
        )
        for n in rank:
            a = scores[n]
            values = list(zip(a.mean(0), a.std(0, ddof=1)))
            param = data[n][0]["params"]
            sec = np.mean([x["seconds"] for x in data[n]])
            writer.writerow(
                [
                    n,
                    *[round(v, 6) for pair in values for v in pair],
                    param,
                    round(sec, 2),
                ]
            )
            lines.append(
                "| "
                + NAMES[n]
                + " | "
                + " | ".join(f"{m:.2f} ± {s:.2f}" for m, s in values)
                + f" | {param / 1e6:.3f} | {sec:.1f} |"
            )
    lines.extend(
        [
            "",
            "各类别样本数相等，因此宏召回率与准确率相同。耗时仅累计每轮训练和验证，不含保存权重、绘图等开销。",
            "",
            "![三次实验的测试集宏 F1](comparison.png)",
            "",
            "## 注意力模块对照",
            "",
            "相对 ResNet18 的测试集宏 F1 变化，单位为百分点。正值表示分数更高。",
            "",
            "| 方案 | 42 | 43 | 44 | 平均变化 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for n in ["se", "cbam", "cbam4"]:
        d = scores[n][:, 3] - scores["resnet18"][:, 3]
        lines.append(
            "| "
            + NAMES[n]
            + " | "
            + " | ".join(f"{x:+.3f}" for x in [*d, d.mean()])
            + " |"
        )
    lines.extend(
        [
            "",
            "## 逐次核对",
            "",
            "| 模型 | 种子 | 最佳轮次 | 准确率 (%) | 宏 F1 (%) | 错分数 | 最常见错分方向（真实 → 预测） |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for n in rank:
        for seed, x in zip(SEEDS, data[n]):
            cm = x["cm"].copy()
            np.fill_diagonal(cm, 0)
            i, j = np.unravel_index(cm.argmax(), cm.shape)
            desc = f"{CLASSES[i]} → {CLASSES[j]}（{cm[i, j]}）" if cm.max() else "无"
            lines.append(
                f"| [{NAMES[n]}](runs/{n}-{seed}/confusion.png) | {seed} | {x['best']} | {x['scores'][0]:.2f} | {x['scores'][3]:.2f} | {x['errors']} | {desc} |"
            )
    lines.extend(
        [
            "",
            "三次测试使用相同的 360 张图像，不能按 1,080 个独立样本解释。标准差只反映这三个种子在固定划分上的波动。测试集仅含缺陷样本，结果不能用于推断正常钢材的误报率。",
        ]
    )
    notes = ROOT / "findings.md"
    if notes.exists():
        lines.insert(3, notes.read_text())
    (ROOT / "report.md").write_text("\n".join(lines) + "\n")
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    y = np.arange(len(rank))
    for i, s in enumerate(SEEDS):
        ax.scatter(
            [scores[n][i, 3] for n in rank],
            y + (i - 1) * 0.17,
            label=str(s),
            s=48,
            color=["#147a70", "#e08825", "#5756af"][i],
        )
    ax.set_yticks(
        y,
        [
            "CBAM stages 1–4"
            if n == "cbam"
            else "CBAM stage 4"
            if n == "cbam4"
            else NAMES[n]
            for n in rank
        ],
    )
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlabel("Test macro F1 (%)")
    ax.set_title("NEU-CLS   /   Test performance by training seed", loc="left", pad=14)
    ax.legend(title="Seed", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.savefig(ROOT / "comparison.png", dpi=180)
    print("Verified 18 runs and 540 epochs")


if __name__ == "__main__":
    main()
