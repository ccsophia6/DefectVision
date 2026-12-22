"""Local Gradio viewer for real experiment outputs."""

import argparse
import json
from pathlib import Path

import torch
from matplotlib import colormaps
from PIL import Image

from models import LABELS, ZH, build
from train import transform


def predict(folder, image):
    """Compute Grad-CAM from the predicted logit at the final convolution stage."""
    ck = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    if ck["labels"] != LABELS:
        raise ValueError("类别顺序不匹配")
    net = build(ck["model"])
    net.load_state_dict(ck["state"])
    net.eval()
    features = []
    layer = net.features if ck["model"] == "mobile" else net.layer4
    hook = layer.register_forward_hook(lambda m, i, o: features.append(o))
    image = image.convert("L").convert("RGB")
    try:
        logits = net(transform(ck["size"])(image)[None])[0]
    finally:
        hook.remove()
    prob = logits.detach().softmax(0)
    grad = torch.autograd.grad(logits.max(), features[0])[0]
    cam = (grad.mean((2, 3), keepdim=True) * features[0]).sum(1).relu().detach()[0]
    cam = torch.nn.functional.interpolate(
        cam[None, None],
        (image.height, image.width),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min()).clamp_min(1e-9)
    rgb = colormaps["inferno"](cam.numpy())[:, :, :3]
    overlay = Image.blend(image, Image.fromarray((rgb * 255).astype("uint8")), 0.48)
    return dict(zip(ZH, prob.tolist())), overlay


def make_ui(root):
    import gradio as gr

    choices = sorted(
        p.parent.name
        for p in root.glob("*/test.json")
        if (p.parent / "best.pt").exists()
    )

    if "resnet18-42" in choices:
        choices.insert(0, choices.pop(choices.index("resnet18-42")))
    defaults = [n for n in ("resnet18-42", "cbam-42") if n in choices] or choices[:1]

    def inspect(image, selected):
        if image is None or not selected or any(n not in choices for n in selected):
            raise gr.Error("请先上传图片并选择已训练的模型")
        rows, heat = [], []
        for name in selected:
            pred, overlay = predict(root / name, image)
            top = max(pred, key=pred.get)
            rows.append([name, top, f"{pred[top]:.1%}"])
            heat.append((overlay, name + " · " + top))
            if len(rows) == 1:
                first = pred
        return first, rows, heat

    def metrics(name):
        if name not in choices:
            return [], None, None
        folder = root / name
        data = json.loads((folder / "test.json").read_text())
        return (
            [
                [
                    round(data[k], 4)
                    for k in ("accuracy", "precision", "recall", "macro_f1")
                ]
            ],
            str(folder / "curves.png"),
            str(folder / "confusion.png"),
        )

    with gr.Blocks(
        title="DefectVision", theme=gr.themes.Soft(primary_hue="teal")
    ) as ui:
        gr.Markdown("# DefectVision　/　钢材表面缺陷识别")
        if any(
            json.loads((root / n / "config.json").read_text())["quick"] for n in choices
        ):
            gr.Markdown("### 流程测试模式 · 结果无科研或实际质检意义")
        if not choices:
            gr.Markdown("尚无训练结果。请先运行训练脚本，再重启页面。")
        with gr.Tab("识别与对比"):
            gr.Markdown(
                "仅区分六类已知缺陷，不判断是否合格。热力图表示模型关注区域，不能作为精确定位。"
            )
            with gr.Row():
                with gr.Column():
                    image = gr.Image(type="pil", label="钢材表面图像", height=280)
                    samples = [
                        str(p)
                        for c in LABELS
                        for p in sorted((Path("data/split/val") / c).glob("*.png"))[:1]
                    ]
                    cases = [Path("results/audit") / f"case{i}.png" for i in (0, 1)]
                    if root == Path("runs") and all(c.is_file() for c in cases):
                        gr.Examples(
                            [str(c) for c in cases],
                            image,
                            label="误判对照 · 左图为夹杂物，右图为斑块",
                        )
                    if samples:
                        gr.Examples(
                            samples,
                            image,
                            label="验证集样本 · 裂纹、夹杂物、斑块、点蚀、氧化铁皮压入、划痕",
                        )
                    models = gr.CheckboxGroup(
                        choices, value=defaults, label="选择一个或多个模型"
                    )
                    go = gr.Button(
                        "开始识别", variant="primary", interactive=bool(choices)
                    )
                with gr.Column():
                    confidence = gr.Label(
                        label="首个模型 · 类别概率", num_top_classes=6
                    )
                    table = gr.Dataframe(
                        headers=["模型", "预测类别", "置信度"], interactive=False
                    )
            gallery = gr.Gallery(label="Grad-CAM", columns=3, height="auto")
            go.click(inspect, [image, models], [confidence, table, gallery])
        with gr.Tab("实验分析"):
            if root == Path("runs") and Path("results/comparison.png").is_file():
                gr.Markdown(
                    "### 六种方案的独立测试结果\n每个点代表一个随机种子。下方可查看本机三个模型的单次训练详情。"
                )
                gr.Image(
                    value="results/comparison.png",
                    label="宏 F1 · 三次独立训练",
                    interactive=False,
                )
            selector = gr.Dropdown(
                choices, value=choices[0] if choices else None, label="实验"
            )
            values = gr.Dataframe(
                headers=["准确率", "宏精确率", "宏召回率", "宏 F1"], interactive=False
            )
            curve = gr.Image(label="训练曲线")
            matrix = gr.Image(label="测试集混淆矩阵")
            selector.change(metrics, selector, [values, curve, matrix])
            ui.load(metrics, selector, [values, curve, matrix])
    return ui


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs"))
    make_ui(p.parse_args().root).launch(server_name="127.0.0.1", share=False)
