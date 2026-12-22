# DefectVision 演示

[视频](DefectVision-demo.mp4) · [字幕](DefectVision-demo.srt) · [实验结果](../results/report.md)

| 时间 | 内容 |
|---|---|
| 00:00 | 六类钢材表面缺陷与分类任务 |
| 00:31 | [夹杂物](../results/audit/case0.png)被 ResNet18 判成划痕，CBAM 识别正确 |
| 01:11 | [斑块](../results/audit/case1.png)被 CBAM 判成裂纹，ResNet18 识别正确 |
| 01:43 | 六种模型的测试结果、训练曲线与混淆矩阵 |
| 02:52 | 高相似度样本筛查与高斯模糊测试 |

## 两个误判案例

两列热力图分别对应各模型得分最高的类别。每张图单独归一化，颜色深浅不能直接跨图比较。

| 真实类别 | ResNet18 | 四阶段 CBAM |
|---|---|---|
| 夹杂物 | ![划痕](../results/audit/case0-resnet18.png) | ![夹杂物](../results/audit/case0-cbam.png) |
| 斑块 | ![斑块](../results/audit/case1-resnet18.png) | ![裂纹](../results/audit/case1-cbam.png) |
