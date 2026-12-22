# DefectVision

用 PyTorch 在 NEU-CLS 上做钢材表面缺陷分类。输入一张已经截取的缺陷图，模型从裂纹、夹杂物、斑块、点蚀、氧化铁皮压入和划痕中选一类。数据集没有正常钢材样本，模型无法判断钢材是否合格。

[演示视频（3 分 49 秒）](report/DefectVision-demo.mp4) · [技术报告](report/DefectVision.pdf) · [完整实验结果](results/report.md)

## 加上 CBAM 后，哪些图片判对了？

固定随机种子为 42 时，ResNet18 和加入 CBAM 的 ResNet18 都答对了 360 张测试图中的 359 张。两者错在不同的图片上。

| 测试图 | 真实类别 | ResNet18 | ResNet18 + CBAM |
|:---:|:---|:---|:---|
| <img src="results/audit/case0.png" width="100" alt="夹杂物样本"> | 夹杂物 | 划痕（49.4%） | **夹杂物（99.0%）** |
| <img src="results/audit/case1.png" width="100" alt="斑块样本"> | 斑块 | **斑块（99.9%）** | 裂纹（78.2%） |

括号里是模型给预测类别的概率。第二张图上，CBAM 把斑块判成了裂纹，给出的概率仍有 78.2%。

分别用三个随机种子训练，ResNet18 和四阶段 CBAM 的平均准确率分别为 99.91% 和 99.81%，三次合计只差一次错分。更影响结果的是图像清晰度。给同一批测试图加上半径 1.5 像素的高斯模糊后，种子 42 的 ResNet18 只答对了 178 张。[逐图预测记录](results/audit/predictions.csv)

## 本地运行

需要 Python 3.11 和 `curl`。在项目根目录执行以下命令，首次运行会下载[东北大学钢材缺陷数据集](https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm)的 [NEU-CLS 镜像](https://huggingface.co/datasets/newguyme/neu_cls)。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
```

仓库提供训练记录和图表，模型权重需要在本地生成。要重跑上面两组对照，执行：

```bash
python train.py --models resnet18 cbam --seed 42 --epochs 30 --batch 64 --resume
python app.py
```

训练默认加载 ImageNet 预训练权重。打开终端打印的本地地址，选择样本或上传图片，即可对比预测结果和 Grad-CAM 热力图。热力图显示模型对预测类别响应较强的区域，不能用来测量缺陷边界。

只想检查环境和界面时，可以先运行 `bash check.sh`，再运行 `python app.py --root smoke`。这条路径每类只取一张训练图，随机初始化后训练一轮。

## 复现实验

`prepare.py` 保留镜像中的 360 张测试图。训练部分有两张斑块图像的像素完全一致，去掉其中一张后，每类抽取 30 张用于验证，剩下 1,259 张用于训练。三次实验共用这一划分。

在装有 CUDA 版 PyTorch 和 `flock` 的 Linux 环境中，运行 `bash train_server.sh` 可依次训练六种模型，随机种子为 42、43、44。脚本每组训练 30 轮，批量大小为 64。直接执行 `python train.py` 的默认值为 20 轮和 32。

| `--models` | 网络结构 |
|---|---|
| `resnet18`、`resnet50`、`mobile` | ResNet18、ResNet50、MobileNetV3-Large |
| `se`、`cbam` | 在 ResNet18 四个残差阶段的末尾分别加入 SE 或 CBAM |
| `cbam4` | 仅在第四阶段末尾加入 CBAM |

每组保留验证集宏 F1 最高的权重，测试结果写入 `runs/<模型>-<种子>/test.json`。中断后按原参数加 `--resume` 继续。更换实验配置时可用 `--out` 指定新目录，启动网页时用 `--root` 指向同一目录。

- [训练配置](results/runs/resnet18-42/config.json)记录了原实验的环境和参数。服务器使用 PyTorch 2.6.0 和 torchvision 0.21.0，仓库的本地依赖版本分别为 2.7.1 和 0.22.1。
- `python summarize.py` 从仓库已有的 [18 组实验记录](results/runs)生成汇总表，不需要模型权重。新训练的结果单独保存在 `runs/`。
- `python audit.py` 使用 `runs/` 中种子 42 的 `resnet18`、`cbam`、`se` 权重，复查混淆矩阵并运行相似性筛查和模糊测试。

## 参考文献

[ResNet](https://arxiv.org/abs/1512.03385) · [MobileNetV3](https://arxiv.org/abs/1905.02244) · [SE](https://arxiv.org/abs/1709.01507) · [CBAM](https://arxiv.org/abs/1807.06521) · [Grad-CAM](https://arxiv.org/abs/1610.02391)
