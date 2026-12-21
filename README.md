# DefectVision · 钢材表面缺陷识别

研究问题是 SE 或 CBAM 是否改善 ResNet18 对相似钢材纹理的分类，以及只在最后一个阶段使用 CBAM 能否达到相近效果。数据仅有六类缺陷，不含正常钢材。模型不适合判断合格与否，也不预测缺陷位置。

## 实验结果与演示

[实验汇总](results/report.md) · [演示视频](report/DefectVision-demo.mp4) · [字幕](report/DefectVision-demo.srt)

![三次训练的独立测试宏 F1](results/comparison.png)

仓库不包含原始数据集或模型权重。首次运行请先准备数据并训练。正式演示使用的是本地训练完成的权重，快速测试仅用于检查流程。

## 快速开始

在项目根目录运行。推荐 Python 3.11，Mac 上已创建环境时直接从激活开始。需安装 curl。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
python -m unittest -v
python train.py --quick --device cpu --resume
python app.py --root smoke
```

激活环境后也可运行 `bash check.sh` 一键完成数据准备、单元测试、快速训练和热力图检查。

使用 uv 时改用 `uv venv --python 3.11` 和 `uv pip install -r requirements.txt`。网页默认仅本机可见，按终端显示的地址打开。快速模式每类每个集合只用一张图，输入 64×64、随机初始化、训练一轮。**smoke 目录的任何结果均不可写入正式报告。**

## 实验室服务器

只需复制根目录的 .py 文件、requirements.txt 和 README.md。无需复制 Mac 虚拟环境。网络不通时可额外复制 data/ 下两个 parquet 文件；默认预训练还需要 torchvision 权重缓存。Linux 上创建独立环境后按上面步骤安装和准备数据。先确认 CUDA 可用。

```bash
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(),torch.version.cuda)'
CUDA_VISIBLE_DEVICES=0 python train.py --device cuda --workers 4 --resume
python app.py
```

默认依次训练全部六组。单独训练用 `--models resnet18 cbam`。中断后原命令重跑，保留相同的设备类型和参数；恢复到上个完整轮次，跳过已完成实验。改变超参数请用新的 `--out runs-v2`，展示时传入 `--root runs-v2`。多卡可分别设置 CUDA_VISIBLE_DEVICES、不同的 --models 及独立的 --out 目录。不要并发写同一个输出目录。

- 默认 ImageNet 初始化，全网络微调，使用 `--scratch` 可从零开始，比较时保持初始化策略一致。默认种子 42、20 轮、batch 32、AdamW、初始学习率 0.0003、权重衰减 0.01、余弦退火、交叉熵。显存不足时统一减小 --batch。可用 --seed 43 和 --seed 44 复跑，按模型统计不同种子的均值和标准差。不同设备不保证逐位一致。
- 在 Mac 展示服务器结果时，复制 runs/ 回项目根目录，运行 `python app.py`。仅加载可信来源的实验文件。也可以 SSH 转发服务器本机的 7860 端口。
- 只重新评估已有模型可执行 `python train.py --models cbam --evaluate`，保持相同的 --size、--seed 和 --out。禁止依据测试集调整超参数。
- runs/summary.csv 汇总测试指标。每组子目录含 config.json、history.csv、best.pt、test.json、curves.png、confusion.png。训练中的 last.pt 含优化器状态，测试和绘图完成后自动清理。

## 数据与实验设计

[东北大学原始数据说明](https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm) · [使用的公开镜像](https://huggingface.co/datasets/newguyme/neu_cls) · [同作者类别说明](https://huggingface.co/datasets/newguyme/neu_cls_caption)

prepare.py 固定镜像版本并核对 SHA-256。共 1800 张 200×200 灰度图像，每类 300 张。Cr 裂纹、In 夹杂物、Pa 斑块、PS 点蚀、RS 氧化铁皮压入、Sc 划痕。保留镜像测试集，按灰度像素去除完全重复的图片，训练部分按类别固定随机抽取 30 张作为验证集，剩余用于训练。镜像训练部分的 Pa 类有一对像素完全相同的图像，去重后共有 1799 张，训练 / 验证 / 测试分别为 1259 / 180 / 360 张。实际数量见 config.json 的 counts（训练、验证、测试）。无法排除同一工件近似图像的相关性。已有 data/split 时复用原划分。

train.py 把灰度图复制为三通道，缩放到 224×224，并使用 ImageNet 均值和标准差归一化。训练集增加随机水平及垂直翻转。按验证集宏 F1 选择最高分权重，独立测试集报告准确率及宏平均精确率、召回率、F1。宏平均让每类具有相同权重。test.json 中 per_class 为各类精确率、召回率、F1，混淆矩阵行是真值，列是预测值。

| models.py 参数 | 结构与对照目的 |
|---|---|
| resnet18 | 基线 |
| resnet50 | 更深的残差网络 |
| mobile | MobileNetV3 Large 轻量化对照 |
| se | ResNet18 四个阶段末尾分别加入 SE |
| cbam | ResNet18 四个阶段末尾分别加入 CBAM |
| cbam4 | 仅在第四阶段末尾加入 CBAM，比较覆盖范围和额外模块数量的综合影响 |

app.py 对预测类别的原始分数求梯度，用最后卷积阶段的加权特征生成 Grad-CAM。热力图只用于定性分析。报告应同时展示正确案例和误判案例，尊重实际结果。SE、CBAM 是已有方法，本项目比较插入方案，不声称原创这些模块。

参考文献可从 [ResNet](https://arxiv.org/abs/1512.03385)、[SE](https://arxiv.org/abs/1709.01507)、[CBAM](https://arxiv.org/abs/1807.06521)、[Grad-CAM](https://arxiv.org/abs/1610.02391) 和原始数据页整理。

## 文件索引

- prepare.py 准备数据，models.py 定义分类器与注意力模块。
- train.py 训练、恢复和独立评估，plots.py 输出曲线、混淆矩阵和汇总表。
- app.py 加载训练结果并运行网页，test_project.py 和 check.sh 提供回归检查。
- DefectVision-server.zip 是本次搭建时的快照，含代码及两份原始 parquet。上传到服务器并解压即可按上文安装依赖和运行 prepare.py，无需再下载数据。仅供课程实验内部使用，公开代码仓库时不上传数据及压缩包。

## 实验室服务器批量任务

本次服务器部署使用独立 Conda 环境 defectvision，沿用服务器上可用的 PyTorch 2.6.0+cu124 与 torchvision 0.21.0+cu124，和本机版本有区别。实际版本记录在服务器 logs/environment.txt。官方权重放在项目的 .cache/torch/hub/checkpoints。脚本使用 GPU 0、batch 64、4 个加载进程、30 轮，依次用 42、43、44 三个种子训练六个模型，最后得到 18 个实验目录。

在 VS Code 的远程终端中检查进度：

```bash
cd ~/vibe-coding-assignment
tail -f logs/train.log
# Ctrl+C 退出日志查看，后台训练不受影响
```

中断后恢复（会跳过已完成实验，锁防止重复启动）：

```bash
cd ~/vibe-coding-assignment
source ~/anaconda3/etc/profile.d/conda.sh
conda activate defectvision
mkdir -p logs
nohup bash train_server.sh >>logs/train.log 2>&1 </dev/null &
```

实验汇总在 runs/summary.csv。最终报告按模型统计三个种子的均值和样本标准差。日志中的 validation F1 是验证集分数，不能代替测试结果。

## 正式演示与复核

在解压后的项目根目录按前文安装依赖。演示包自带种子 42 的 ResNet18、四阶段 CBAM 和 SE 权重，运行 `python app.py` 即可。打开终端中的本机链接，先点夹杂物，再点斑块，每次点击开始识别。讲稿见 report/demo.md。三个正式模型与 smoke 的快速测试权重分开存储。

在完整项目中运行 `python prepare.py` 后执行 `python audit.py`，在 CPU 上复核三份正式混淆矩阵，导出近邻和模糊扰动预测至 results/audit。以 neighbors.csv 中 correlation ≥ 0.95 的 test 路径筛出相似候选。predictions.csv 中后缀 0 是原图，1.5 是模拟模糊，true 为真实类别。运行 `python summarize.py` 根据 results/runs 中的所有 18 组记录重新生成汇总。原始 18 组权重仍在服务器上。
