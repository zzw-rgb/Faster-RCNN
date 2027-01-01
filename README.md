# Faster R-CNN 目标检测项目

这是一个基于 Faster R-CNN 的目标检测项目，当前版本只保留 `ResNet50` 主干网络。代码已经按训练、推理、模型、工具、通用函数和数据集拆分，方便后续修改和复用。

> **代码来源：** 本项目在 [bubbliiiing/faster-rcnn-pytorch](https://github.com/bubbliiiing/faster-rcnn-pytorch)（MIT 许可证，Copyright (c) 2020 JiaQi Xu）的基础上整理而来。`model/` 和 `utils/` 的大部分代码来自原项目，按行比较，全部 Python 代码约有七成与原项目相同。
>
> 本仓库的改动：只保留 ResNet50 主干；重新划分目录；新增 `config.py`、`utils/voc.py`；改写 `train.py`、`main.py`、`model/detector.py` 和 `tools/`。
>
> **使用前请先准备：** 仓库不含数据集、测试图片和训练好的权重。请按“VOC 数据集说明”放入自己的图片和标注，并修改 `VOC/classes.txt`。

## 重点先看

如果你只是想训练和预测，优先看这几个文件和文件夹：

| 位置 | 重点程度 | 作用 |
| --- | --- | --- |
| `train.py` | 必看 | 训练入口，训练轮数、batch size、学习率、冻结训练等参数都在这里改。 |
| `main.py` | 必看 | 推理入口，支持单图、文件夹、视频、FPS 测试，已经写了中文注释。 |
| `config.py` | 必看 | 统一管理数据集、类别文件、权重、输出目录路径。 |
| `VOC/` | 必看 | 数据集目录，图片、XML 标注、类别、训练/验证划分都在这里。 |
| `weights/` | 常看 | 保存训练得到的 `.pth` 权重和 loss 记录。 |
| `model/` | 进阶 | Faster R-CNN、ResNet50、RPN、RoIHead 等模型结构。 |
| `utils/` | 进阶 | 数据读取、训练循环、mAP、bbox 解码等底层工具。 |
| `tools/` | 按需 | 数据集划分、mAP 评估、模型结构统计等辅助脚本。 |

一般情况下，日常使用主要改 `train.py`、`main.py`、`config.py`、`VOC/classes.txt`。

## 项目结构

```text
Faster-RCNN/
├─ train.py
├─ main.py
├─ config.py
├─ requirements.txt
├─ README.md
├─ model/
├─ utils/
├─ tools/
├─ VOC/
├─ weights/
└─ img/
```

## 根目录文件说明

| 文件 | 作用 |
| --- | --- |
| `train.py` | 模型训练入口。负责读取 VOC 数据、创建 Faster R-CNN、设置优化器、学习率、冻结/解冻训练、保存权重。 |
| `main.py` | 模型推理入口。支持 `predict`、`dir_predict`、`video`、`fps` 四种模式。 |
| `config.py` | 项目路径配置。包括 `VOC` 数据集路径、类别文件路径、权重路径、输出路径等。 |
| `requirements.txt` | Python 依赖列表。 |
| `README.md` | 项目说明文档。 |
| `.gitignore` | Git 忽略规则，避免提交权重、缓存、输出结果等临时文件。 |

## model 文件夹说明

`model/` 是模型结构代码，重点是 `frcnn.py` 和 `detector.py`。

| 文件 | 作用 |
| --- | --- |
| `model/frcnn.py` | Faster R-CNN 主网络。当前固定使用 ResNet50，包含特征提取、RPN、RoIHead 三部分调用。 |
| `model/resnet50.py` | ResNet50 主干网络，用于提取图像特征。预训练 ResNet 权重会下载/缓存到 `weights/resnet/`。 |
| `model/rpn.py` | Region Proposal Network，负责生成候选框。 |
| `model/classifier.py` | RoIHead 分类与边框回归部分。 |
| `model/frcnn_training.py` | Faster R-CNN 训练损失、正负样本分配、优化器学习率调度等训练相关逻辑。 |
| `model/detector.py` | 推理封装类 `FRCNN`。负责加载权重、预处理图片、解码预测框、画框、裁剪、统计、生成 mAP 预测文本。 |
| `model/__init__.py` | Python 包标识文件。 |

## utils 文件夹说明

`utils/` 主要是通用函数，平时不一定需要改，但训练和推理都会依赖它。

| 文件 | 作用 |
| --- | --- |
| `utils/dataloader.py` | PyTorch 数据集类，负责读取训练图片、解析标注、做数据增强、拼 batch。 |
| `utils/utils_fit.py` | 单个 epoch 的训练和验证循环。 |
| `utils/callbacks.py` | 训练过程中的 loss 记录、mAP 回调评估和曲线保存。 |
| `utils/utils.py` | 基础工具函数，比如读取类别、图片预处理、学习率读取、随机种子设置等。 |
| `utils/utils_bbox.py` | bbox 解码、NMS、坐标修正等检测框处理逻辑。 |
| `utils/anchors.py` | anchor 生成逻辑。 |
| `utils/utils_map.py` | VOC/COCO mAP 计算工具。 |
| `utils/voc.py` | 当前项目 VOC 数据集读取工具，负责读取 split、XML、类别，并生成训练标注行。 |
| `utils/__init__.py` | Python 包标识文件。 |

## tools 文件夹说明

`tools/` 是辅助脚本，不是训练和推理的主入口。

| 文件 | 作用 |
| --- | --- |
| `tools/voc_annotation.py` | 重新划分数据集，并生成 `train_annotations.txt`、`val_annotations.txt`。 |
| `tools/get_map.py` | 计算 mAP，默认可对验证集 `val` 评估。 |
| `tools/summary.py` | 查看模型结构、参数量和 FLOPs。 |
| `tools/__init__.py` | Python 包标识文件。 |

## VOC 数据集说明

当前项目默认使用 VOC 格式数据集，目录如下：

```text
VOC/
├─ Annotations/          # XML 标注文件
├─ JPEGImages/           # 图片文件
├─ ImageSets/Main/       # train.txt、val.txt、test.txt 等划分文件
├─ classes.txt           # 类别名，每行一个
├─ train_annotations.txt # 可选，工具生成的训练标注汇总
└─ val_annotations.txt   # 可选，工具生成的验证标注汇总
```

当前类别在 `VOC/classes.txt` 中：

```text
ball
cylinder
dashboard
digit
obstacle
```

如果你的 XML 标签类别变了，需要同步修改 `VOC/classes.txt`，否则训练时可能读不到目标。

## weights 文件夹说明

`weights/` 用于保存训练结果和权重：

| 文件/目录 | 作用 |
| --- | --- |
| `weights/best_epoch_weights.pth` | 验证集 loss 最低时保存的权重，推理默认读取它。 |
| `weights/last_epoch_weights.pth` | 最后一个 epoch 的权重。 |
| `weights/epXXX-*.pth` | 按保存间隔保存的中间权重。 |
| `weights/loss_*/` | 每次训练的 loss、mAP 日志和曲线。 |
| `weights/resnet/` | ResNet50 ImageNet 预训练权重缓存目录。 |

## img 文件夹说明

`img/` 用来放测试图片，仓库里不附带，请自行创建并放入。默认 FPS 测试会读取：

```text
img/test.jpg
```

批量预测时也可以直接把待预测图片放到 `img/`。

## 环境安装

```bash
pip install -r requirements.txt
```

如果使用 GPU，请确认 PyTorch 与本机 CUDA 版本匹配。

## 训练

直接运行：

```bash
python train.py
```

训练会读取：

- `VOC/classes.txt`
- `VOC/ImageSets/Main/train.txt`
- `VOC/ImageSets/Main/val.txt`
- `VOC/Annotations/*.xml`
- `VOC/JPEGImages/*`

常改参数在 `train.py`：

| 参数 | 作用 |
| --- | --- |
| `Cuda` | 是否使用 GPU。 |
| `input_shape` | 输入尺寸，默认 `[600, 600]`。 |
| `pretrained` | 是否加载 ResNet50 ImageNet 预训练权重。 |
| `anchors_size` | anchor 尺寸。目标很小可以适当调小。 |
| `Freeze_Epoch` | 冻结训练结束 epoch。 |
| `UnFreeze_Epoch` | 总训练 epoch。 |
| `Freeze_batch_size` | 冻结阶段 batch size。 |
| `Unfreeze_batch_size` | 解冻阶段 batch size。 |
| `Init_lr` | 初始学习率。 |
| `optimizer_type` | 优化器，默认 `adam`。 |
| `save_period` | 每多少个 epoch 保存一次权重。 |
| `eval_period` | 每多少个 epoch 评估一次 mAP。 |

断点续训时，把 `train.py` 中的：

```python
model_path = ""
```

改成已有权重路径，例如：

```python
model_path = "weights/last_epoch_weights.pth"
```

## 推理

默认推理权重：

```text
weights/best_epoch_weights.pth
```

单张图片预测：

```bash
python main.py --image img/test.jpg --output img_out/test.png
```

文件夹批量预测：

```bash
python main.py --mode dir_predict --dir-origin-path img --dir-save-path img_out
```

摄像头：

```bash
python main.py --mode video --video-path 0
```

视频文件：

```bash
python main.py --mode video --video-path demo.mp4 --video-save-path result.avi
```

FPS 测试：

```bash
python main.py --mode fps --fps-image-path img/test.jpg
```

指定其它权重：

```bash
python main.py --image img/test.jpg --model-path weights/your_model.pth
```

常用推理参数：

| 参数 | 作用 |
| --- | --- |
| `--confidence` | 置信度阈值，越高框越少。 |
| `--nms-iou` | NMS 阈值，控制重叠框抑制强度。 |
| `--no-cuda` | 强制使用 CPU 推理。 |
| `--crop` | 裁剪检测到的目标，保存到 `img_crop/`。 |
| `--count` | 输出每个类别检测数量。 |

## 评估 mAP

默认评估验证集：

```bash
python -m tools.get_map --split val
```

如果要评估测试集，确保存在 `VOC/ImageSets/Main/test.txt`：

```bash
python -m tools.get_map --split test
```

## 重新划分数据集

```bash
python -m tools.voc_annotation --mode 0
```

该命令会重新生成：

- `VOC/ImageSets/Main/train.txt`
- `VOC/ImageSets/Main/val.txt`
- `VOC/ImageSets/Main/test.txt`
- `VOC/train_annotations.txt`
- `VOC/val_annotations.txt`

## 常见修改建议

| 想做的事 | 修改位置 |
| --- | --- |
| 改类别 | `VOC/classes.txt` |
| 换数据目录 | `config.py` |
| 改训练轮数 | `train.py` 的 `Freeze_Epoch`、`UnFreeze_Epoch` |
| 显存不够 | 调小 `Freeze_batch_size`、`Unfreeze_batch_size` |
| 改推理阈值 | `main.py --confidence`、`--nms-iou` |
| 改模型结构 | `model/frcnn.py`、`model/resnet50.py`、`model/rpn.py`、`model/classifier.py` |
| 改数据增强 | `utils/dataloader.py` |
| 改 mAP 评估 | `tools/get_map.py`、`utils/utils_map.py` |

## 许可证

使用 [MIT 许可证](LICENSE)，其中保留了原项目的版权声明。
