# MoPE

[English](README.md) | 简体中文

本仓库提供论文 **Mixture of Prototype Experts with Preference-Guided Routing for Single Domain Generalized Object Detection** 的 MoPE-L 训练代码。统一通过 `train_mope.py` 启动。

## 环境配置

建议使用独立的 Python 3.12 环境。先根据 CUDA 环境安装 PyTorch 2.11.0 和 torchvision 0.26.0，再在项目根目录运行以下命令。

```bash
python -m pip install -r requirements.txt
```

## 准备预训练权重

从本仓库的 **GitHub Releases** 下载以下两个文件，按表中的路径存放。目录不存在时请先创建。

| 文件 | 用途 | SHA-256 |
| --- | --- | --- |
| `weights/pretrained_weights/COCO_MoPE_L.pt` | MoPE-L 在 COCO 上预训练的初始化权重，开始新训练时必需 | `4263ec692ef5b909939d5954fb403bf24085fae4ceb19a81eeabde2728290f86` |
| `weights/yolo11n.pt` | 配合 `ultralytics/assets/bus.jpg` 在本地检查 CUDA 混合精度支持。缺少该文件时使用 FP32 | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |

## 准备训练数据

| 数据集 | 下载 | 提取码 |
| --- | --- | --- |
| Diverse Weather | [123 云盘](https://4008405542.share.123pan.cn/123pan/agipwh-NuOtd?pwd=Md7v#) | `Md7v` |
| Real-to-Artistic | [123 云盘](https://4008405542.share.123pan.cn/123pan/agipwh-kqmed?pwd=9VdJ#) | `9VdJ` |

训练前需准备源域图像、离线生成的 MSA 图像、对应的 YOLO 检测标签，以及每张训练图像的原型偏好标注。训练脚本直接读取这些文件，不负责生成图像或标注原型。

### Diverse Weather

将 `--data-root` 指向 `Daytime_Sunny`。该目录下应包含 `images/train`、`images/val`、`labels/train`、`labels/val` 和 `prototype_preferences/train.jsonl`。

四个生成数据目录与 `Daytime_Sunny` 位于同一级。每个生成数据目录均包含 `images/train`、`labels/train` 和 `prototype_preferences/train.jsonl`。完整路径和类别顺序见 [weather.yaml](configs/train/weather.yaml)。

```text
data/
├── Daytime_Sunny/
├── generated_Daytime_Foggy/
├── generated_Dusk_Rainy/
├── generated_Night_Rainy/
└── generated_Night_Sunny/
```

### Real-to-Artistic

将 `Real-to-Artistic.zip` 解压到 `/data/pascal_voc/`，三个目标域压缩包解压到 `/data/`。Comic 和 Watercolor 使用 VOC 20 类编号，每个域的 2,000 张图像均放在 `images/val`。

将 `--data-root` 指向 `pascal_voc`。训练使用其下的 `train2012`、`train2007`、`val2012`、`val2007`、`generated_watercolor`、`generated_comic` 和 `generated_clipart`，验证使用 `test2007`。每个参与训练的目录均需提供 `prototype_preferences/train.jsonl`。各目录的图像路径和类别顺序见 [artistic.yaml](configs/train/artistic.yaml)。

### 检测标签与偏好标注

每张图像对应一个同名的 YOLO 标签文件，每行按 `class_id x_center y_center width height` 排列，坐标和宽高均归一化。每张训练图像还对应一条 JSONL 记录。`image` 相对于 `--data-root` 解析，子目录需包含组名，同级目录需使用 `../`。

```json
{"image":"images/train/00054602-3bf57337.jpg","p3":{"preferred":["daytime"]},"p4":{"preferred":["clear","realistic","general"]},"p5":{"preferred":["residential_street","urban_street","general_object_centric"]}}
```

原型名称见 [prototypes.py](ultralytics/nn/modules/moe/prototypes.py)。加载器会按标注顺序分别保留 P3、P4、P5 的前 1、2、3 个偏好原型。若日志提示偏好数量超过 Top-K，表示多出的条目会被截断，请保留原始标注顺序。

## 训练完整 MoPE

| 数据集 | 训练图像数 | 验证图像数 |
| --- | ---: | ---: |
| Diverse Weather | 38,793 | 8,313 |
| Real-to-Artistic | 27,279 | 4,952 |

论文实验使用 4 张 GPU，全局 batch 为 64，每个进程使用 8 个数据加载工作进程，输入尺寸为 640，训练 80 轮。

```bash
python train_mope.py --dataset weather --data-root "/data/Diverse-Weather/YOLO格式/Daytime_Sunny" --device 0,1,2,3 --batch 64
python train_mope.py --dataset artistic --data-root "/data/pascal_voc" --device 0,1,2,3 --batch 64
```

## 使用最终权重验证

从本仓库的 **GitHub Releases** 下载对应数据集的权重，放入项目根目录下的 `weights/` 文件夹。若文件夹不存在，请先创建。`val_mope.py` 会自动加载对应权重。

| 评估任务 | 最终权重 |
| --- | --- |
| Diverse Weather | `MoPE_L_weather.pt` |
| Real-to-Artistic | `MoPE_L_artistic.pt` |

验证时，`--data-root` 指向各域的父目录。[configs/val](configs/val) 中每个 YAML 的 `path` 均相对于该目录。也可将 `path` 改为绝对路径并省略 `--data-root`。单独验证某个域时，添加 `--domain Night_Sunny` 或 `--domain Clipart`，名称与 YAML 文件名一致（不含扩展名）。

```bash
python val_mope.py --dataset weather --data-root "/data/Diverse-Weather/YOLO格式" --device 0 --batch 32
python val_mope.py --dataset artistic --data-root "/data" --device 0 --batch 32
```

## 许可证

本仓库代码采用 [GNU Affero General Public License v3.0](LICENSE) 许可证。第三方代码的署名信息见[第三方声明](ultralytics/nn/NOTICE.txt)。第三方数据集和模型权重沿用各自的许可证。

## 引用

如果您在研究中使用了 MoPE，请引用我们的 [ICLR 2027 论文](https://openreview.net/forum?id=Edbm1wp43K)。

```bibtex
@inproceedings{li2027mope,
  title     = {Mixture of Prototype Experts with Preference-Guided Routing for Single Domain Generalized Object Detection},
  author    = {Li, Chun and Ye, Mao and Ji, Luping and Cao, Sheng and Li, Shuai and Zhu, Xiatian},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=Edbm1wp43K}
}
```
