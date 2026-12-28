# MoPE

English | [简体中文](README_zh-CN.md)

MoPE-L training code for **Mixture of Prototype Experts with Preference-Guided Routing for Single Domain Generalized Object Detection**. Use `train_mope.py` for both benchmarks.

## Environment

Use a clean Python 3.12 environment. Install PyTorch 2.11.0 and torchvision 0.26.0 for your CUDA version, then run the following command from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Pretrained weights

Download both files from **GitHub Releases** and place them at the paths shown below. Create the directories if needed.

| File | Purpose | SHA-256 |
| --- | --- | --- |
| `weights/pretrained_weights/COCO_MoPE_L.pt` | COCO initialization required for a new training run | `4263ec692ef5b909939d5954fb403bf24085fae4ceb19a81eeabde2728290f86` |
| `weights/yolo11n.pt` | Checks CUDA mixed precision with `ultralytics/assets/bus.jpg`. Training falls back to FP32 if this file is missing. | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |

## Training data

| Dataset | Download | Access code |
| --- | --- | --- |
| Diverse Weather | [123Pan](https://4008405542.share.123pan.cn/123pan/agipwh-NuOtd?pwd=Md7v#) | `Md7v` |
| Real-to-Artistic | [123Pan](https://4008405542.share.123pan.cn/123pan/agipwh-kqmed?pwd=9VdJ#) | `9VdJ` |

Prepare the source images, pre-generated MSA images, YOLO labels and image-level prototype preferences before training.

### Diverse Weather

Set `--data-root` to `Daytime_Sunny`. It should contain `images/train`, `images/val`, `labels/train`, `labels/val` and `prototype_preferences/train.jsonl`.

Place the four generated datasets alongside `Daytime_Sunny`. Each needs `images/train`, `labels/train` and `prototype_preferences/train.jsonl`. See [weather.yaml](configs/train/weather.yaml) for paths and class order.

```text
data/
├── Daytime_Sunny/
├── generated_Daytime_Foggy/
├── generated_Dusk_Rainy/
├── generated_Night_Rainy/
└── generated_Night_Sunny/
```

### Real-to-Artistic

Extract `Real-to-Artistic.zip` into `/data/pascal_voc/` and the three target archives into `/data/`. Use the VOC 20-class IDs for Comic and Watercolor, with all 2,000 images per domain in `images/val`.

Set `--data-root` to `pascal_voc`. Training uses `train2012`, `train2007`, `val2012`, `val2007`, `generated_watercolor`, `generated_comic` and `generated_clipart`. Each needs `prototype_preferences/train.jsonl`. Validation uses `test2007`. See [artistic.yaml](configs/train/artistic.yaml) for paths and class order.

### Labels and prototype preferences

Each image needs a matching YOLO label file with rows of `class_id x_center y_center width height` in normalized coordinates. Each training image also needs one JSONL record. The `image` path is relative to `--data-root`. Include the group name for subdirectories and use `../` for sibling directories.

```json
{"image":"images/train/00054602-3bf57337.jpg","p3":{"preferred":["daytime"]},"p4":{"preferred":["clear","realistic","general"]},"p5":{"preferred":["residential_street","urban_street","general_object_centric"]}}
```

See [prototypes.py](ultralytics/nn/modules/moe/prototypes.py) for prototype names. Preserve the annotation order. The loader keeps the first 1, 2 and 3 preferred prototypes at P3, P4 and P5, respectively.

## Train MoPE

| Dataset | Training images | Validation images |
| --- | ---: | ---: |
| Diverse Weather | 38,793 | 8,313 |
| Real-to-Artistic | 27,279 | 4,952 |

The paper uses 4 GPUs, a global batch size of 64, 8 data loader workers per process, 640-pixel inputs and 80 epochs.

```bash
python train_mope.py --dataset weather --data-root "/data/Diverse-Weather/YOLO格式/Daytime_Sunny" --device 0,1,2,3 --batch 64
python train_mope.py --dataset artistic --data-root "/data/pascal_voc" --device 0,1,2,3 --batch 64
```

## Validate the released models

Download the checkpoint for your benchmark from **GitHub Releases** and save it in the `weights/` directory at the repository root. Create the directory if needed. `val_mope.py` selects the checkpoint automatically.

| Benchmark | Checkpoint |
| --- | --- |
| Diverse Weather | `MoPE_L_weather.pt` |
| Real-to-Artistic | `MoPE_L_artistic.pt` |

For validation, `--data-root` is the parent directory for the `path` entries in [configs/val](configs/val). You can also set absolute paths in the YAML files and omit `--data-root`. To evaluate one domain, add its YAML filename without the extension, e.g. `--domain Night_Sunny` or `--domain Clipart`.

```bash
python val_mope.py --dataset weather --data-root "/data/Diverse-Weather/YOLO格式" --device 0 --batch 32
python val_mope.py --dataset artistic --data-root "/data" --device 0 --batch 32
```

## License

The code in this repository is licensed under the [GNU Affero General Public License v3.0](LICENSE). See the [third-party notices](ultralytics/nn/NOTICE.txt) for attribution. Third-party datasets and model weights retain their respective licenses.

## Citation

If you use MoPE in your research, please cite our [ICLR 2027 paper](https://openreview.net/forum?id=Edbm1wp43K).

```bibtex
@inproceedings{li2027mope,
  title     = {Mixture of Prototype Experts with Preference-Guided Routing for Single Domain Generalized Object Detection},
  author    = {Li, Chun and Ye, Mao and Ji, Luping and Cao, Sheng and Li, Shuai and Zhu, Xiatian},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=Edbm1wp43K}
}
```
