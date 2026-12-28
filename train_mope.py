import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
(ROOT / ".config").mkdir(exist_ok=True)
# Multi-GPU workers import the bundled MoPE trainer from a temporary script.
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.getenv("PYTHONPATH")]))
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".config")
os.environ["YOLO_OFFLINE"] = "true"

from ultralytics import YOLO
from ultralytics.models.yolo.detect.preference_train import PreferenceDetectionTrainer
from ultralytics.utils import YAML


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["weather", "artistic"], default="weather")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device", default="0,1,2,3")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    data = YAML.load(ROOT / "configs/train" / f"{args.dataset}.yaml")
    data["path"] = args.data_root.expanduser().resolve().as_posix()
    data_file = ROOT / "runs" / "configs" / f"{args.dataset}.yaml"
    YAML.save(data_file, data)

    model = YOLO(str(ROOT / "configs/mope-l.yaml"))
    model.load(str(ROOT / "weights/pretrained_weights/COCO_MoPE_L.pt"))
    model.train(
        trainer=PreferenceDetectionTrainer,
        data=data_file.as_posix(),
        device=args.device, batch=args.batch, workers=args.workers,
        epochs=80, imgsz=640, seed=44, deterministic=False, close_mosaic=0,
        moe=1.0, moe_balance_loss=0.0, moe_router_z_loss=0.001,
        moe_dpo=1.0, moe_dpo_warmup_epochs=30,
        project=str(ROOT / "runs"), name=f"mope_{args.dataset}",
    )
