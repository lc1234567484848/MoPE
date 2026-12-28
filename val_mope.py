import argparse
import os
from contextlib import chdir
from pathlib import Path

ROOT = Path(__file__).resolve().parent
(ROOT / ".config").mkdir(exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".config")
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_VERBOSE"] = "false"

import numpy as np
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator

# The source domain comes first for weather and artistic evaluation.
DOMAINS = {
    "weather": ["Daytime_Sunny", "Night_Sunny", "Dusk_Rainy", "Night_Rainy", "Daytime_Foggy"],
    "artistic": ["VOC2007", "Clipart", "Watercolor", "Comic"],
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DOMAINS, required=True)
    parser.add_argument("--data-root", type=Path, default=Path.cwd())
    parser.add_argument("--domain", help="Evaluate one domain, e.g. Night_Sunny or Clipart")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=32, choices=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if args.domain and args.domain not in DOMAINS[args.dataset]:
        parser.error(f"Choose a domain from {DOMAINS[args.dataset]}")
    domains = [args.domain] if args.domain else DOMAINS[args.dataset]
    model = YOLO(str(args.weights or ROOT / "weights" / f"MoPE_L_{args.dataset}.pt"))

    # Keep the original rectangular padding when using a smaller inference batch.
    class RectValidator(DetectionValidator):
        def build_dataset(self, img_path, mode="val", batch=None):
            return super().build_dataset(img_path, mode, batch=64 if args.dataset == "artistic" else 32)

    scores = []
    with chdir(args.data_root.expanduser().resolve()):
        for domain in domains:
            metrics = model.val(
                data=str(ROOT / "configs/val" / f"{domain}.yaml"), validator=RectValidator,
                device=args.device, batch=args.batch, workers=args.workers, imgsz=640,
                rect=True, half=False, plots=False, verbose=False,
                project=str(ROOT / "runs/val"), name=domain, exist_ok=True,
            )
            ap50, ap = metrics.box.map50 * 100, metrics.box.map * 100
            scores.append((ap50, ap))
            print(f"{domain}: mAP50 {ap50:.2f}, mAP50-95 {ap:.2f}")

    if not args.domain:
        ap50, ap = np.mean(scores[1:], axis=0)
        print(f"Target average: mAP50 {ap50:.2f}, mAP50-95 {ap:.2f}")
