from pathlib import Path

import torch
import torch.nn as nn

from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml
from ultralytics.utils.nms import non_max_suppression


def check_class_names(names):
    if isinstance(names, list):
        names = dict(enumerate(names))
    names = {int(k): str(v) for k, v in names.items()}
    if set(names) != set(range(len(names))):
        raise KeyError(f"Expected class indices 0 through {len(names) - 1}")
    return names


def default_class_names(data: str | Path | None = None):
    if data:
        try:
            return YAML.load(check_yaml(data))["names"]
        except (FileNotFoundError, KeyError, AssertionError):
            pass
    return {i: f"class{i}" for i in range(999)}


class AutoBackend(nn.Module):
    pt = True
    jit = False
    dynamic = False
    end2end = False

    @torch.no_grad()
    def __init__(
        self, model, device=torch.device("cpu"), dnn=False, data=None, fp16=False, fuse=True, verbose=True
    ):
        super().__init__()
        self.device = torch.device(device)
        self.fp16 = fp16
        if isinstance(model, nn.Module):
            if fuse:
                model = model.fuse(verbose=verbose)
            model = model.to(self.device)
        else:
            from ultralytics.nn.tasks import load_checkpoint

            model, _ = load_checkpoint(model, device=self.device, fuse=fuse)
        self.stride = max(int(model.stride.max()), 32)
        self.ch = model.yaml.get("channels", 3)
        self.names = check_class_names(model.module.names if hasattr(model, "module") else model.names)
        self.model = model.half() if fp16 else model.float()
        self.model.requires_grad_(False)

    def forward(self, im, augment=False, visualize=False, embed=None, **kwargs):
        if self.fp16 and im.dtype != torch.float16:
            im = im.half()
        y = self.model(im, augment=augment, visualize=visualize, embed=embed, **kwargs)
        if isinstance(y, (tuple, list)):
            return y[0] if len(y) == 1 else list(y)
        return y

    def warmup(self, imgsz=(1, 3, 640, 640)):
        if self.device.type != "cpu":
            im = torch.empty(*imgsz, dtype=torch.half if self.fp16 else torch.float, device=self.device)
            self.forward(im)
            boxes = torch.rand(1, 84, 16, device=self.device)
            boxes[:, :4] *= imgsz[-1]
            non_max_suppression(boxes)
