"""Training-only frozen reference policy for DPO-guided prototype routing."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.moe.modules import DomainPrototypeMOE
from ultralytics.nn.modules.moe.routers import DirectPreferenceRouter


class FrozenDPOReferencePolicy(nn.Module):
    """Frozen copy of the YAML backbone that produces P3/P4/P5 routing distributions.

    The object is owned only by ``PreferenceDetectionTrainer``. It copies the
    complete ``backbone`` section of the detection model and deliberately
    excludes the complete YAML ``head`` section.
    """

    FORMAT_VERSION = 1
    _LEVEL_BY_EXPERTS = {4: "p3", 8: "p4", 16: "p5"}

    def __init__(self, policy_model: nn.Module) -> None:
        super().__init__()
        if not hasattr(policy_model, "model"):
            raise TypeError("DPO reference 只能从包含顺序 model 层的检测模型创建")

        yaml = getattr(policy_model, "yaml", None)
        if not isinstance(yaml, dict) or not isinstance(yaml.get("backbone"), list):
            raise TypeError("检测模型缺少可用于确定参考边界的 YAML backbone 配置")
        backbone_length = len(yaml["backbone"])
        if not 0 < backbone_length <= len(policy_model.model):
            raise ValueError(f"无效的 YAML backbone 层数：{backbone_length}")

        backbone_layers = list(policy_model.model[:backbone_length])
        direct_layers = [
            layer
            for layer in backbone_layers
            if isinstance(layer, DomainPrototypeMOE) and isinstance(layer.routing, DirectPreferenceRouter)
        ]
        if not direct_layers:
            raise ValueError("检测模型中没有直接偏好路由层，无法创建 DPO reference")

        self.cutoff_index = backbone_length - 1
        self.layers = nn.ModuleList(deepcopy(backbone_layers))
        self.saved_indices = frozenset(
            int(index) for index in getattr(policy_model, "save", ()) if index <= self.cutoff_index
        )

        self._captured_log_probs: dict[str, torch.Tensor] | None = None
        self._hook_handles = []
        levels = []
        for layer in self.layers:
            if not isinstance(layer, DomainPrototypeMOE) or not isinstance(layer.routing, DirectPreferenceRouter):
                continue
            level = self._LEVEL_BY_EXPERTS.get(layer.num_experts)
            if level is None:
                raise ValueError(f"无法将 E={layer.num_experts} 的直接偏好路由映射到 P3/P4/P5")
            if level in levels:
                raise ValueError(f"冻结参考路径中存在多个 {level} 路由层")
            levels.append(level)
            layer.set_preference_dpo_enabled(False)
            self._hook_handles.append(layer.routing.register_forward_hook(self._make_capture_hook(level)))

        expected_levels = {"p3", "p4", "p5"}
        if set(levels) != expected_levels:
            raise ValueError(f"冻结参考路径必须同时包含 P3/P4/P5，当前为 {sorted(levels)}")
        self.levels = tuple(sorted(levels))

        self.requires_grad_(False)
        self.eval()

    def _make_capture_hook(self, level: str):
        def capture(_module, _inputs, output) -> None:
            if self._captured_log_probs is None:
                return
            loss_info = output[2]
            self._captured_log_probs[level] = F.log_softmax(loss_info.router_logits.float(), dim=1).detach()

        return capture

    def train(self, mode: bool = True):
        """Keep the frozen policy in evaluation mode even if called accidentally."""
        return super().train(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run only the frozen YAML backbone and return full routing log-probabilities."""
        self.eval()
        captured: dict[str, torch.Tensor] = {}
        self._captured_log_probs = captured
        saved_outputs = []
        x = images
        try:
            for layer in self.layers:
                if layer.f != -1:
                    x = (
                        saved_outputs[layer.f]
                        if isinstance(layer.f, int)
                        else [x if index == -1 else saved_outputs[index] for index in layer.f]
                    )
                x = layer(x)
                saved_outputs.append(x if layer.i in self.saved_indices else None)
        finally:
            self._captured_log_probs = None

        missing = set(self.levels) - set(captured)
        if missing:
            raise RuntimeError(f"冻结参考前向未产生以下路由分布：{sorted(missing)}")
        return captured

    def checkpoint(self, warmup_epochs: int) -> dict:
        """Return a CPU-only, training-side checkpoint payload."""
        return {
            "format_version": self.FORMAT_VERSION,
            "warmup_epochs": int(warmup_epochs),
            "cutoff_index": self.cutoff_index,
            "levels": self.levels,
            "state_dict": {key: value.detach().cpu() for key, value in self.state_dict().items()},
        }

    def load_checkpoint(self, payload: dict, warmup_epochs: int) -> None:
        """Validate and load a previously frozen reference snapshot."""
        if not isinstance(payload, dict) or payload.get("format_version") != self.FORMAT_VERSION:
            raise ValueError("不支持的 DPO reference 快照格式")
        if int(payload.get("warmup_epochs", -1)) != int(warmup_epochs):
            raise ValueError(
                "DPO reference 的冷启动 epoch 与当前配置不一致："
                f"{payload.get('warmup_epochs')} != {warmup_epochs}"
            )
        if int(payload.get("cutoff_index", -1)) != self.cutoff_index:
            raise ValueError("DPO reference 的网络截断位置与当前模型不一致")
        if tuple(payload.get("levels", ())) != self.levels:
            raise ValueError("DPO reference 的 P3/P4/P5 路由层与当前模型不一致")
        self.load_state_dict(payload["state_dict"], strict=True)
        self.requires_grad_(False)
        self.eval()

    def save(self, path: str | Path, warmup_epochs: int) -> None:
        """Atomically save the fixed training-only reference snapshot."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(self.checkpoint(warmup_epochs), temporary)
        temporary.replace(path)
