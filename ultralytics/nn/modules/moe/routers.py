import weakref
from numbers import Integral
from typing import NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DPO_ROUTING_STATE = weakref.WeakKeyDictionary()


class RouterLossInfo(NamedTuple):
    router_logits: torch.Tensor
    router_probs: torch.Tensor
    topk_indices: torch.Tensor


def get_safe_groups(channels: int, desired_groups: int = 8) -> int:
    groups = min(desired_groups, channels)
    while channels % groups != 0:
        groups -= 1
    return max(1, groups)


def validate_top_k(num_experts: int, top_k: int, *, component: str = "router") -> int:
    if isinstance(num_experts, bool) or not isinstance(num_experts, Integral) or num_experts < 1:
        raise ValueError(f"{component}: num_experts must be a positive integer, got {num_experts!r}")
    if isinstance(top_k, bool) or not isinstance(top_k, Integral):
        raise TypeError(f"{component}: top_k must be an integer, got {top_k!r}")
    if not 1 <= top_k <= num_experts:
        raise ValueError(
            f"{component}: top_k must satisfy 1 <= top_k <= num_experts (got top_k={top_k}, num_experts={num_experts})"
        )
    return int(top_k)


class DirectPreferenceRouter(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_experts: int = 8,
        top_k: int = 2,
        reduction: int = 4,
        downsample_stages: int = 2,
        dpo_beta: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = validate_top_k(num_experts, top_k, component=self.__class__.__name__)
        if isinstance(reduction, bool) or not isinstance(reduction, Integral) or reduction < 1:
            raise ValueError(f"{self.__class__.__name__}: reduction 必须是正整数，当前为 {reduction!r}")
        if (
            isinstance(downsample_stages, bool)
            or not isinstance(downsample_stages, Integral)
            or downsample_stages < 2
        ):
            raise ValueError(
                f"{self.__class__.__name__}: downsample_stages 必须是不小于 2 的整数，当前为 {downsample_stages!r}"
            )
        if not isinstance(dpo_beta, (float, int)) or dpo_beta <= 0:
            raise ValueError(f"{self.__class__.__name__}: dpo_beta 必须大于 0，当前为 {dpo_beta!r}")
        self.dpo_beta = float(dpo_beta)
        hidden_channels = max(in_channels // int(reduction), 64)
        encoder_layers = [
            nn.Conv2d(in_channels, hidden_channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(get_safe_groups(hidden_channels, 8), hidden_channels),
            nn.SiLU(inplace=True),
        ]
        for stage in range(1, int(downsample_stages)):
            input_channels = hidden_channels if stage == 1 else in_channels
            output_channels = in_channels
            encoder_layers.extend(
                [
                    nn.Conv2d(input_channels, output_channels, 3, stride=2, padding=1, bias=False),
                    nn.GroupNorm(get_safe_groups(output_channels, 8), output_channels),
                    nn.SiLU(inplace=True),
                ]
            )
        self.policy_encoder = nn.Sequential(*encoder_layers)
        self.policy_projection = nn.Conv2d(in_channels, num_experts, 1)
        self.policy_attention = nn.Conv2d(in_channels, 1, 1)
        self._init_policy_weights()
        self.dpo_enabled = False

    def _init_policy_weights(self) -> None:
        for module in (self.policy_encoder, self.policy_projection, self.policy_attention):
            for layer in module.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
                elif isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def set_dpo_enabled(self, enabled: bool) -> None:
        self.dpo_enabled = bool(enabled)
        if not self.dpo_enabled:
            DPO_ROUTING_STATE.pop(self, None)

    def _compute_logits(self, x: torch.Tensor) -> torch.Tensor:
        features = self.policy_encoder(x)
        spatial_logits = self.policy_projection(features).flatten(2)
        spatial_attention = F.softmax(self.policy_attention(features).flatten(1), dim=1).unsqueeze(1)
        return (spatial_logits * spatial_attention).sum(dim=2)

    def _select_top_k(
        self, logits: torch.Tensor, top_k: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, RouterLossInfo]:
        active_top_k = (
            self.top_k
            if top_k is None
            else validate_top_k(self.num_experts, top_k, component=self.__class__.__name__)
        )
        probs = F.softmax(logits.float(), dim=1).type_as(logits)
        topk_vals, topk_indices = torch.topk(probs, active_top_k, dim=1)
        topk_vals = topk_vals / topk_vals.sum(dim=1, keepdim=True).clamp_min(1e-06)
        loss_info = RouterLossInfo(logits, probs, topk_indices)
        return (topk_vals, topk_indices, loss_info)

    def forward(self, x: torch.Tensor, top_k: Optional[int] = None):
        policy_logits = self._compute_logits(x)
        routing_weights, routing_indices, loss_info = self._select_top_k(policy_logits, top_k)
        if self.training and self.dpo_enabled:
            DPO_ROUTING_STATE[self] = {"policy_log_probs": F.log_softmax(policy_logits.float(), dim=1)}
        else:
            DPO_ROUTING_STATE.pop(self, None)
        return (routing_weights, routing_indices, loss_info)

    def compute_dpo_loss(
        self, batch_preferences, preference_level: str, reference_log_probs: torch.Tensor
    ) -> torch.Tensor:
        state = DPO_ROUTING_STATE.get(self)
        if state is None:
            return self.policy_projection.weight.sum() * 0.0
        policy_log_probs = state["policy_log_probs"]
        if not isinstance(reference_log_probs, torch.Tensor):
            raise TypeError(f"{preference_level} 的 reference_log_probs 必须是 Tensor")
        if reference_log_probs.shape != policy_log_probs.shape:
            raise ValueError(
                f"{preference_level} 的策略与参考分布形状不一致：{tuple(policy_log_probs.shape)} != {tuple(reference_log_probs.shape)}"
            )
        reference_log_probs = reference_log_probs.to(
            device=policy_log_probs.device, dtype=torch.float32
        ).detach()
        if not isinstance(batch_preferences, (list, tuple)):
            raise TypeError("prototype_preferences 必须是与 batch 对齐的列表")
        if len(batch_preferences) != policy_log_probs.shape[0]:
            raise ValueError(
                f"prototype_preferences 的数量与路由 batch 不一致：{len(batch_preferences)} != {policy_log_probs.shape[0]}"
            )
        losses = []
        all_experts = torch.arange(self.num_experts, device=policy_log_probs.device)
        for batch_index, preference in enumerate(batch_preferences):
            if not isinstance(preference, dict):
                raise TypeError("每张图像的 prototype_preferences 必须是字典")
            entry = preference.get(preference_level)
            if entry is None:
                continue
            indices = entry.get("indices") if isinstance(entry, dict) else None
            if not isinstance(indices, (list, tuple)) or not indices:
                raise ValueError(f"{preference_level}.indices 必须是非空列表")
            if any(
                (not isinstance(index, Integral) or not 0 <= index < self.num_experts for index in indices)
            ):
                raise ValueError(f"{preference_level}.indices 存在不属于 [0, {self.num_experts}) 的专家索引")
            chosen = torch.tensor(
                tuple(dict.fromkeys((int(index) for index in indices))), device=policy_log_probs.device
            )
            rejected = all_experts[~torch.isin(all_experts, chosen)]
            if rejected.numel() == 0:
                continue
            policy_margin = policy_log_probs[batch_index, chosen].unsqueeze(1) - policy_log_probs[
                batch_index, rejected
            ].unsqueeze(0)
            reference_margin = reference_log_probs[batch_index, chosen].unsqueeze(1) - reference_log_probs[
                batch_index, rejected
            ].unsqueeze(0)
            losses.append(-F.logsigmoid(self.dpo_beta * (policy_margin - reference_margin)).mean())
        if not losses:
            return policy_log_probs.sum() * 0.0
        return torch.stack(losses).mean()
