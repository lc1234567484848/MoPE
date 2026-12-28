import weakref

import torch
import torch.nn as nn

from .experts import (
    CBAMExpert,
    MultiScaleExpert,
    PSAExpert,
    SimpleExpert,
    SpatialExpert,
)
from .loss import MoELoss
from .prototypes import get_domain_expert_prototypes
from .routers import DirectPreferenceRouter, validate_top_k

MOE_LOSS_REGISTRY = weakref.WeakKeyDictionary()


class DomainPrototypeMOE(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_experts: int = 8,
        top_k: int = 2,
        expert_type: str = "simple",
        progressive_sparsity: bool = False,
        router_type: str = "direct_preference",
        dpo_beta: float = 0.1,
        **kwargs,
    ):
        super().__init__()
        if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts < 1:
            raise ValueError(
                f"DomainPrototypeMOE: num_experts must be a positive integer, got {num_experts!r}"
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_experts = num_experts
        self.top_k = validate_top_k(num_experts, top_k, component=self.__class__.__name__)
        self.progressive_sparsity = progressive_sparsity
        self.router_type = router_type.lower()
        if self.router_type != "direct_preference":
            raise ValueError("The paper model uses direct_preference routing.")
        self.expert_prototypes = get_domain_expert_prototypes(num_experts)
        self.expert_prototype_ids = tuple((prototype.identifier for prototype in self.expert_prototypes))
        self.expert_prototype_texts = tuple((prototype.text for prototype in self.expert_prototypes))
        self.register_buffer("training_step", torch.tensor(0))
        self.register_buffer("current_top_k", torch.tensor(num_experts))
        self.warmup_steps = 20000
        self.routing = DirectPreferenceRouter(
            in_channels=in_channels, num_experts=num_experts, top_k=top_k, dpo_beta=dpo_beta
        )
        self.routing.expert_prototypes = self.expert_prototypes
        self.routing.expert_prototype_ids = self.expert_prototype_ids
        layouts = {
            4: [SimpleExpert, SpatialExpert, CBAMExpert, MultiScaleExpert],
            8: [SimpleExpert] * 2 + [SpatialExpert] * 2 + [CBAMExpert] * 2 + [MultiScaleExpert] * 2,
            16: [SimpleExpert] * 4 + [CBAMExpert] * 4 + [PSAExpert] * 4 + [MultiScaleExpert] * 4,
        }
        self.experts = nn.ModuleList((cls(in_channels, out_channels) for cls in layouts[num_experts]))
        self.shared_expert = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels)
        )
        self._init_weights()
        self.moe_loss_fn = MoELoss(num_experts=self.num_experts, top_k=self.top_k)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _update_sparsity(self):
        if self.training_step < self.warmup_steps:
            progress = self.training_step.float() / self.warmup_steps
            current_k = self.num_experts - progress * (self.num_experts - self.top_k)
            self.current_top_k.fill_(max(self.top_k, int(current_k)))
        else:
            self.current_top_k.fill_(self.top_k)

    @property
    def aux_loss(self):
        aux = MOE_LOSS_REGISTRY.get(self, None)
        if aux is None:
            aux = {
                "balance_loss": torch.tensor(0.0, device=next(self.parameters()).device),
                "z_loss": torch.tensor(0.0, device=next(self.parameters()).device),
            }
        return aux

    def forward(self, x):
        if self.training and self.progressive_sparsity:
            self._update_sparsity()
            self.training_step += 1
        k = int(self.current_top_k.item()) if self.training and self.progressive_sparsity else self.top_k
        weights, indices, info = self.routing(x, top_k=k)
        shared = self.shared_expert(x)
        expert_output = torch.zeros(
            x.size(0), self.out_channels, *x.shape[-2:], device=x.device, dtype=x.dtype
        )
        for i, expert in enumerate(self.experts):
            mask = indices.view(x.size(0), k) == i
            if mask.any():
                batch_idx, k_idx = torch.where(mask)
                out = expert(x[batch_idx])
                w = weights.view(x.size(0), k)[batch_idx, k_idx].view(-1, 1, 1, 1)
                expert_output.index_add_(0, batch_idx, out.to(x.dtype) * w.to(x.dtype))
        output = shared + expert_output
        if self.in_channels == self.out_channels:
            output = output + x
        if self.training and info:
            MOE_LOSS_REGISTRY[self] = self.moe_loss_fn(info.router_probs, info.router_logits)
        return output

    def compute_preference_dpo_loss(self, batch_preferences, reference_log_probs_by_level) -> torch.Tensor:
        if not isinstance(self.routing, DirectPreferenceRouter):
            return next(self.parameters()).sum() * 0.0
        preference_level = {4: "p3", 8: "p4", 16: "p5"}.get(self.num_experts)
        if preference_level is None:
            return next(self.parameters()).sum() * 0.0
        if (
            not isinstance(reference_log_probs_by_level, dict)
            or preference_level not in reference_log_probs_by_level
        ):
            raise RuntimeError(f"DPO reference 缺少 {preference_level} 路由分布")
        return self.routing.compute_dpo_loss(
            batch_preferences, preference_level, reference_log_probs_by_level[preference_level]
        )

    def set_preference_dpo_enabled(self, enabled: bool) -> None:
        self.routing.set_dpo_enabled(enabled)
