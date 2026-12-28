import torch
import torch.distributed as dist
import torch.nn as nn


class MoELoss(nn.Module):
    def __init__(self, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

    def _get_global_mean(self, tensor: torch.Tensor) -> torch.Tensor:
        if not (dist.is_available() and dist.is_initialized()):
            return tensor.mean(dim=0)
        local_sum = tensor.sum(dim=0)
        local_count = torch.tensor(tensor.size(0), device=tensor.device, dtype=tensor.dtype)
        dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_count, op=dist.ReduceOp.SUM)
        return local_sum / local_count.clamp(min=1.0)

    def forward(self, router_probs: torch.Tensor, router_logits: torch.Tensor) -> dict[str, torch.Tensor]:
        epsilon = torch.finfo(torch.float32).eps
        safe_router_probs = torch.nan_to_num(
            router_probs.float(), nan=1.0 / self.num_experts, posinf=1.0, neginf=0.0
        ).clamp_min(epsilon)
        importance = self._get_global_mean(safe_router_probs)
        importance = importance / importance.sum().clamp_min(epsilon)
        uniform = torch.full_like(importance, 1.0 / self.num_experts)
        m = 0.5 * (importance + uniform)
        kl_1 = (importance * (importance.log() - m.log())).sum()
        kl_2 = (uniform * (uniform.log() - m.log())).sum()
        balance_loss = 0.5 * (kl_1 + kl_2)
        log_z = torch.logsumexp(router_logits.float(), dim=1)
        z_loss = torch.mean(log_z**2)
        return {"balance_loss": balance_loss, "z_loss": z_loss}
