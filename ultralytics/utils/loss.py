# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.metrics import OKS_SIGMA
from ultralytics.utils.ops import crop_mask, xywh2xyxy, xyxy2xywh
from ultralytics.utils.tal import RotatedTaskAlignedAssigner, TaskAlignedAssigner, dist2bbox, dist2rbox, make_anchors
from ultralytics.utils.torch_utils import autocast

from .metrics import bbox_iou, probiou
from .tal import bbox2dist


class DFLoss(nn.Module):
    """Criterion class for computing Distribution Focal Loss (DFL)."""

    def __init__(self, reg_max: int = 16) -> None:
        """Initialize the DFL module with regularization maximum."""
        super().__init__()
        self.reg_max = reg_max

    def __call__(self, pred_dist: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return sum of left and right DFL losses from https://ieeexplore.ieee.org/document/9792391."""
        target = target.clamp_(0, self.reg_max - 1 - 0.01)
        tl = target.long()  # target left
        tr = tl + 1  # target right
        wl = tr - target  # weight left
        wr = 1 - wl  # weight right
        return (
            F.cross_entropy(pred_dist, tl.view(-1), reduction="none").view(tl.shape) * wl
            + F.cross_entropy(pred_dist, tr.view(-1), reduction="none").view(tl.shape) * wr
        ).mean(-1, keepdim=True)


class BboxLoss(nn.Module):
    """Criterion class for computing training losses for bounding boxes."""

    def __init__(self, reg_max: int = 16):
        """Initialize the BboxLoss module with regularization maximum and DFL settings."""
        super().__init__()
        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute IoU and DFL losses for bounding boxes."""
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        # DFL loss
        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl


class v8DetectionLoss:
    """Criterion class for computing training losses for YOLOv8 object detection."""

    def __init__(self, model, tal_topk: int = 10):  # model must be de-paralleled
        """Initialize v8DetectionLoss with model parameters and task-aligned assignment settings."""
        device = next(model.parameters()).device  # get model device
        h = model.args  # hyperparameters

        m = model.model[-1]  # Detect() module
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.hyp = h
        self.stride = m.stride  # model strides
        self.nc = m.nc  # number of classes
        self.no = m.nc + m.reg_max * 4
        self.reg_max = m.reg_max
        self.device = device
        self.model = model

        self.use_dfl = m.reg_max > 1

        self.assigner = TaskAlignedAssigner(topk=tal_topk, num_classes=self.nc, alpha=0.5, beta=6.0)
        self.bbox_loss = BboxLoss(m.reg_max).to(device)
        self.proj = torch.arange(m.reg_max, dtype=torch.float, device=device)
        self.last_dpo_loss = 0.0
        self.last_moe_balance_loss = 0.0
        self.last_router_z_loss = 0.0

    def preprocess(self, targets: torch.Tensor, batch_size: int, scale_tensor: torch.Tensor) -> torch.Tensor:
        """Preprocess targets by converting to tensor format and scaling coordinates."""
        nl, ne = targets.shape
        if nl == 0:
            out = torch.zeros(batch_size, 0, ne - 1, device=self.device)
        else:
            i = targets[:, 0]  # image index
            _, counts = i.unique(return_counts=True)
            counts = counts.to(dtype=torch.int32)
            out = torch.zeros(batch_size, counts.max(), ne - 1, device=self.device)
            for j in range(batch_size):
                matches = i == j
                if n := matches.sum():
                    out[j, :n] = targets[matches, 1:]
            out[..., 1:5] = xywh2xyxy(out[..., 1:5].mul_(scale_tensor))
        return out

    def bbox_decode(self, anchor_points: torch.Tensor, pred_dist: torch.Tensor) -> torch.Tensor:
        """Decode predicted object bounding box coordinates from anchor points and distribution."""
        if self.use_dfl:
            b, a, c = pred_dist.shape  # batch, anchors, channels
            pred_dist = pred_dist.view(b, a, 4, c // 4).float().softmax(3).matmul(self.proj.type(torch.float))
            # pred_dist = pred_dist.view(b, a, c // 4, 4).transpose(2,3).softmax(3).matmul(self.proj.type(pred_dist.dtype))
            # pred_dist = (pred_dist.view(b, a, c // 4, 4).softmax(2) * self.proj.type(pred_dist.dtype).view(1, 1, -1, 1)).sum(2)
        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size."""
        loss = torch.zeros(4, device=self.device)  # box, cls, dfl, moe
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )

        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]  # image size (h,w)
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # Targets
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # cls, xyxy
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Pboxes
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)  # xyxy, (b, h*w, 4)
        # dfl_conf = pred_distri.view(batch_size, -1, 4, self.reg_max).detach().softmax(-1)
        # dfl_conf = (dfl_conf.amax(-1).mean(-1) + dfl_conf.amax(-1).amin(-1)) / 2

        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            # pred_scores.detach().sigmoid() * 0.8 + dfl_conf.unsqueeze(-1) * 0.2,
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        target_scores_sum = max(target_scores.sum(), 1)

        # Cls loss
        # loss[1] = self.varifocal_loss(pred_scores, target_scores, target_labels) / target_scores_sum  # VFL way
        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum  # BCE

        # Bbox loss
        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri,
                pred_bboxes,
                anchor_points,
                target_bboxes / stride_tensor,
                target_scores,
                target_scores_sum,
                fg_mask,
            )

        loss[0] *= self.hyp.box  # box gain
        loss[1] *= self.hyp.cls  # cls gain
        loss[2] *= self.hyp.dfl  # dfl gain

        # MoE auxiliary loss
        balance_loss = torch.tensor(0.0, device=self.device)
        router_z_loss = torch.tensor(0.0, device=self.device)
        dpo_loss = torch.tensor(0.0, device=self.device)
        direct_preference_modules = [
            module
            for module in self.model.modules()
            if getattr(module, "router_type", None) in {"direct_preference", "dpo", "dpo_preference"}
        ]
        dpo_gain = float(getattr(self.hyp, "moe_dpo", 0.0))
        if dpo_gain < 0.0:
            raise ValueError(f"moe_dpo 必须大于等于 0，当前为 {dpo_gain}")
        dpo_runtime_enabled = self.model.training and any(
            bool(getattr(getattr(module, "routing", None), "dpo_enabled", False))
            for module in direct_preference_modules
        )
        reference_log_probs = batch.get("dpo_reference_log_probs")
        if direct_preference_modules and dpo_gain > 0.0 and dpo_runtime_enabled and "prototype_preferences" not in batch:
            raise RuntimeError(
                "检测到直接偏好路由，但 batch 中缺少 prototype_preferences。"
                "请使用 PreferenceDetectionTrainer，并在 data.yaml 中配置 prototype_preferences.train。"
            )
        if direct_preference_modules and dpo_gain > 0.0 and dpo_runtime_enabled and reference_log_probs is None:
            raise RuntimeError("DPO 已启动，但 batch 中缺少冻结参考策略的路由分布")
        # 系数为 0 时必须跳过对应项，不能做 ``0 * NaN``：后者仍是 NaN，且会污染
        # 整个检测损失。直接偏好路由默认关闭 balance，因而这里只累计启用的辅助项。
        moe_gain = float(getattr(self.hyp, "moe", 0.0))
        balance_gain = float(getattr(self.hyp, "moe_balance_loss", 0.0))
        z_gain = float(getattr(self.hyp, "moe_router_z_loss", 0.0))
        if hasattr(self, "model"):
            if moe_gain != 0.0 and (balance_gain != 0.0 or z_gain != 0.0):
                for m in self.model.modules():
                    if not hasattr(m, "aux_loss"):
                        continue

                    aux = m.aux_loss
                    if isinstance(aux, dict):
                        # Newer MoE modules expose the balance and router z-loss
                        # components separately.
                        if balance_gain != 0.0:
                            balance_loss = balance_loss + balance_gain * aux.get("balance_loss", 0.0)
                        if z_gain != 0.0:
                            router_z_loss = router_z_loss + z_gain * aux.get("z_loss", 0.0)
                    elif torch.is_tensor(aux):
                        # Legacy modules such as ES_MOE expose their load-balancing
                        # auxiliary loss directly as a tensor and have no separate
                        # router z-loss component.
                        if balance_gain != 0.0:
                            balance_loss = balance_loss + balance_gain * aux
            # 图像级 DPO 偏好监督在 MoE 前向之后计算；当前策略 logits 来自本次
            # 检测前向，参考 logits 则由训练器外置的冻结策略显式提供。
            if dpo_gain > 0.0 and dpo_runtime_enabled:
                for m in self.model.modules():
                    if hasattr(m, "compute_preference_dpo_loss"):
                        dpo_loss = dpo_loss + m.compute_preference_dpo_loss(
                            batch["prototype_preferences"], reference_log_probs
                        )
        # ``moe`` 仅控制原有的负载均衡/Z-loss；DPO 只由 ``moe_dpo`` 控制，
        # 避免两个系数相乘导致正式训练和示例脚本的有效权重不一致。
        balance_component = torch.nan_to_num(balance_loss * moe_gain, nan=0.0, posinf=0.0, neginf=0.0)
        router_z_component = torch.nan_to_num(router_z_loss * moe_gain, nan=0.0, posinf=0.0, neginf=0.0)
        moe_loss = balance_component + router_z_component
        dpo_loss = dpo_loss * dpo_gain
        # ``NaN * 0`` 仍是 NaN，不能用乘零作为保护；这里明确替换为零值。
        dpo_loss = torch.nan_to_num(dpo_loss, nan=0.0, posinf=0.0, neginf=0.0)
        loss[3] = moe_loss + dpo_loss
        self.last_moe_balance_loss = balance_component.detach()
        self.last_router_z_loss = router_z_component.detach()
        self.last_dpo_loss = dpo_loss.detach()

        loss_items = loss.detach()  # loss(box, cls, dfl, moe)
        # 直接偏好训练额外返回三个已经加权的组成项。这样 Trainer 可以在 tqdm 与
        # results.csv 中同时展示聚合 moe_loss 和其 DPO / balance / z-loss 明细；
        # 普通 MoE 模型仍保持原有 4 项接口，避免影响既有训练流程。
        if direct_preference_modules:
            loss_items = torch.cat(
                (
                    loss_items,
                    torch.stack((dpo_loss.detach(), balance_component.detach(), router_z_component.detach())),
                )
            )
        return loss * batch_size, loss_items


class E2EDetectLoss:
    """Criterion class for computing training losses for end-to-end detection."""

    def __init__(self, model):
        """Initialize E2EDetectLoss with one-to-many and one-to-one detection losses using the provided model."""
        self.one2many = v8DetectionLoss(model, tal_topk=10)
        self.one2one = v8DetectionLoss(model, tal_topk=1)

    def __call__(self, preds: Any, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the sum of the loss for box, cls and dfl multiplied by batch size."""
        preds = preds[1] if isinstance(preds, tuple) else preds
        one2many = preds["one2many"]
        loss_one2many = self.one2many(one2many, batch)
        one2one = preds["one2one"]
        loss_one2one = self.one2one(one2one, batch)
        return loss_one2many[0] + loss_one2one[0], loss_one2many[1] + loss_one2one[1]
