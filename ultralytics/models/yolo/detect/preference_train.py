"""带图像级原型偏好标签的检测训练器。"""

from __future__ import annotations

from copy import copy
from pathlib import Path

import torch

from ultralytics.data.preference import PreferenceYOLODataset
from ultralytics.models.yolo.detect.dpo_reference import FrozenDPOReferencePolicy
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.modules.moe.modules import DomainPrototypeMOE
from ultralytics.utils import LOGGER, RANK
from ultralytics.utils.torch_utils import unwrap_model


class PreferenceDetectionTrainer(DetectionTrainer):
    """将 JSONL 原型偏好标签附加到常规 YOLO 检测 batch 的训练器。"""

    _DIRECT_ROUTER_TYPES = {"direct_preference", "dpo", "dpo_preference"}

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._dpo_reference_policy: FrozenDPOReferencePolicy | None = None
        self._dpo_runtime_active = False
        self._dpo_logged_active_state: bool | None = None
        self._dpo_mosaic_configured = False
        self.add_callback("on_train_start", self._initialize_dpo_reference)
        self.add_callback("on_train_epoch_start", self._configure_dpo_epoch)
        self.add_callback("on_train_epoch_end", self._snapshot_dpo_reference)

    @staticmethod
    def _initialize_dpo_reference(trainer) -> None:
        """Enable DPO Mosaic and initialize the fixed reference policy when needed."""
        if not trainer._dpo_configured():
            return
        trainer._configure_dpo_mosaic()
        warmup_epochs = trainer._dpo_warmup_epochs()
        if warmup_epochs == 0 and trainer.start_epoch == 0:
            trainer._create_dpo_reference(save=True)
        elif trainer.start_epoch >= warmup_epochs:
            trainer._load_dpo_reference()

    @staticmethod
    def _configure_dpo_epoch(trainer) -> None:
        """Enable DPO only after the configured number of complete cold-start epochs."""
        active = trainer._dpo_configured() and trainer.epoch >= trainer._dpo_warmup_epochs()
        if active and trainer._dpo_reference_policy is None:
            raise RuntimeError(
                f"DPO 已到启动 epoch，但 epoch {trainer._dpo_warmup_epochs()} "
                "的冻结参考策略尚未创建或加载"
            )
        for module in trainer._direct_moe_modules(unwrap_model(trainer.model)):
            module.set_preference_dpo_enabled(active)
        trainer._dpo_runtime_active = active
        if trainer._dpo_logged_active_state != active:
            if active:
                LOGGER.info(
                    f"DPO 正式启动：epoch {trainer.epoch + 1} 起使用固定的 epoch "
                    f"{trainer._dpo_warmup_epochs()} backbone 参考策略。"
                )
            else:
                LOGGER.info(
                    f"DPO 冷启动：前 {trainer._dpo_warmup_epochs()} 个 epoch 的 DPO 损失固定为 0，"
                    "仅训练当前检测模型。"
                )
            trainer._dpo_logged_active_state = active

    @staticmethod
    def _snapshot_dpo_reference(trainer) -> None:
        """Create the one and only reference after the final cold-start epoch."""
        if not trainer._dpo_configured() or trainer._dpo_reference_policy is not None:
            return
        if trainer.epoch + 1 == trainer._dpo_warmup_epochs():
            trainer._create_dpo_reference(save=True)

    def _dpo_warmup_epochs(self) -> int:
        """Return the number of complete epochs trained without DPO."""
        value = getattr(self.args, "moe_dpo_warmup_epochs", 50)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"moe_dpo_warmup_epochs 必须是非负整数，当前为 {value!r}")
        return value

    def _dpo_configured(self) -> bool:
        """Whether this run requests preference optimization after cold start."""
        return float(getattr(self.args, "moe_dpo", 0.0)) > 0.0 and self._uses_direct_preference_router()

    def _configure_dpo_mosaic(self) -> None:
        """Use DPO Mosaic throughout training until the standard close_mosaic boundary."""
        if self._dpo_mosaic_configured:
            return

        # MixUp/CutMix/CopyPaste still mix unrestricted samples. Keep only Mosaic,
        # whose preference-aware implementation restricts all tiles to one data group.
        for name in ("mixup", "cutmix", "copy_paste"):
            setattr(self.args, name, 0.0)

        dataset = self.train_loader.dataset
        if not isinstance(dataset, PreferenceYOLODataset):
            raise TypeError("DPO Mosaic 需要 PreferenceYOLODataset")

        close_mosaic = int(getattr(self.args, "close_mosaic", 0))
        close_epoch = max(self.epochs - close_mosaic, 0)
        if close_mosaic > 0 and self.start_epoch >= close_epoch:
            dataset.close_mosaic(hyp=copy(self.args))
            self.train_loader.reset()
            LOGGER.info(
                f"当前训练已进入最后 {close_mosaic} 个 epoch 的 close_mosaic 区间，"
                "DPO Mosaic 保持关闭。"
            )
            self._dpo_mosaic_configured = True
            return

        mosaic_probability = float(getattr(self.args, "mosaic", 0.0))
        dataset.enable_dpo_mosaic(copy(self.args))
        self.train_loader.reset()
        if mosaic_probability > 0.0:
            LOGGER.info(
                f"DPO Mosaic 已启用：概率保持为 {mosaic_probability:g}，"
                f"每次仅从主图所在的 {len(dataset._indices_by_group)} 个数据目录组之一采样；"
                "MixUp/CutMix/CopyPaste 已关闭。"
            )
        self._dpo_mosaic_configured = True

    def _reference_save_path(self) -> Path:
        """Path used by the current run for its training-only reference sidecar."""
        warmup_epochs = self._dpo_warmup_epochs()
        return self.wdir / f"dpo_reference_epoch{warmup_epochs}.pt"

    def _reference_resume_path(self) -> Path:
        """Locate the sidecar next to a resume checkpoint, with the run directory as fallback."""
        candidates = []
        for value in (getattr(self.args, "resume", None), getattr(self.args, "model", None)):
            if isinstance(value, (str, Path)) and str(value).endswith(".pt"):
                candidates.append(Path(value).expanduser().resolve().parent / self._reference_save_path().name)
        candidates.append(self._reference_save_path())
        for path in candidates:
            if path.exists():
                return path
        return candidates[0]

    def _create_dpo_reference(self, *, save: bool) -> None:
        """Snapshot the complete YAML backbone without registering it in the detector."""
        reference = FrozenDPOReferencePolicy(unwrap_model(self.model)).to(self.device)
        reference.requires_grad_(False)
        reference.eval()
        self._dpo_reference_policy = reference
        path = self._reference_save_path()
        if save and RANK in {-1, 0}:
            reference.save(path, self._dpo_warmup_epochs())
        LOGGER.info(
            f"已冻结 epoch {self._dpo_warmup_epochs()} 的完整 backbone 作为 DPO reference；"
            f"检测 head 未复制，训练侧快照保存至 {path}。"
        )

    def _load_dpo_reference(self) -> None:
        """Restore the immutable training-side reference for a resumed DPO run."""
        path = self._reference_resume_path()
        if not path.exists():
            raise FileNotFoundError(
                f"恢复 epoch {self.start_epoch + 1} 的 DPO 训练需要固定参考快照，但未找到 {path}"
            )
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # compatibility with older PyTorch releases
            payload = torch.load(path, map_location="cpu")
        reference = FrozenDPOReferencePolicy(unwrap_model(self.model))
        reference.load_checkpoint(payload, self._dpo_warmup_epochs())
        self._dpo_reference_policy = reference.to(self.device)
        LOGGER.info(f"已加载固定 DPO reference：{path}")

    @classmethod
    def _direct_moe_modules(cls, model):
        """返回模型中启用直接偏好路由的 MoE 层。"""
        return [
            module
            for module in model.modules()
            if isinstance(module, DomainPrototypeMOE) and module.router_type in cls._DIRECT_ROUTER_TYPES
        ]

    def _uses_direct_preference_router(self) -> bool:
        """当前构建的模型是否包含直接偏好路由。"""
        return bool(self._direct_moe_modules(unwrap_model(self.model)))

    def _dpo_enabled(self) -> bool:
        """DPO 系数大于 0 时为整个训练加载图像级偏好标签。"""
        return float(getattr(self.args, "moe_dpo", 0.0)) > 0.0

    def set_model_attributes(self) -> None:
        """配置直接偏好训练所需的安全约束。"""
        super().set_model_attributes()
        direct_modules = self._direct_moe_modules(unwrap_model(self.model))
        if not direct_modules:
            return

        dpo_gain = float(getattr(self.args, "moe_dpo", 0.0))
        if dpo_gain < 0.0:
            raise ValueError(f"moe_dpo 必须大于等于 0，当前为 {dpo_gain}")
        dpo_enabled = dpo_gain > 0.0
        for module in direct_modules:
            # 冷启动阶段只让 policy 接受检测损失；epoch 回调会在参考策略就绪后开启 DPO。
            module.set_preference_dpo_enabled(False)

        if not dpo_enabled:
            LOGGER.info(
                "直接偏好路由预训练：moe_dpo=0，不计算 DPO 损失，不需要偏好 JSONL；"
                "policy 卷积路由器仍参与前向并由检测损失训练。"
            )
            return

        if self._preference_file("train") is None:
            raise ValueError("moe_dpo > 0 时必须在 data.yaml 中配置 prototype_preferences.train")
        self._dpo_warmup_epochs()

        # DPO Mosaic 从训练开始便使用；冷启动只关闭 DPO 损失，不改变 Mosaic 类型。

        # 偏好标签本身的分布可能不均匀（如 daytime 显著更多），强制均匀专家使用会
        # 直接和语义路由目标冲突。因此直接偏好路由默认不叠加均匀负载均衡损失。
        if self.args.moe_balance_loss:
            LOGGER.warning("直接偏好 DPO：已将 moe_balance_loss 设为 0，避免与偏好分布冲突。")
            self.args.moe_balance_loss = 0.0

    def _preference_file(self, mode: str) -> list[Path] | None:
        """读取当前 split 的一个或多个偏好 JSONL 路径。"""
        config = self.data.get("prototype_preferences")
        if config is None:
            return None
        if not isinstance(config, dict):
            raise ValueError("data.yaml 的 prototype_preferences 必须是对象")
        paths = config.get(mode)
        if paths is None and mode == "val":
            return None  # 验证阶段可只计算普通检测指标，不要求提供偏好标签。
        if isinstance(paths, str):
            paths = [paths]
        if not isinstance(paths, list) or not paths or not all(isinstance(path, str) for path in paths):
            raise ValueError("data.yaml 的 prototype_preferences.train 必须是 JSONL 路径或非空 JSONL 路径列表")
        root = Path(self.data["path"])
        return [Path(path) if Path(path).is_absolute() else root / path for path in paths]

    def _prototype_top_k(self) -> dict[str, int]:
        """从实际构建出的 P3/P4/P5 MoPE 层读取 K，避免在数据侧重复配置。"""
        expected = {4: "p3", 8: "p4", 16: "p5"}
        top_k: dict[str, int] = {}
        for module in unwrap_model(self.model).modules():
            if isinstance(module, DomainPrototypeMOE) and module.num_experts in expected:
                level = expected[module.num_experts]
                if level in top_k:
                    raise ValueError(f"模型中存在多个 {level}（E={module.num_experts}）MoPE 层，无法确定偏好标签应对应哪一层")
                top_k[level] = module.top_k
        missing = set(expected.values()) - set(top_k)
        if missing:
            raise ValueError(f"模型缺少原型偏好训练所需的 MoPE 层：{sorted(missing)}")
        return top_k

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """构建带图像级偏好标签的 YOLO 数据集；未配置偏好文件时退回标准实现。"""
        if not self._dpo_enabled():
            return super().build_dataset(img_path, mode, batch)
        preference_file = self._preference_file(mode)
        if preference_file is None:
            return super().build_dataset(img_path, mode, batch)

        stride = max(int(unwrap_model(self.model).stride.max() if self.model else 0), 32)
        dataset = PreferenceYOLODataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=self.args.rect or mode == "val",
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=stride,
            pad=0.0 if mode == "train" else 0.5,
            prefix=f"{mode}: ",
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction if mode == "train" else 1.0,
            preference_file=preference_file,
            dataset_root=self.data["path"],
            prototype_top_k=self._prototype_top_k(),
        )
        if mode == "train" and self._uses_direct_preference_router():
            level_counts = {
                level: sum(bool(label["prototype_preferences"].get(level)) for label in dataset.labels)
                for level in ("p3", "p4", "p5")
            }
            missing_levels = [level for level, count in level_counts.items() if count == 0]
            if missing_levels:
                raise ValueError(f"直接偏好 DPO 训练缺少有效偏好标签层：{missing_levels}")
            LOGGER.info(
                "直接偏好 DPO 标签覆盖："
                + ", ".join(f"{level}={count}/{len(dataset.labels)}" for level, count in level_counts.items())
            )
        return dataset

    def preprocess_batch(self, batch: dict) -> dict:
        """Attach frozen P3/P4/P5 reference distributions only after cold start."""
        batch = super().preprocess_batch(batch)
        if not self._dpo_runtime_active:
            return batch
        if self._dpo_reference_policy is None:
            raise RuntimeError("DPO 已启动，但训练器没有冻结参考策略")
        batch["dpo_reference_log_probs"] = self._dpo_reference_policy(batch["img"])
        return batch

    def get_validator(self):
        """直接偏好路由额外展示 DPO、balance 与 z-loss 三个训练指标。"""
        validator = super().get_validator()
        if self._uses_direct_preference_router():
            self.loss_names = (
                "box_loss",
                "cls_loss",
                "dfl_loss",
                "moe_loss",
                "dpo_loss",
                # 进度栏的列宽固定为 11 个字符；使用短名避免标题粘连。
                "balance",
                "z_loss",
            )
        return validator

    def label_loss_items(self, loss_items=None, prefix: str = "train"):
        """直接复用损失函数返回的明细，避免进度栏与 CSV 的数值来源不一致。"""
        return super().label_loss_items(loss_items, prefix)
