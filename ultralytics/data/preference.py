"""原型偏好标签的读取、校验与 YOLO 数据集接入。"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Sequence

from ultralytics.data.augment import Compose, Mosaic
from ultralytics.data.dataset import YOLODataset
from ultralytics.nn.modules.moe.prototypes import get_domain_expert_prototypes, resolve_preference_indices
from ultralytics.utils import LOGGER


# JSONL 中使用的层名称、该层的专家数，以及对应的模型语义层。
PREFERENCE_LEVELS = {"p3": 4, "p4": 8, "p5": 16}


def merge_prototype_preferences(
    preferences: Sequence[dict[str, dict[str, Any]]], prototype_top_k: dict[str, int]
) -> dict[str, dict[str, Any]]:
    """按 Mosaic 图像顺序合并偏好标签，稳定去重后每层仅保留前 K 个。"""
    merged: dict[str, dict[str, Any]] = {}
    for level, num_experts in PREFERENCE_LEVELS.items():
        indices = []
        already_truncated = False
        for preference in preferences:
            entry = preference.get(level)
            if not isinstance(entry, dict):
                continue
            already_truncated |= bool(entry.get("truncated", False))
            for index in entry.get("indices", ()):
                index = int(index)
                if index not in indices:
                    indices.append(index)

        if not indices:
            continue
        top_k = prototype_top_k[level]
        selected = tuple(indices[:top_k])
        prototypes = get_domain_expert_prototypes(num_experts)
        merged[level] = {
            "indices": selected,
            "identifiers": tuple(prototypes[index].identifier for index in selected),
            "truncated": already_truncated or len(indices) > top_k,
        }
    return merged


class DPOMosaic(Mosaic):
    """完整复用默认 Mosaic 逻辑，但只从主图所属数据组抽取其他图像。"""

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        self._current_im_file = labels.get("im_file")
        try:
            return super().__call__(labels)
        finally:
            self._current_im_file = None

    def get_indexes(self) -> list[int]:
        """从当前图像所在的同一数据目录组中有放回抽取 DPO Mosaic 样本。"""
        if not self._current_im_file:
            raise RuntimeError("DPO Mosaic 缺少当前图像路径")
        if len(self.dataset._indices_by_group) == 1:
            # 单组数据集没有跨组冲突，直接使用默认 Mosaic 的抽样逻辑。
            return super().get_indexes()
        return self.dataset.sample_dpo_mosaic_indices(self._current_im_file, self.n - 1)

    def _cat_labels(self, mosaic_labels: list[dict[str, Any]]) -> dict[str, Any]:
        """保留标准检测标签合并，并附加参与拼接图像的偏好并集。"""
        preferences = [labels.get("prototype_preferences", {}) for labels in mosaic_labels]
        final_labels = super()._cat_labels(mosaic_labels)
        final_labels["prototype_preferences"] = merge_prototype_preferences(
            preferences, self.dataset.prototype_top_k
        )
        return final_labels


def _normalize_image_path(image: str, dataset_root: Path) -> str:
    """将 JSONL 中的图像路径转换为可与 YOLO ``im_file`` 比较的绝对路径。"""
    image_path = Path(image)
    return str((image_path if image_path.is_absolute() else dataset_root / image_path).resolve())


def normalize_prototype_preferences(
    preference: dict[str, Any], prototype_top_k: dict[str, int], *, source: str
) -> tuple[dict[str, dict[str, Any]], int]:
    """将语义标签解析为索引，并按实际 K 截断过长的偏好列表。

    返回的每层条目包含 ``indices``、规范化后的 ``identifiers`` 和 ``truncated``。
    标签顺序即优先级顺序；当标签数大于该层 K 时，只保留前 K 个而不报错。
    """
    if not isinstance(preference, dict):
        raise ValueError(f"{source}: 偏好标签必须是 JSON 对象")

    normalized: dict[str, dict[str, Any]] = {}
    truncated_levels = 0
    for level, num_experts in PREFERENCE_LEVELS.items():
        entry = preference.get(level)
        if entry is None:
            continue  # 没有此层标签时，后续训练跳过该层的偏好损失。
        if not isinstance(entry, dict):
            raise ValueError(f"{source}: {level} 必须是对象，例如 {{\"preferred\": [\"day\"]}}")

        preferred = entry.get("preferred")
        if isinstance(preferred, str):
            preferred = [preferred]
        if not isinstance(preferred, list) or not preferred or not all(isinstance(label, str) for label in preferred):
            raise ValueError(f"{source}: {level}.preferred 必须是非空字符串列表")

        try:
            all_indices = resolve_preference_indices(num_experts, preferred)
        except ValueError as error:
            raise ValueError(f"{source}: {level} 偏好标签无效：{error}") from error

        top_k = prototype_top_k.get(level)
        if not isinstance(top_k, int) or top_k < 1 or top_k > num_experts:
            raise ValueError(f"{source}: {level} 的 K 必须在 [1, {num_experts}] 内，当前为 {top_k!r}")
        selected_indices = all_indices[:top_k]
        was_truncated = len(selected_indices) < len(all_indices)
        truncated_levels += int(was_truncated)
        prototypes = get_domain_expert_prototypes(num_experts)
        normalized[level] = {
            "indices": selected_indices,
            "identifiers": tuple(prototypes[index].identifier for index in selected_indices),
            "truncated": was_truncated,
        }
    return normalized, truncated_levels


def load_prototype_preference_file(
    preference_file: str | Path | Sequence[str | Path],
    dataset_root: str | Path,
    prototype_top_k: dict[str, int],
    *,
    check_images: bool = False,
) -> dict[str, dict[str, dict[str, Any]]]:
    """读取一个或多个 JSONL 偏好文件，并返回以图像绝对路径为键的已解析标签。

    多文件用于将不同来源数据集的偏好标签分开维护；所有文件会在数据加载时合并，
    任一图像若跨文件重复出现会直接报错，避免路由监督含义不明确。
    """
    preference_files = [preference_file] if isinstance(preference_file, (str, Path)) else list(preference_file)
    if not preference_files or not all(isinstance(file, (str, Path)) for file in preference_files):
        raise TypeError("preference_file 必须是 JSONL 路径或 JSONL 路径列表")
    root = Path(dataset_root).resolve()

    preferences_by_image: dict[str, dict[str, dict[str, Any]]] = {}
    truncated_levels = 0
    # 用于把“超过 K”说清楚：不仅给出总数，还显示每层的标注数、
    # 截断数和模型实际 top_k，方便判断是否用错了模型 YAML。
    records_by_level = {level: 0 for level in PREFERENCE_LEVELS}
    truncated_by_level = {level: 0 for level in PREFERENCE_LEVELS}
    paths: list[Path] = []
    for preference_file_item in preference_files:
        preference_path = Path(preference_file_item).resolve()
        if not preference_path.is_file():
            raise FileNotFoundError(f"未找到原型偏好标签文件：{preference_path}")
        paths.append(preference_path)
        with preference_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                source = f"{preference_path}:{line_number}"
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{source}: JSON 格式错误：{error.msg}") from error
                if not isinstance(record, dict) or not isinstance(record.get("image"), str):
                    raise ValueError(f"{source}: 每行必须包含字符串字段 image")

                image_key = _normalize_image_path(record["image"], root)
                if image_key in preferences_by_image:
                    raise ValueError(f"{source}: 图像在偏好标签文件中重复出现：{record['image']}")
                if check_images and not Path(image_key).is_file():
                    raise FileNotFoundError(f"{source}: 图像不存在：{image_key}")

                preference, truncated = normalize_prototype_preferences(record, prototype_top_k, source=source)
                if not preference:
                    raise ValueError(f"{source}: 至少需要提供 p3、p4、p5 中的一层偏好标签")
                preferences_by_image[image_key] = preference
                truncated_levels += truncated
                for level, entry in preference.items():
                    records_by_level[level] += 1
                    truncated_by_level[level] += int(entry["truncated"])

    if truncated_levels:
        configured_k = ", ".join(f"{level}={prototype_top_k.get(level)!r}" for level in PREFERENCE_LEVELS)
        truncation_stats = ", ".join(
            f"{level}={truncated_by_level[level]}/{records_by_level[level]}"
            for level in PREFERENCE_LEVELS
        )
        LOGGER.warning(
            "偏好 JSONL 标签被模型 top_k 截断：\n"
            f"  - 原因：共 {truncated_levels} 个“图像×层级”条目的 preferred 标签数"
            "大于该层模型配置的 top_k。\n"
            "  - 当前处理：每个 preferred 列表仅保留前 top_k 个作为 DPO preferred；"
            "被截断的后续标签不再属于 preferred，因而会和其他未选专家一样被归入 rejected。"
            "这不是 JSONL 格式错误，训练可以继续，但会改变超出 top_k 的偏好标签语义。\n"
            f"  - 当前模型 top_k：{configured_k}。\n"
            f"  - 各层被截断条目/该层总条目：{truncation_stats}。\n"
            "  - 建议：如果期望保留更多偏好标签，请增大模型 YAML 中对应 "
            "DomainPrototypeMOE 的 top_k；如果本来就只希望激活 K 个专家，可忽略此警告。"
        )
    LOGGER.info(f"读取到 {len(preferences_by_image)} 条原型偏好标注，来自 {len(paths)} 个 JSONL 文件。")
    return preferences_by_image


class PreferenceYOLODataset(YOLODataset):
    """在标准 YOLO 检测样本中附加图像级原型偏好标签的数据集。"""

    def __init__(
        self,
        *args: Any,
        preference_file: str | Path | Sequence[str | Path],
        dataset_root: str | Path,
        prototype_top_k: dict[str, int],
        **kwargs: Any,
    ) -> None:
        self.prototype_top_k = dict(prototype_top_k)
        self._dpo_mosaic_enabled = False
        self.preferences_by_image = load_prototype_preference_file(
            preference_file, dataset_root, prototype_top_k
        )
        super().__init__(*args, **kwargs)
        self._initialize_preference_groups()

    @staticmethod
    def _preference_group_key(im_file: str | Path) -> str:
        """以 ``<group>/images/...`` 中的 ``group`` 目录作为同类 Mosaic 分组。"""
        image_path = Path(im_file).resolve()
        for parent in image_path.parents:
            if parent.name == "images":
                return str(parent.parent)
        return str(image_path.parent)

    def _initialize_preference_groups(self) -> None:
        """建立图像到数据目录组的索引，供 DPO Mosaic 采样。"""
        self._index_by_image = {str(Path(path).resolve()): index for index, path in enumerate(self.im_files)}
        self._group_by_image = {
            path: self._preference_group_key(path) for path in self._index_by_image
        }
        self._indices_by_group: dict[str, list[int]] = {}
        for path, index in self._index_by_image.items():
            self._indices_by_group.setdefault(self._group_by_image[path], []).append(index)

    def sample_dpo_mosaic_indices(self, im_file: str | Path, count: int) -> list[int]:
        """从主图所属组中抽取 ``count`` 张图，组内样本不足时允许重复。"""
        image_key = str(Path(im_file).resolve())
        group = self._group_by_image.get(image_key)
        if group is None:
            raise KeyError(f"DPO Mosaic 无法确定图像所属数据组：{im_file}")
        group_indices = self._indices_by_group[group]
        return random.choices(group_indices, k=count)

    @staticmethod
    def _replace_mosaic_with_dpo(transform, dataset) -> None:
        """在原有 Compose 中就地替换为 DPO Mosaic，其余增强顺序与参数保持不变。"""
        if not isinstance(transform, Compose):
            return
        for index, item in enumerate(transform.transforms):
            if isinstance(item, Mosaic) and not isinstance(item, DPOMosaic):
                transform.transforms[index] = DPOMosaic(
                    dataset, imgsz=item.imgsz, p=item.p, n=item.n
                )
            elif isinstance(item, Compose):
                PreferenceYOLODataset._replace_mosaic_with_dpo(item, dataset)

    def build_transforms(self, hyp: dict | None = None) -> Compose:
        """复用 YOLO 原有增强管线；训练期间仅将 Mosaic 替换为 DPO Mosaic。"""
        transforms = super().build_transforms(hyp)
        if self._dpo_mosaic_enabled and self.augment:
            self._replace_mosaic_with_dpo(transforms, self)
        return transforms

    def enable_dpo_mosaic(self, hyp: dict) -> None:
        """关闭其他混图增强，并使用原 Mosaic 概率重建 DPO Mosaic 管线。"""
        hyp.mixup = 0.0
        hyp.cutmix = 0.0
        hyp.copy_paste = 0.0
        self._dpo_mosaic_enabled = True
        self.transforms = self.build_transforms(hyp)

    def get_labels(self) -> list[dict[str, Any]]:
        """读取标准 YOLO 标签后，按图像路径挂接已解析的偏好标签。"""
        labels = super().get_labels()
        matched = 0
        for label in labels:
            preference = self.preferences_by_image.get(str(Path(label["im_file"]).resolve()))
            label["prototype_preferences"] = preference or {}
            matched += bool(preference)
        LOGGER.info(f"{self.prefix}匹配到 {matched}/{len(labels)} 张图像的原型偏好标签")
        return labels

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        """沿用 YOLO 拼接逻辑，并将图像级偏好标签保留为批次列表。"""
        # DPO Mosaic 会写入合并后的偏好；未触发 Mosaic 时保留单图偏好。
        preferences = [sample.get("prototype_preferences", {}) for sample in batch]
        detection_batch = [
            {key: value for key, value in sample.items() if key != "prototype_preferences"} for sample in batch
        ]
        collated = YOLODataset.collate_fn(detection_batch)
        collated["prototype_preferences"] = preferences
        return collated
