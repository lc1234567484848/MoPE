from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass(frozen=True)
class ExpertPrototype:
    index: int
    identifier: str
    text: str
    aliases: tuple[str, ...] = ()


P3_TIME_PROTOTYPES = (
    ExpertPrototype(0, "daytime", "日出后至日落前的正常白天自然光照。", ("day",)),
    ExpertPrototype(1, "nighttime", "日落后至日出前的夜晚、低照度或人工光源场景。", ("night",)),
    ExpertPrototype(
        2,
        "unknown",
        "无法根据图像可靠判断昼夜时段，如室内、非现实图像或缺少明确自然光照线索的场景。",
        ("unknown_time", "indeterminate_time", "undetermined", "dawn"),
    ),
    ExpertPrototype(3, "dusk", "日落前后、傍晚或暮光时刻的过渡性光照。", ("sunset", "twilight")),
)
P4_APPEARANCE_PROTOTYPES = (
    ExpertPrototype(
        0,
        "realistic",
        "真实摄影式外观基底，可与晴、雨、雪、雾等具体天气原型共同激活。",
        ("photo", "photographic", "real_world", "normal_photo"),
    ),
    ExpertPrototype(
        1,
        "non_realistic",
        "明显非真实、非摄影式的图形化外观，如剪贴画、矢量图、图标、扁平设计、3D 合成或人工生成图像。",
        ("clipart", "vector", "icon", "flat_design", "render", "synthetic"),
    ),
    ExpertPrototype(
        2,
        "artistic",
        "艺术化绘画或叙事性渲染外观，如水彩、油画、素描、漫画、Manga、动漫或赛璐璐风格。",
        ("watercolor", "painting", "sketch", "comic", "manga", "anime", "cel_shaded"),
    ),
    ExpertPrototype(3, "clear", "晴朗、干燥、能见度正常的自然天气外观。", ("sunny", "clear_sky")),
    ExpertPrototype(4, "rain", "降雨、雨滴、雨幕、湿路面或雨天外观。", ("rainy",)),
    ExpertPrototype(5, "snow", "积雪、冰面、降雪或冬季降水外观。", ("snowy",)),
    ExpertPrototype(6, "fog", "雾、薄雾、烟霾等导致能见度降低的天气外观。", ("foggy", "mist", "haze")),
    ExpertPrototype(
        7,
        "general",
        "跨域通用外观：混合天气、强后处理、未知来源，或无法可靠归入其他专属外观专家的图像。",
        ("other", "mixed", "unknown", "generic"),
    ),
)
P5_STRUCTURE_DIFFICULTY_PROTOTYPES = (
    ExpertPrototype(0, "urban_street", "城市商业区或中心城区街道，常见高密度建筑、车辆、行人与人行道。"),
    ExpertPrototype(1, "highway", "高速公路、快速路或多车道主干路，具有长距离道路透视和较快车流。"),
    ExpertPrototype(2, "rural_road", "乡村道路、山路或郊区道路，常见开阔土地、植被或稀疏建筑。"),
    ExpertPrototype(3, "residential_street", "住宅区、社区内部道路或生活街道，常见住宅、停放车辆和支路。"),
    ExpertPrototype(4, "intersection", "道路交叉口、环岛、路口、人行横道、交通信号灯或复杂车流汇合区域。"),
    ExpertPrototype(5, "tunnel_underpass", "隧道、地下通道、地下停车区、涵洞或封闭式道路空间。"),
    ExpertPrototype(6, "bridge_elevated", "桥梁、高架桥、高架道路、立交桥或上下层道路结构。"),
    ExpertPrototype(7, "indoor_public", "车站、机场、商场、展馆、走廊、大厅等室内公共空间。"),
    ExpertPrototype(8, "parking_service", "停车场、加油站、服务区、收费站、维修区或车辆集中停放区域。"),
    ExpertPrototype(9, "construction_industrial", "施工工地、工业园区、仓储物流区、厂区或大型工程设施周边。"),
    ExpertPrototype(10, "waterfront_open", "滨水道路、码头、海岸、河岸、湖边或视野开阔的大型公共空间。"),
    ExpertPrototype(11, "natural_outdoor", "森林、草地、山地、荒野、公园或以自然环境为主的户外场景。"),
    ExpertPrototype(
        12,
        "illustrated_scene",
        "具有明确空间结构的绘画、漫画、动漫、水彩或插画式非现实场景。",
        ("watercolor", "comic", "manga", "anime", "painting"),
    ),
    ExpertPrototype(
        13,
        "graphic_synthetic_scene",
        "剪贴画、矢量图、图标、游戏画面、3D 合成或图形化非现实场景。",
        ("clipart", "vector", "icon", "render", "synthetic"),
    ),
    ExpertPrototype(
        14,
        "mixed_complex_scene",
        "多种空间结构同时出现的复杂场景，例如城市道路与高架、桥梁、施工区或室内外连接空间。",
        ("mixed_scene", "complex_scene"),
    ),
    ExpertPrototype(
        15,
        "general_object_centric",
        "缺少明确全局场景结构、以局部目标或近景主体为主的通用图像。",
        ("close_up", "object_centric", "general_scene"),
    ),
)
DOMAIN_EXPERT_PROTOTYPES: Mapping[int, tuple[ExpertPrototype, ...]] = {
    4: P3_TIME_PROTOTYPES,
    8: P4_APPEARANCE_PROTOTYPES,
    16: P5_STRUCTURE_DIFFICULTY_PROTOTYPES,
}


def get_domain_expert_prototypes(num_experts: int) -> tuple[ExpertPrototype, ...]:
    try:
        return DOMAIN_EXPERT_PROTOTYPES[num_experts]
    except KeyError as error:
        supported = ", ".join(map(str, DOMAIN_EXPERT_PROTOTYPES))
        raise ValueError(
            f"No hierarchical prototype schema for E={num_experts}; supported E values: {supported}"
        ) from error


def resolve_preference_indices(num_experts: int, labels: Iterable[str]) -> tuple[int, ...]:
    if isinstance(labels, str):
        labels = (labels,)
    aliases = {
        label.lower(): prototype.index
        for prototype in get_domain_expert_prototypes(num_experts)
        for label in (prototype.identifier, *prototype.aliases)
    }
    resolved = []
    for label in labels:
        try:
            index = aliases[label.lower()]
        except KeyError as error:
            valid = ", ".join(aliases)
            raise ValueError(f"Unknown label {label!r} for E={num_experts}; valid labels: {valid}") from error
        if index not in resolved:
            resolved.append(index)
    return tuple(resolved)
