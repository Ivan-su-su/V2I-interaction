"""按视角、区域和类别对 BEV 目标施加方向偏置。"""

from __future__ import annotations

from typing import Dict, List

from roadside_risk.domain.models import Object3D
from roadside_risk.scene.zone_manager import ZoneManager


class ViewZoneBiasApplier:
    """对命中的目标沿区域前向施加固定偏置。"""

    def __init__(self, config: Dict[str, object]) -> None:
        """保存偏置规则。"""
        self.enabled = bool(config.get("enabled", False))
        self.items = [
            {
                "view_name": str(item["view_name"]),
                "zone_name": str(item["zone_name"]),
                "class_names": {str(name) for name in item["class_names"]},
                "forward_offset_m": float(item["forward_offset_m"]),
            }
            for item in config.get("items", [])
        ]

    def apply(self, objects: List[Object3D], zone_manager: ZoneManager) -> List[Object3D]:
        """原地更新命中目标的位置。"""
        if not self.enabled:
            return objects

        for object_3d in objects:
            for item in self.items:
                if object_3d.view_name != item["view_name"]:
                    continue
                if object_3d.zone_name != item["zone_name"]:
                    continue
                if object_3d.class_name not in item["class_names"]:
                    continue
                direction = zone_manager.get_zone_direction_vector(object_3d.zone_name)
                if direction is None:
                    continue
                object_3d.xyz[:2] += direction[:2] * item["forward_offset_m"]
        return objects
