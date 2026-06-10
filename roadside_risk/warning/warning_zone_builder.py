"""警戒区构建器。"""

from typing import Dict, List

import numpy as np


class WarningZoneBuilder:
    """根据前沿行人摘要生成车辆风险检查用警戒区。"""

    def __init__(self, config: Dict[str, object]) -> None:
        """保存危险区配置。"""
        self.enabled = bool(config.get("enabled", False))
        default_rect = config.get("default_rect", {})
        if not isinstance(default_rect, dict):
            default_rect = {}
        self.default_w = float(default_rect.get("w", 4.0))
        self.default_levels_m = self._parse_levels(
            config.get("default_levels_m", [10.0, 20.0, 30.0])
        )
        location_rects = config.get("location_rects", {})
        self.location_rects: Dict[str, Dict[str, object]] = {}
        if isinstance(location_rects, dict):
            for location_name, rect in location_rects.items():
                if not isinstance(rect, dict):
                    continue
                self.location_rects[str(location_name)] = {
                    "w": float(rect.get("w", self.default_w)),
                    "levels_m": self._parse_levels(
                        rect.get("levels_m", rect.get("h", self.default_levels_m))
                    ),
                }

    def build(self, frontier_summaries: List[Dict[str, object]]) -> List[Dict[str, object]]:
        """构建警戒区描述。

        Args:
            frontier_summaries: 前沿行人摘要列表。

        Returns:
            警戒区列表。
        """
        if not self.enabled:
            return []

        warning_zones: List[Dict[str, object]] = []
        for summary in frontier_summaries:
            location_name = str(summary["zone_name"])
            rect = self.location_rects.get(
                location_name,
                {"w": self.default_w, "levels_m": self.default_levels_m},
            )
            direction_unit = np.asarray(summary["direction_vector"], dtype=np.float32)
            right_normal = np.asarray(
                [direction_unit[1], -direction_unit[0]],
                dtype=np.float32,
            )
            anchor_xy = np.asarray(summary["xyz"][:2], dtype=np.float32)
            width = float(rect["w"])
            levels_m = self._parse_levels(rect.get("levels_m", self.default_levels_m))

            for level_index, height in enumerate(levels_m, start=1):
                corners = np.asarray(
                    [
                        anchor_xy - 0.5 * width * right_normal,
                        anchor_xy + 0.5 * width * right_normal,
                        anchor_xy + height * direction_unit + 0.5 * width * right_normal,
                        anchor_xy + height * direction_unit - 0.5 * width * right_normal,
                    ],
                    dtype=np.float32,
                )
                warning_zones.append(
                    {
                        "frontier_det_id": int(summary["det_id"]),
                        "view_name": str(summary["view_name"]),
                        "zone_name": location_name,
                        "direction_name": str(summary["direction_name"]),
                        "anchor_xy": anchor_xy.tolist(),
                        "direction_vector": direction_unit.tolist(),
                        "right_normal": right_normal.tolist(),
                        "h": float(height),
                        "w": width,
                        "level_index": level_index,
                        "level_distance_m": float(height),
                        "polygon_xy": corners.tolist(),
                    }
                )
        return warning_zones

    def _parse_levels(self, value: object) -> List[float]:
        """解析警戒区层级距离。"""
        if isinstance(value, (int, float)):
            level = float(value)
            return [level] if level > 0.0 else [10.0]
        if not isinstance(value, list):
            return [10.0, 20.0, 30.0]

        levels = sorted({float(item) for item in value if float(item) > 0.0})
        return levels or [10.0, 20.0, 30.0]

