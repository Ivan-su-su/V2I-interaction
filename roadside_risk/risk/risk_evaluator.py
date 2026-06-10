"""车辆风险评估器。"""

from typing import Dict, List, Optional

import numpy as np

from roadside_risk.domain.models import Object3D


class RiskEvaluator:
    """根据车辆位置和警戒区生成每车风险结果及 active_event。"""

    def __init__(self, enabled: bool, config: Dict[str, object]) -> None:
        """保存风险评估开关与 level→event 映射。

        Args:
            enabled: 是否启用风险评估。
            config: 风险评估配置，需包含 level_events。
        """
        self.enabled = enabled
        vehicle_classes = config.get(
            "vehicle_classes",
            ["car", "truck", "bus", "motorcycle", "bicycle"],
        )
        self.vehicle_classes = set(self._parse_string_list(vehicle_classes))
        self.level_events = self._parse_level_events(config.get("level_events"))

    def evaluate(
        self,
        objects: List[Object3D],
        warning_zones: List[Dict[str, object]],
    ) -> Dict[str, object]:
        """评估每个车辆目标的风险状态，并合并为 active_event。

        Args:
            objects: 3D 目标列表。
            warning_zones: 警戒区列表。

        Returns:
            含 risk_results 与 active_event 的字典。
        """
        empty: Dict[str, object] = {"risk_results": [], "active_event": None}
        if not self.enabled or not warning_zones:
            return empty

        vehicles = [
            object_3d for object_3d in objects if object_3d.class_name in self.vehicle_classes
        ]
        if not vehicles:
            return empty

        vehicle_xy = np.asarray(
            [vehicle.xyz[:2] for vehicle in vehicles],
            dtype=np.float32,
        )
        anchors = np.asarray(
            [zone["anchor_xy"] for zone in warning_zones],
            dtype=np.float32,
        )
        directions = np.asarray(
            [zone["direction_vector"] for zone in warning_zones],
            dtype=np.float32,
        )
        right_normals = np.asarray(
            [zone["right_normal"] for zone in warning_zones],
            dtype=np.float32,
        )
        heights = np.asarray([float(zone["h"]) for zone in warning_zones], dtype=np.float32)
        widths = np.asarray([float(zone["w"]) for zone in warning_zones], dtype=np.float32)

        relative = vehicle_xy[:, None, :] - anchors[None, :, :]
        forward_distance = np.sum(relative * directions[None, :, :], axis=2)
        lateral_distance = np.sum(relative * right_normals[None, :, :], axis=2)
        matched_matrix = (
            (forward_distance >= 0.0)
            & (forward_distance <= heights[None, :])
            & (np.abs(lateral_distance) <= 0.5 * widths[None, :])
        )

        risk_results: List[Dict[str, object]] = []
        for vehicle_index, vehicle in enumerate(vehicles):
            matched_indices = np.flatnonzero(matched_matrix[vehicle_index])
            if matched_indices.size == 0:
                continue

            matched_zones = [warning_zones[int(index)] for index in matched_indices]
            matched_levels = [
                float(zone.get("level_distance_m", zone["h"])) for zone in matched_zones
            ]
            matched_level_m = min(matched_levels)
            event = self._event_for_level(matched_level_m)
            if event is None:
                continue

            risk_results.append(
                {
                    "det_id": vehicle.det_id,
                    "view_name": vehicle.view_name,
                    "class_name": vehicle.class_name,
                    "xyz": vehicle.xyz.astype(np.float32, copy=False).tolist(),
                    "risk_level": "warning",
                    "matched_level_m": matched_level_m,
                    "event_status": event["event_status"],
                    "event_type": event["event_type"],
                    "event_desc": event["event_desc"],
                    "matched_zone_count": len(matched_zones),
                    "matched_frontier_det_ids": [
                        int(zone["frontier_det_id"]) for zone in matched_zones
                    ],
                    "matched_zone_names": [str(zone["zone_name"]) for zone in matched_zones],
                    "matched_zone_levels": matched_levels,
                }
            )

        return {
            "risk_results": risk_results,
            "active_event": self._build_active_event(risk_results),
        }

    def _parse_level_events(self, value: object) -> List[Dict[str, object]]:
        """解析 config 中 level_m → RSI 事件映射。"""
        if not isinstance(value, list) or not value:
            raise ValueError("risk.level_events 必须为非空列表。")

        level_events: List[Dict[str, object]] = []
        for item in value:
            if not isinstance(item, dict):
                raise ValueError("risk.level_events 每项必须为 dict。")
            level_events.append(
                {
                    "level_m": float(item["level_m"]),
                    "event_type": int(item["event_type"]),
                    "event_status": int(item.get("event_status", 3)),
                    "event_desc": str(item.get("event_desc", "")),
                }
            )
        return sorted(level_events, key=lambda entry: float(entry["level_m"]))

    def _event_for_level(self, level_m: float) -> Optional[Dict[str, object]]:
        """按 level_m 查表返回事件配置。"""
        for event in self.level_events:
            if abs(float(event["level_m"]) - level_m) < 1e-3:
                return event
        return None

    def _build_active_event(
        self,
        risk_results: List[Dict[str, object]],
    ) -> Optional[Dict[str, object]]:
        """多车风险时取最危险档位作为本帧发送事件。"""
        if not risk_results:
            return None

        best = min(
            risk_results,
            key=lambda item: (float(item["matched_level_m"]), int(item["event_type"])),
        )
        return {
            "event_status": int(best["event_status"]),
            "event_type": int(best["event_type"]),
            "event_desc": str(best["event_desc"]),
            "matched_level_m": float(best["matched_level_m"]),
            "source_det_id": int(best["det_id"]),
        }

    def _parse_string_list(self, value: object) -> List[str]:
        """解析字符串列表配置。"""
        if not isinstance(value, list):
            return []
        return [str(item) for item in value]
