"""跨视角同类目标去重。"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Sequence, Tuple

import numpy as np

from roadside_risk.domain.models import Object3D


class CrossViewObjectDeduplicator:
    """基于 BEV 距离做跨视角、同 zone 同类目标的一对一去重。"""

    def __init__(self, config: Dict[str, object]) -> None:
        """保存去重开关和各类别距离阈值。"""
        self.enabled = bool(config.get("enabled", False))
        threshold_cfg = config.get("distance_threshold_m", {})
        self.distance_threshold_m = {
            str(key): float(value) for key, value in threshold_cfg.items()
        }

    def deduplicate(self, objects: Sequence[Object3D]) -> List[Object3D]:
        """对不同视角、同 zone、同类别、近距离目标做一对一去重。"""
        if not self.enabled or len(objects) < 2:
            return list(objects)

        grouped: Dict[str, List[int]] = {}
        for index, object_3d in enumerate(objects):
            grouped.setdefault(object_3d.class_name, []).append(index)

        matched_indices = set()
        merged_objects: List[Object3D] = []

        for class_name, indices in grouped.items():
            threshold = self._threshold_for_class(class_name)
            threshold_sq = threshold * threshold
            candidates: List[Tuple[float, int, int]] = []

            for left_pos, left_index in enumerate(indices):
                left_object = objects[left_index]
                left_xy = left_object.xyz[:2]
                for right_index in indices[left_pos + 1 :]:
                    right_object = objects[right_index]
                    if not self._can_merge_cross_view(left_object, right_object):
                        continue
                    delta = left_xy - right_object.xyz[:2]
                    distance_sq = float(delta[0] * delta[0] + delta[1] * delta[1])
                    if distance_sq <= threshold_sq:
                        candidates.append((distance_sq, left_index, right_index))

            candidates.sort(key=lambda item: item[0])
            for _, left_index, right_index in candidates:
                if left_index in matched_indices or right_index in matched_indices:
                    continue
                matched_indices.add(left_index)
                matched_indices.add(right_index)
                merged_objects.append(
                    self._merge_pair(objects[left_index], objects[right_index])
                )

        deduplicated_objects: List[Object3D] = []
        for index, object_3d in enumerate(objects):
            if index not in matched_indices:
                deduplicated_objects.append(object_3d)
        deduplicated_objects.extend(merged_objects)
        return deduplicated_objects

    @staticmethod
    def _can_merge_cross_view(first: Object3D, second: Object3D) -> bool:
        """仅允许不同视角、且均已分配相同 scene zone 的目标配对去重。"""
        if first.view_name == second.view_name:
            return False
        if first.zone_name is None or second.zone_name is None:
            return False
        return first.zone_name == second.zone_name

    def _merge_pair(self, first: Object3D, second: Object3D) -> Object3D:
        """把一对重复目标融合为一个目标，保留共同 zone。"""
        primary = first if first.score >= second.score else second
        merged_xyz = (
            first.xyz[:3].astype(np.float32, copy=False)
            + second.xyz[:3].astype(np.float32, copy=False)
        ) * 0.5
        return replace(
            primary,
            xyz=merged_xyz.astype(np.float32, copy=False),
            has_lidar_support=first.has_lidar_support or second.has_lidar_support,
            zone_name=first.zone_name,
        )

    def _threshold_for_class(self, class_name: str) -> float:
        """读取类别对应的去重距离阈值。"""
        return float(self.distance_threshold_m.get(class_name, self.distance_threshold_m["default"]))
