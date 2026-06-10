"""前沿行人提取器。"""

from typing import Dict, List, Tuple

import numpy as np

from roadside_risk.domain.models import Object3D
from roadside_risk.scene.zone_manager import ZoneManager


class PedestrianFrontierExtractor:
    """根据 BEV 场景先验提取外侧或前沿行人摘要。"""

    def __init__(self, config: Dict[str, object]) -> None:
        """保存前沿提取配置。"""
        self.enabled = bool(config.get("enabled", False))

        self.active_locations = set(
            self._parse_string_list(config.get("active_locations", []))
        )

        self.longitudinal_bin_size = float(
            config.get("longitudinal_bin_size", 8.0)
        )

        # 新增：横向分组宽度。
        # 建议设置为接近单车道宽度，例如 3.0 到 3.5 米。
        self.lateral_bin_size = float(
            config.get("lateral_bin_size", 3.5)
        )

        # 新增：每个 location 最多保留多少个前沿行人。
        # 防止极端情况下输出过多，影响后续风险判断速度。
        self.max_frontier_per_location = int(
            config.get("max_frontier_per_location", 20)
        )

    def extract(
        self,
        objects: List[Object3D],
        zone_manager: ZoneManager,
    ) -> List[Dict[str, object]]:
        """从 3D 目标中提取前沿行人信息。"""
        if not self.enabled:
            return []

        if not objects:
            return []

        # 原来是 Dict[str, Dict[int, Dict[str, object]]]
        # 现在 key 改成 (纵向 bin, 横向 bin)
        grouped: Dict[str, Dict[Tuple[int, int], Dict[str, object]]] = {}

        # 提前取局部变量，减少循环里的属性访问开销。
        use_active_filter = bool(self.active_locations)
        longitudinal_bin_size = self.longitudinal_bin_size
        lateral_bin_size = self.lateral_bin_size

        for object_3d in objects:
            # 只处理行人。
            if object_3d.class_name != "person":
                continue

            # 没有 zone 的目标跳过。
            if object_3d.zone_name is None:
                continue

            # 如果设置了 active_locations，只处理指定区域。
            if use_active_filter and object_3d.zone_name not in self.active_locations:
                continue

            location_name = str(object_3d.zone_name)

            direction_name = zone_manager.get_direction_name_for_zone(
                object_3d.zone_name
            )

            direction_vector = zone_manager.get_zone_direction_vector(
                object_3d.zone_name
            )

            if direction_vector is None:
                continue

            direction_vector = direction_vector.astype(np.float32, copy=False)
            point_xy = object_3d.xyz[:2].astype(np.float32, copy=False)

            # 纵向坐标：沿车道方向的投影。
            # 这里不用 np.dot，直接乘加，减少一点小开销。
            longitudinal = float(
                point_xy[0] * direction_vector[0]
                + point_xy[1] * direction_vector[1]
            )

            # 横向坐标：沿车道右法向量的投影。
            # right_normal = [dy, -dx]
            right_normal_x = float(direction_vector[1])
            right_normal_y = float(-direction_vector[0])

            lateral = float(
                point_xy[0] * right_normal_x
                + point_xy[1] * right_normal_y
            )

            longitudinal_bin_index = 0
            if longitudinal_bin_size > 1e-6:
                longitudinal_bin_index = int(
                    np.floor(longitudinal / longitudinal_bin_size)
                )

            lateral_bin_index = 0
            if lateral_bin_size > 1e-6:
                lateral_bin_index = int(
                    np.floor(lateral / lateral_bin_size)
                )

            # 仍然复用原来的外侧得分逻辑。
            lateral_score = self._lateral_score_from_lateral(
                lateral,
                location_name,
            )

            location_groups = grouped.setdefault(location_name, {})

            # 关键修改：
            # 原来只用 longitudinal_bin_index。
            # 现在用 longitudinal_bin_index + lateral_bin_index。
            cell_key = (longitudinal_bin_index, lateral_bin_index)

            current = location_groups.get(cell_key)

            # 同一个二维 cell 内，仍然只保留最外侧的一个行人。
            if current is None or lateral_score > float(current["lateral_score"]):
                location_groups[cell_key] = {
                    "det_id": object_3d.det_id,
                    "view_name": object_3d.view_name,
                    "class_name": object_3d.class_name,
                    "score": object_3d.score,
                    "xyz": object_3d.xyz.astype(np.float32, copy=False).tolist(),
                    "zone_name": location_name,
                    "direction_name": direction_name,
                    "direction_vector": direction_vector.tolist(),

                    # 保留原字段名，避免影响后续代码。
                    "bin_index": longitudinal_bin_index,

                    # 新增字段：横向 bin。
                    "lateral_bin_index": lateral_bin_index,

                    # 新增字段：横向投影值，方便 debug 和可视化。
                    "lateral": lateral,

                    "lateral_score": lateral_score,
                    "voxel_count": object_3d.voxel_count,
                }

        frontier_summaries: List[Dict[str, object]] = []

        for location_groups in grouped.values():
            ordered = sorted(
                location_groups.values(),
                key=lambda item: (
                    int(item["bin_index"]),
                    int(item["lateral_bin_index"]),
                ),
            )

            # 防止极端情况下一个区域输出太多行人。
            if self.max_frontier_per_location > 0:
                ordered = ordered[:self.max_frontier_per_location]

            frontier_summaries.extend(ordered)

        return frontier_summaries

    def _lateral_score_from_lateral(
        self,
        lateral: float,
        location_name: str,
    ) -> float:
        """根据横向投影计算外侧得分。"""
        if location_name.endswith("left"):
            return -lateral
        return lateral

    def _parse_string_list(self, value: object) -> List[str]:
        """解析字符串列表配置。"""
        if not isinstance(value, list):
            return []

        return [str(item) for item in value]