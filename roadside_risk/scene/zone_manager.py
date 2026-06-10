"""BEV 区域管理器。"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from roadside_risk.domain.models import Object3D


class ZoneManager:
    """根据场景先验为 3D 目标分配 BEV 区域。"""

    def __init__(self, scene_config: Dict[str, object]) -> None:
        """保存场景区域配置路径。

        Args:
            scene_config: 场景配置字典。
        """
        self.scene_config = scene_config
        self.default_locations_by_view = self._parse_nested_mapping(
            scene_config.get("default_locations_by_view", {})
        )
        self.lane_directions = self._parse_lane_directions(
            scene_config.get("lane_directions", {})
        )
        self.location_direction_mapping = self._parse_string_mapping(
            scene_config.get("location_direction_mapping", {})
        )
        self.zone_polygons = self._parse_zone_polygons(scene_config.get("zone_polygons", {}))
        self.zone_direction_vectors: Dict[str, np.ndarray] = {}
        self.zone_right_normals: Dict[str, np.ndarray] = {}
        self._build_zone_direction_cache()
        self.zone_map, self.zone_map_min_xy, self.zone_map_resolution, self.zone_names = (
            self._build_zone_map()
        )

    def assign_zone(self, objects: List[Object3D]) -> List[Object3D]:
        """为目标写入所属场景区域名称。

        Args:
            objects: 3D 目标列表。

        Returns:
            已写入 `zone_name` 的目标列表。
        """
        if not objects:
            return objects

        if self.zone_map is None or self.zone_map_min_xy is None:
            for object_3d in objects:
                object_3d.zone_name = self._infer_location(object_3d)
            return objects

        xy = np.asarray([object_3d.xyz[:2] for object_3d in objects], dtype=np.float32)
        indices = np.floor((xy - self.zone_map_min_xy) / self.zone_map_resolution).astype(
            np.int32,
            copy=False,
        )
        grid_w, grid_h = int(self.zone_map.shape[0]), int(self.zone_map.shape[1])
        in_bounds = (
            (indices[:, 0] >= 0)
            & (indices[:, 0] < grid_w)
            & (indices[:, 1] >= 0)
            & (indices[:, 1] < grid_h)
        )
        cell = np.full(xy.shape[0], -1, dtype=np.int32)
        if np.any(in_bounds):
            cell[in_bounds] = self.zone_map[
                indices[in_bounds, 0],
                indices[in_bounds, 1],
            ].astype(np.int32, copy=False)

        zone_arr = np.asarray(self.zone_names, dtype=object)
        hit = in_bounds & (cell >= 0)
        for idx, object_3d in enumerate(objects):
            if hit[idx]:
                object_3d.zone_name = str(zone_arr[int(cell[idx])])
            else:
                object_3d.zone_name = self._infer_location_after_map_miss(object_3d)
        return objects

    def get_direction_name_for_zone(self, zone_name: Optional[str]) -> Optional[str]:
        """根据区域名称获取对应的方向名称。"""
        if zone_name is None:
            return None
        return self.location_direction_mapping.get(zone_name)

    def get_direction_vector(self, direction_name: Optional[str]) -> Optional[np.ndarray]:
        """根据方向名称获取单位方向向量。"""
        if direction_name is None:
            return None
        return self.lane_directions.get(direction_name)

    def get_zone_direction_vector(self, zone_name: Optional[str]) -> Optional[np.ndarray]:
        """根据区域名称直接获取方向向量，避免重复两级字典查询。"""
        if zone_name is None:
            return None
        return self.zone_direction_vectors.get(zone_name)

    def _infer_location(self, object_3d: Object3D) -> str:
        """推断目标所属区域。"""
        point_xy = object_3d.xyz[:2].astype(np.float32, copy=False)
        polygon_zone = self._lookup_zone_map(point_xy)
        if polygon_zone is None:
            polygon_zone = self._match_polygon_zone(point_xy)
        if polygon_zone is not None:
            return polygon_zone

        return self._default_zone_for_object(object_3d)

    def _infer_location_after_map_miss(self, object_3d: Object3D) -> str:
        """栅格未命中时：仅用多边形与默认先验推断区域（不再查 zone_map）。"""
        point_xy = object_3d.xyz[:2].astype(np.float32, copy=False)
        polygon_zone = self._match_polygon_zone(point_xy)
        if polygon_zone is not None:
            return polygon_zone
        return self._default_zone_for_object(object_3d)

    def _default_zone_for_object(self, object_3d: Object3D) -> str:
        """按视角配置返回默认区域名。"""
        view_mapping = self.default_locations_by_view.get(object_3d.view_name, {})
        if object_3d.class_name in view_mapping:
            return view_mapping[object_3d.class_name]
        if "default" in view_mapping:
            return view_mapping["default"]
        return "unknown"

    def _match_polygon_zone(self, point_xy: np.ndarray) -> Optional[str]:
        """基于多边形配置匹配区域名称。"""
        for zone_name, polygon in self.zone_polygons.items():
            if self._point_in_polygon(point_xy, polygon):
                return zone_name
        return None

    def _lookup_zone_map(self, point_xy: np.ndarray) -> Optional[str]:
        """使用 BEV zone map O(1) 查询区域名称。"""
        if self.zone_map is None or self.zone_map_min_xy is None:
            return None
        indices = np.floor((point_xy - self.zone_map_min_xy) / self.zone_map_resolution).astype(
            np.int32,
            copy=False,
        )
        if (
            indices[0] < 0
            or indices[1] < 0
            or indices[0] >= self.zone_map.shape[0]
            or indices[1] >= self.zone_map.shape[1]
        ):
            return None
        zone_index = int(self.zone_map[indices[0], indices[1]])
        if zone_index < 0:
            return None
        return self.zone_names[zone_index]

    def _parse_nested_mapping(self, value: object) -> Dict[str, Dict[str, str]]:
        """解析按视角分组的默认区域映射。"""
        if not isinstance(value, dict):
            return {}

        parsed: Dict[str, Dict[str, str]] = {}
        for view_name, class_mapping in value.items():
            if not isinstance(class_mapping, dict):
                continue
            parsed[str(view_name)] = {
                str(class_name): str(location_name)
                for class_name, location_name in class_mapping.items()
            }
        return parsed

    def _parse_string_mapping(self, value: object) -> Dict[str, str]:
        """解析字符串映射配置。"""
        if not isinstance(value, dict):
            return {}
        return {str(key): str(item) for key, item in value.items()}

    def _parse_lane_directions(self, value: object) -> Dict[str, np.ndarray]:
        """解析方向向量配置并归一化。"""
        if not isinstance(value, dict):
            return {}

        directions: Dict[str, np.ndarray] = {}
        for name, vector in value.items():
            if not isinstance(vector, list) or len(vector) != 2:
                continue
            direction = np.asarray(vector, dtype=np.float32)
            norm = float(np.linalg.norm(direction))
            if norm <= 1e-6:
                continue
            directions[str(name)] = direction / norm
        return directions

    def _parse_zone_polygons(self, value: object) -> Dict[str, np.ndarray]:
        """解析多边形区域配置。"""
        if not isinstance(value, dict):
            return {}

        polygons: Dict[str, np.ndarray] = {}
        for zone_name, polygon in value.items():
            if not isinstance(polygon, list) or len(polygon) < 3:
                continue
            polygon_array = np.asarray(polygon, dtype=np.float32)
            if polygon_array.ndim != 2 or polygon_array.shape[1] != 2:
                continue
            polygons[str(zone_name)] = polygon_array
        return polygons

    def _build_zone_direction_cache(self) -> None:
        """预计算 zone -> direction / right_normal。"""
        for zone_name, direction_name in self.location_direction_mapping.items():
            direction = self.lane_directions.get(direction_name)
            if direction is None:
                continue
            self.zone_direction_vectors[zone_name] = direction
            self.zone_right_normals[zone_name] = np.asarray(
                [direction[1], -direction[0]],
                dtype=np.float32,
            )

    def _build_zone_map(
        self,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float, List[str]]:
        """把 zone polygons 栅格化成 BEV zone map。"""
        
        if not self.zone_polygons:
            return None, None, 0.0, []

        resolution = float(self.scene_config.get("zone_map_resolution", 0.2))
        if resolution <= 0.0:
            raise ValueError("scene.zone_map_resolution 必须为正数。")

        roi_xy = self.scene_config.get("zone_map_roi_xy")
        if isinstance(roi_xy, list) and len(roi_xy) == 4:
            min_x, max_x, min_y, max_y = [float(value) for value in roi_xy]
        else:
            all_points = np.concatenate(list(self.zone_polygons.values()), axis=0)
            min_x = float(np.min(all_points[:, 0]))
            max_x = float(np.max(all_points[:, 0]))
            min_y = float(np.min(all_points[:, 1]))
            max_y = float(np.max(all_points[:, 1]))

        width = int(np.ceil((max_x - min_x) / resolution))
        height = int(np.ceil((max_y - min_y) / resolution))
        if width <= 0 or height <= 0:
            raise ValueError("scene.zone_map_roi_xy 范围非法。")

        min_xy = np.asarray([min_x, min_y], dtype=np.float32)
        x_coords = min_x + (np.arange(width, dtype=np.float32) + 0.5) * resolution
        y_coords = min_y + (np.arange(height, dtype=np.float32) + 0.5) * resolution
        grid_x, grid_y = np.meshgrid(x_coords, y_coords, indexing="ij")
        points_xy = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)

        zone_map = np.full((width, height), -1, dtype=np.int16)
        zone_names = list(self.zone_polygons.keys())
        for zone_index, zone_name in enumerate(zone_names):
            inside = self._points_in_polygon(points_xy, self.zone_polygons[zone_name])
            zone_map.ravel()[inside] = zone_index
        return zone_map, min_xy, resolution, zone_names

    def _point_in_polygon(self, point_xy: np.ndarray, polygon_xy: np.ndarray) -> bool:
        """使用射线法判断点是否在多边形内。"""
        x_coord = float(point_xy[0])
        y_coord = float(point_xy[1])
        inside = False
        point_count = polygon_xy.shape[0]
        for index in range(point_count):
            x1, y1 = polygon_xy[index]
            x2, y2 = polygon_xy[(index + 1) % point_count]
            intersects = ((y1 > y_coord) != (y2 > y_coord)) and (
                x_coord < (x2 - x1) * (y_coord - y1) / (y2 - y1 + 1e-6) + x1
            )
            if intersects:
                inside = not inside
        return inside

    def _points_in_polygon(self, points_xy: np.ndarray, polygon_xy: np.ndarray) -> np.ndarray:
        """向量化射线法判断多个点是否在多边形内。"""
        x_coords = points_xy[:, 0]
        y_coords = points_xy[:, 1]
        inside = np.zeros(points_xy.shape[0], dtype=bool)
        point_count = polygon_xy.shape[0]
        for index in range(point_count):
            x1, y1 = polygon_xy[index]
            x2, y2 = polygon_xy[(index + 1) % point_count]
            intersects = ((y1 > y_coords) != (y2 > y_coords)) & (
                x_coords < (x2 - x1) * (y_coords - y1) / (y2 - y1 + 1e-6) + x1
            )
            inside ^= intersects
        return inside

