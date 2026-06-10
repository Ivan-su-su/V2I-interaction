"""投影体素聚合器。"""

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from roadside_risk.calibration.projector import Projector
from roadside_risk.domain.models import Detection2D, Object3D, ViewInput


class ProjectedVoxelAggregator:
    """通过投影点直接匹配 2D bbox，并按检测 ID 聚合 3D 位置。"""

    def __init__(
        self,
        min_voxel_count: Dict[str, int],
        aggregation: str = "mean",
    ) -> None:
        """保存最小体素数阈值和聚合方式。

        Args:
            min_voxel_count: 各类别最小体素数阈值，可包含 `default`。
            aggregation: 聚合方式，首版仅支持 `mean`。

        Raises:
            ValueError: 聚合方式不支持。
        """
        if aggregation != "mean":
            raise ValueError("ProjectedVoxelAggregator 首版仅支持 mean 聚合。")
        self.min_voxel_count = min_voxel_count
        self.aggregation = aggregation

    def aggregate(
        self,
        detections: List[Detection2D],
        uv: np.ndarray,
        xyz: np.ndarray,
        image_shape: Tuple[int, int],
    ) -> Tuple[List[Object3D], np.ndarray]:
        """根据投影像素与 2D bbox 的匹配关系生成 3D 目标。

        Args:
            detections: 单视角 2D 检测结果。
            uv: shape 为 `[K, 2]` 的投影像素，列顺序 `[u, v]`。
            xyz: shape 为 `[K, 3]` 的投影像素对应 LiDAR 坐标。
            image_shape: 图像形状 `(height, width)`，用于 bbox 裁剪。

        Returns:
            有足够 LiDAR 支撑的 3D 目标列表，以及每个 uv 匹配到的 det_id。

        Raises:
            ValueError: 输入数组形状非法。
        """
        det_ids_for_uv = np.full(uv.shape[0], -1, dtype=np.int32)
        if not detections or uv.shape[0] == 0:
            return [], det_ids_for_uv

        boxes, scores, det_ids = self._build_detection_arrays(detections, image_shape)
        if boxes.shape[0] == 0:
            return [], det_ids_for_uv

        u = uv[:, 0].astype(np.int32, copy=False)
        v = uv[:, 1].astype(np.int32, copy=False)
        self._match_uv_to_boxes(u, v, boxes, scores, det_ids, det_ids_for_uv)
        valid = det_ids_for_uv >= 0
        if not np.any(valid):
            return [], det_ids_for_uv

        valid_ids = det_ids_for_uv[valid].astype(np.int64, copy=False)
        valid_xyz = xyz[valid, :3].astype(np.float32, copy=False)
        max_det_id = max(max(detection.det_id for detection in detections), int(valid_ids.max()))
        minlength = max_det_id + 1

        counts = np.bincount(valid_ids, minlength=minlength)
        x_sum = np.bincount(valid_ids, weights=valid_xyz[:, 0], minlength=minlength)
        y_sum = np.bincount(valid_ids, weights=valid_xyz[:, 1], minlength=minlength)
        z_sum = np.bincount(valid_ids, weights=valid_xyz[:, 2], minlength=minlength)

        objects: List[Object3D] = []
        for detection in detections:
            det_id = detection.det_id
            count = int(counts[det_id]) if det_id < counts.shape[0] else 0
            min_count = self._min_count_for_class(detection.class_name)
            if count < min_count:
                continue

            mean_xyz = np.asarray(
                [
                    x_sum[det_id] / count,
                    y_sum[det_id] / count,
                    z_sum[det_id] / count,
                ],
                dtype=np.float32,
            )
            objects.append(
                Object3D(
                    det_id=det_id,
                    view_name=detection.view_name,
                    class_name=detection.class_name,
                    score=detection.score,
                    xyz=mean_xyz,
                    voxel_count=count,
                    has_lidar_support=True,
                )
            )

        return objects, det_ids_for_uv

    def aggregate_batch(
        self,
        detections_by_view: List[List[Detection2D]],
        uv: np.ndarray,
        xyz: np.ndarray,
        point_view_indices: np.ndarray,
        image_shapes: List[Tuple[int, int]],
    ) -> Tuple[List[List[Object3D]], List[np.ndarray]]:
        """批量匹配多视角投影点和 bbox，并按视角返回 3D 目标。"""
        det_ids_for_uv = np.full(uv.shape[0], -1, dtype=np.int32)
        if uv.shape[0] == 0 or not detections_by_view:
            return [[] for _ in detections_by_view], self._split_det_ids(
                det_ids_for_uv,
                point_view_indices,
                len(detections_by_view),
            )

        boxes, scores, global_det_ids, flat_detections, det_view_indices = (
            self._build_batch_detection_arrays(detections_by_view, image_shapes)
        )
        if boxes.shape[0] == 0:
            return [[] for _ in detections_by_view], self._split_det_ids(
                det_ids_for_uv,
                point_view_indices,
                len(detections_by_view),
            )

        self._match_uv_to_boxes_batch(
            uv[:, 0].astype(np.int32, copy=False),
            uv[:, 1].astype(np.int32, copy=False),
            point_view_indices.astype(np.int32, copy=False),
            boxes,
            scores,
            global_det_ids,
            det_view_indices,
            det_ids_for_uv,
        )
        valid = det_ids_for_uv >= 0
        if not np.any(valid):
            return [[] for _ in detections_by_view], self._split_det_ids(
                det_ids_for_uv,
                point_view_indices,
                len(detections_by_view),
            )

        valid_ids = det_ids_for_uv[valid].astype(np.int64, copy=False)
        valid_xyz = xyz[valid, :3].astype(np.float32, copy=False)
        minlength = len(flat_detections)
        counts = np.bincount(valid_ids, minlength=minlength)
        x_sum = np.bincount(valid_ids, weights=valid_xyz[:, 0], minlength=minlength)
        y_sum = np.bincount(valid_ids, weights=valid_xyz[:, 1], minlength=minlength)
        z_sum = np.bincount(valid_ids, weights=valid_xyz[:, 2], minlength=minlength)

        objects_by_view: List[List[Object3D]] = [[] for _ in detections_by_view]
        for global_det_id, detection in enumerate(flat_detections):
            count = int(counts[global_det_id])
            if count < self._min_count_for_class(detection.class_name):
                continue
            mean_xyz = np.asarray(
                [
                    x_sum[global_det_id] / count,
                    y_sum[global_det_id] / count,
                    z_sum[global_det_id] / count,
                ],
                dtype=np.float32,
            )
            view_index = int(det_view_indices[global_det_id])
            objects_by_view[view_index].append(
                Object3D(
                    det_id=detection.det_id,
                    view_name=detection.view_name,
                    class_name=detection.class_name,
                    score=detection.score,
                    xyz=mean_xyz,
                    voxel_count=count,
                    has_lidar_support=True,
                )
            )

        det_ids_for_uv_local = np.full_like(det_ids_for_uv, -1)
        valid_global = det_ids_for_uv >= 0
        if np.any(valid_global):
            local_det_ids = np.asarray(
                [detection.det_id for detection in flat_detections],
                dtype=np.int32,
            )
            det_ids_for_uv_local[valid_global] = local_det_ids[det_ids_for_uv[valid_global]]
        return objects_by_view, self._split_det_ids(
            det_ids_for_uv_local,
            point_view_indices,
            len(detections_by_view),
        )

    def assign_voxels_by_id_map_priority(
        self,
        foreground_voxels: np.ndarray,
        view_inputs: List[ViewInput],
        image_shapes: List[Tuple[int, int]],
        id_maps: List[np.ndarray],
        get_projector: Callable[[str, Dict[str, object]], Projector],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """按视角优先级用 id_map 给统一 BEV voxel 绑定 detection。"""
        voxel_count = foreground_voxels.shape[0]
        assigned_view_indices = np.full(voxel_count, -1, dtype=np.int16)
        assigned_det_ids = np.full(voxel_count, -1, dtype=np.int16)
        if voxel_count == 0:
            return assigned_view_indices, assigned_det_ids

        remaining_mask = np.ones(voxel_count, dtype=bool)
        for view_index, (view_input, image_shape, id_map) in enumerate(
            zip(view_inputs, image_shapes, id_maps)
        ):
            remaining_indices = np.flatnonzero(remaining_mask)
            if remaining_indices.size == 0:
                break

            projector = get_projector(view_input.view_name, view_input.calib)
            uv, valid_original_indices = projector.project_voxels_with_indices(
                foreground_voxels[remaining_indices],
                remaining_indices,
                image_shape,
            )
            if uv.shape[0] == 0:
                continue

            det_ids = id_map[uv[:, 1], uv[:, 0]]
            matched = det_ids >= 0
            if not np.any(matched):
                continue

            hit_indices = valid_original_indices[matched]
            assigned_view_indices[hit_indices] = np.int16(view_index)
            assigned_det_ids[hit_indices] = det_ids[matched].astype(np.int16, copy=False)
            remaining_mask[hit_indices] = False

        return assigned_view_indices, assigned_det_ids

    def aggregate_assigned_voxels_to_objects(
        self,
        foreground_voxels: np.ndarray,
        assigned_view_indices: np.ndarray,
        assigned_det_ids: np.ndarray,
        batch_detections: List[List[Detection2D]],
    ) -> List[Object3D]:
        """把已绑定 detection 的 voxel 聚合成统一 BEV objects。"""
        valid = (assigned_view_indices >= 0) & (assigned_det_ids >= 0)
        if foreground_voxels.size == 0 or not np.any(valid):
            return []

        valid_views = assigned_view_indices[valid].astype(np.int64, copy=False)
        valid_det_ids = assigned_det_ids[valid].astype(np.int64, copy=False)
        valid_voxels = foreground_voxels[valid, :3].astype(np.float32, copy=False)
        det_id_base = int(valid_det_ids.max()) + 1
        group_keys = valid_views * det_id_base + valid_det_ids
        unique_keys, inverse = np.unique(group_keys, return_inverse=True)

        counts = np.bincount(inverse)
        x_sum = np.bincount(inverse, weights=valid_voxels[:, 0])
        y_sum = np.bincount(inverse, weights=valid_voxels[:, 1])
        z_sum = np.bincount(inverse, weights=valid_voxels[:, 2])

        objects: List[Object3D] = []
        for group_index, key in enumerate(unique_keys):
            view_index = int(key // det_id_base)
            det_id = int(key % det_id_base)
            detection = self._get_detection_by_id(batch_detections[view_index], det_id)
            if detection is None:
                continue

            count = int(counts[group_index])
            if count < self._min_count_for_class(detection.class_name):
                continue

            mean_xyz = np.asarray(
                [
                    x_sum[group_index] / count,
                    y_sum[group_index] / count,
                    z_sum[group_index] / count,
                ],
                dtype=np.float32,
            )
            objects.append(
                Object3D(
                    det_id=detection.det_id,
                    view_name=detection.view_name,
                    class_name=detection.class_name,
                    score=detection.score,
                    xyz=mean_xyz,
                    voxel_count=count,
                    has_lidar_support=True,
                )
            )
        return objects

    def _get_detection_by_id(
        self,
        detections: List[Detection2D],
        det_id: int,
    ) -> Optional[Detection2D]:
        """按 det_id 读取 detection，兼容 det_id 非连续的情况。"""
        if 0 <= det_id < len(detections) and detections[det_id].det_id == det_id:
            return detections[det_id]
        for detection in detections:
            if detection.det_id == det_id:
                return detection
        return None

    def _build_detection_arrays(
        self,
        detections: List[Detection2D],
        image_shape: Tuple[int, int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """把 detection 列表转换为 bbox 匹配所需的连续数组。"""
        height, width = image_shape
        raw_boxes = np.asarray(
            [detection.bbox_xyxy for detection in detections],
            dtype=np.float32,
        )
        boxes = np.empty(raw_boxes.shape, dtype=np.int32)
        boxes[:, 0] = np.clip(np.floor(raw_boxes[:, 0]), 0, width).astype(np.int32)
        boxes[:, 1] = np.clip(np.floor(raw_boxes[:, 1]), 0, height).astype(np.int32)
        boxes[:, 2] = np.clip(np.ceil(raw_boxes[:, 2]), 0, width).astype(np.int32)
        boxes[:, 3] = np.clip(np.ceil(raw_boxes[:, 3]), 0, height).astype(np.int32)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        scores = np.asarray([detection.score for detection in detections], dtype=np.float32)
        det_ids = np.asarray([detection.det_id for detection in detections], dtype=np.int32)
        return boxes[valid], scores[valid], det_ids[valid]

    def _build_batch_detection_arrays(
        self,
        detections_by_view: List[List[Detection2D]],
        image_shapes: List[Tuple[int, int]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Detection2D], np.ndarray]:
        """把多视角 detections 转成全帧匹配数组。"""
        boxes_list: List[np.ndarray] = []
        scores_list: List[np.ndarray] = []
        global_ids_list: List[np.ndarray] = []
        view_indices_list: List[np.ndarray] = []
        flat_detections: List[Detection2D] = []
        for view_index, detections in enumerate(detections_by_view):
            if not detections:
                continue
            boxes, scores, local_det_ids = self._build_detection_arrays(
                detections,
                image_shapes[view_index],
            )
            if boxes.shape[0] == 0:
                continue
            start = len(flat_detections)
            flat_detections.extend([detections[int(det_id)] for det_id in local_det_ids])
            boxes_list.append(boxes)
            scores_list.append(scores)
            global_ids_list.append(np.arange(start, start + boxes.shape[0], dtype=np.int32))
            view_indices_list.append(np.full(boxes.shape[0], view_index, dtype=np.int32))

        if not boxes_list:
            return (
                np.empty((0, 4), dtype=np.int32),
                np.empty(0, dtype=np.float32),
                np.empty(0, dtype=np.int32),
                [],
                np.empty(0, dtype=np.int32),
            )
        return (
            np.concatenate(boxes_list, axis=0),
            np.concatenate(scores_list, axis=0),
            np.concatenate(global_ids_list, axis=0),
            flat_detections,
            np.concatenate(view_indices_list, axis=0),
        )

    def _match_uv_to_boxes(
        self,
        u: np.ndarray,
        v: np.ndarray,
        boxes: np.ndarray,
        scores: np.ndarray,
        det_ids: np.ndarray,
        det_ids_for_uv: np.ndarray,
    ) -> None:
        """用分块矩阵化方式把投影点匹配到最高分 bbox。"""
        chunk_size = 65536
        order_bonus = np.arange(boxes.shape[0], dtype=np.float32) * 1e-7
        effective_scores = scores + order_bonus
        for start in range(0, u.shape[0], chunk_size):
            end = min(start + chunk_size, u.shape[0])
            u_chunk = u[start:end, None]
            v_chunk = v[start:end, None]
            inside = (
                (u_chunk >= boxes[None, :, 0])
                & (u_chunk < boxes[None, :, 2])
                & (v_chunk >= boxes[None, :, 1])
                & (v_chunk < boxes[None, :, 3])
            )
            if not np.any(inside):
                continue

            score_matrix = np.where(inside, effective_scores[None, :], -np.inf)
            best_indices = np.argmax(score_matrix, axis=1)
            best_scores = score_matrix[np.arange(end - start), best_indices]
            matched = np.isfinite(best_scores)
            if np.any(matched):
                chunk_det_ids = det_ids_for_uv[start:end]
                chunk_det_ids[matched] = det_ids[best_indices[matched]]

    def _match_uv_to_boxes_batch(
        self,
        u: np.ndarray,
        v: np.ndarray,
        point_view_indices: np.ndarray,
        boxes: np.ndarray,
        scores: np.ndarray,
        global_det_ids: np.ndarray,
        det_view_indices: np.ndarray,
        det_ids_for_uv: np.ndarray,
    ) -> None:
        """批量匹配多视角投影点，只允许同视角 bbox 命中。"""
        chunk_size = 65536
        order_bonus = np.arange(boxes.shape[0], dtype=np.float32) * 1e-7
        effective_scores = scores + order_bonus
        for start in range(0, u.shape[0], chunk_size):
            end = min(start + chunk_size, u.shape[0])
            u_chunk = u[start:end, None]
            v_chunk = v[start:end, None]
            view_chunk = point_view_indices[start:end, None]
            inside = (
                (view_chunk == det_view_indices[None, :])
                & (u_chunk >= boxes[None, :, 0])
                & (u_chunk < boxes[None, :, 2])
                & (v_chunk >= boxes[None, :, 1])
                & (v_chunk < boxes[None, :, 3])
            )
            if not np.any(inside):
                continue
            score_matrix = np.where(inside, effective_scores[None, :], -np.inf)
            best_indices = np.argmax(score_matrix, axis=1)
            best_scores = score_matrix[np.arange(end - start), best_indices]
            matched = np.isfinite(best_scores)
            if np.any(matched):
                chunk_det_ids = det_ids_for_uv[start:end]
                chunk_det_ids[matched] = global_det_ids[best_indices[matched]]

    def _split_det_ids(
        self,
        det_ids_for_uv: np.ndarray,
        point_view_indices: np.ndarray,
        view_count: int,
    ) -> List[np.ndarray]:
        """按视角拆分 uv 对应的 det_id。"""
        return [
            det_ids_for_uv[point_view_indices == view_index]
            for view_index in range(view_count)
        ]

    def _min_count_for_class(self, class_name: str) -> int:
        """获取某个类别所需的最小体素数。"""
        if class_name in self.min_voxel_count:
            return int(self.min_voxel_count[class_name])

        vehicle_names = {"car", "truck", "bus", "motorcycle", "bicycle"}
        if class_name in vehicle_names and "vehicle" in self.min_voxel_count:
            return int(self.min_voxel_count["vehicle"])

        return int(self.min_voxel_count.get("default", 1))

