"""基于图像框底边中心锚点的纯图像 3D 定位。"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from roadside_risk.calibration.wuxi_registry import WuxiCalibRegistry
from roadside_risk.domain.models import Detection2D, Object3D, ViewInput

# flat 轴序与 build_bev_v6 / WuxiCalibRegistry 一致：
# flat[0]=Fx 高度, flat[1]=Fy 横向, flat[2]=Fz 纵向。
_FLAT_GROUND_AXIS = 0


class ImageAnchorLocalizer:
    """将 2D 检测框底边中心点反投影到 flat 地面并统一到 BEV。"""

    def __init__(
        self,
        ground_fx: float = 0.0,
        clip_to_image: bool = True,
        parallel_epsilon: float = 1e-6,
    ) -> None:
        """保存地面平面参数和数值稳定性阈值。

        Args:
            ground_fx: flat 坐标系 Fx（高度轴）上的地面高度，默认 0。
            clip_to_image: 是否将锚点裁剪到图像边界内。
            parallel_epsilon: 射线与地面近似平行时的阈值。
        """
        self.ground_fx = float(ground_fx)
        self.clip_to_image = bool(clip_to_image)
        self.parallel_epsilon = float(parallel_epsilon)
        self._cached_params: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def localize_batch(
        self,
        view_inputs: List[ViewInput],
        detections_by_view: List[List[Detection2D]],
        image_shapes: List[Tuple[int, int]],
        registry: WuxiCalibRegistry,
    ) -> Tuple[List[Object3D], List[np.ndarray], List[np.ndarray]]:
        """批量将多视角 2D 检测转换为统一 BEV 下的目标点。

        Args:
            view_inputs: 当前帧的多视角输入。
            detections_by_view: 每个视角的 2D 检测结果。
            image_shapes: 每个视角的图像尺寸 `(height, width)`。
            registry: 无锡标定注册表。

        Returns:
            三元组 `(objects, anchor_uv_by_view, anchor_det_ids_by_view)`。
        """
        objects: List[Object3D] = []
        anchor_uv_by_view: List[np.ndarray] = []
        anchor_det_ids_by_view: List[np.ndarray] = []

        for view_input, detections, image_shape in zip(
            view_inputs,
            detections_by_view,
            image_shapes,
        ):
            anchor_uv_list: List[np.ndarray] = []
            anchor_det_id_list: List[int] = []
            for detection in detections:
                anchor_uv = self._bbox_bottom_center(
                    detection.bbox_xyxy,
                    image_shape=image_shape,
                )
                if anchor_uv is None:
                    continue

                point_flat = self._pixel_to_ground_flat(
                    anchor_uv=anchor_uv,
                    view_name=view_input.view_name,
                    registry=registry,
                )
                if point_flat is None:
                    continue

                point_bev = registry.flat_to_world_bev(
                    point_flat.reshape(1, 3),
                    view_input.view_name,
                )[0]
                objects.append(
                    Object3D(
                        det_id=detection.det_id,
                        view_name=detection.view_name,
                        class_name=detection.class_name,
                        score=detection.score,
                        xyz=point_bev.astype(np.float32, copy=False),
                        voxel_count=1,
                        has_lidar_support=False,
                    )
                )
                anchor_uv_list.append(np.rint(anchor_uv).astype(np.int32, copy=False))
                anchor_det_id_list.append(int(detection.det_id))

            anchor_uv_by_view.append(self._stack_uv(anchor_uv_list))
            anchor_det_ids_by_view.append(
                np.asarray(anchor_det_id_list, dtype=np.int32)
                if anchor_det_id_list
                else np.empty(0, dtype=np.int32)
            )

        return objects, anchor_uv_by_view, anchor_det_ids_by_view

    def _bbox_bottom_center(
        self,
        bbox_xyxy: np.ndarray,
        image_shape: Tuple[int, int],
    ) -> Optional[np.ndarray]:
        """从 bbox 提取底边中心锚点。"""
        if bbox_xyxy.shape[0] < 4:
            return None
        height, width = image_shape
        x1, y1, x2, y2 = bbox_xyxy[:4].astype(np.float64, copy=False)
        if x2 <= x1 or y2 <= y1:
            return None

        anchor_uv = np.asarray([(x1 + x2) * 0.5, y2], dtype=np.float64)
        if not self.clip_to_image:
            return anchor_uv

        anchor_uv[0] = np.clip(anchor_uv[0], 0.0, max(float(width - 1), 0.0))
        anchor_uv[1] = np.clip(anchor_uv[1], 0.0, max(float(height - 1), 0.0))
        return anchor_uv

    def _pixel_to_ground_flat(
        self,
        anchor_uv: np.ndarray,
        view_name: str,
        registry: WuxiCalibRegistry,
    ) -> Optional[np.ndarray]:
        """将单个像素锚点反投影到 flat 坐标系地面平面。"""
        intrinsics_inv, rotation_cam_to_flat, camera_center_flat = self._view_params(
            view_name,
            registry,
        )
        pixel_h = np.asarray([anchor_uv[0], anchor_uv[1], 1.0], dtype=np.float64)
        ray_cam = intrinsics_inv @ pixel_h
        ray_dir_flat = rotation_cam_to_flat @ ray_cam
        denominator = float(ray_dir_flat[_FLAT_GROUND_AXIS])
        if abs(denominator) <= self.parallel_epsilon:
            return None

        camera_height = float(camera_center_flat[_FLAT_GROUND_AXIS])
        scale = (self.ground_fx - camera_height) / denominator
        if scale <= 0.0:
            return None

        point_flat = camera_center_flat + scale * ray_dir_flat
        point_flat[_FLAT_GROUND_AXIS] = self.ground_fx
        return point_flat.astype(np.float32, copy=False)

    def _view_params(
        self,
        view_name: str,
        registry: WuxiCalibRegistry,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """按视角缓存反投影所需矩阵。"""
        cached = self._cached_params.get(view_name)
        if cached is not None:
            return cached

        view_calib = registry.views[view_name]
        intrinsics_inv = np.linalg.inv(view_calib.K.astype(np.float64, copy=False))
        rotation_flat_to_cam = view_calib.T_ext[:3, :3].astype(np.float64, copy=False)
        translation_flat_to_cam = view_calib.T_ext[:3, 3].astype(np.float64, copy=False)
        rotation_cam_to_flat = rotation_flat_to_cam.T
        camera_center_flat = -(rotation_cam_to_flat @ translation_flat_to_cam)
        cached = (
            intrinsics_inv,
            rotation_cam_to_flat,
            camera_center_flat,
        )
        self._cached_params[view_name] = cached
        return cached

    def _stack_uv(self, uv_list: List[np.ndarray]) -> np.ndarray:
        """将锚点列表拼接为图像坐标数组。"""
        if not uv_list:
            return np.empty((0, 2), dtype=np.int32)
        return np.stack(uv_list, axis=0).astype(np.int32, copy=False)
