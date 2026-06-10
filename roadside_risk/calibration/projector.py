"""LiDAR 到图像平面的投影器。"""

from typing import Dict, Tuple

import numpy as np


class Projector:
    """根据相机-LiDAR 标定将 LiDAR 点投影到图像像素坐标。"""

    def __init__(self, calib: Dict[str, object]) -> None:
        """保存单视角标定参数。

        Args:
            calib: 标定字典，包含 `cam_K`、`rotation`、`translation`。

        Raises:
            KeyError: 必要标定字段缺失。
            ValueError: 标定矩阵形状非法。
        """
        self.cam_k = np.asarray(calib["cam_K"], dtype=np.float32)
        rotation = np.asarray(calib["rotation"], dtype=np.float32)
        translation = np.asarray(calib["translation"], dtype=np.float32).reshape(3, 1)

        if self.cam_k.shape != (3, 3):
            raise ValueError("cam_K 必须是 shape [3, 3]。")
        if rotation.shape != (3, 3):
            raise ValueError("rotation 必须是 shape [3, 3]。")

        # 参考现有同源数据工程，这里的 rotation/translation 直接表示
        # LiDAR -> Camera 外参，因此投影时不再取逆。
        self.rotation_lidar_to_cam = rotation
        self.translation_lidar_to_cam = translation

    def project_lidar_to_image(
        self,
        points_xyz: np.ndarray,
        image_shape: Tuple[int, int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """将 LiDAR xyz 点投影到图像，并返回有效 uv 与对应 xyz。

        Args:
            points_xyz: shape 为 `[N, 3]` 的 LiDAR 点。
            image_shape: 图像形状 `(height, width)`。

        Returns:
            `(uv, xyz_valid)`，其中 `uv` 为 `[K, 2]` 的整数像素坐标，
            列顺序是 `[u, v]`。

        Raises:
            ValueError: 输入点云或图像形状非法。
        """
        if points_xyz.ndim != 2 or points_xyz.shape[1] < 3:
            raise ValueError("points_xyz 必须是 shape [N, >=3] 的数组。")
        if len(image_shape) != 2:
            raise ValueError("image_shape 必须是 (height, width)。")

        height, width = image_shape
        points = points_xyz[:, :3].astype(np.float32, copy=False)
        if points.size == 0:
            return np.empty((0, 2), dtype=np.int32), np.empty((0, 3), dtype=np.float32)

        points_cam = (self.rotation_lidar_to_cam @ points.T) + self.translation_lidar_to_cam
        points_cam = points_cam.T
        positive_depth = points_cam[:, 2] > 0
        if not np.any(positive_depth):
            return np.empty((0, 2), dtype=np.int32), np.empty((0, 3), dtype=np.float32)

        points_cam = points_cam[positive_depth]
        points_lidar_valid = points[positive_depth]
        normalized = points_cam / points_cam[:, 2:3]
        uv_float = (self.cam_k @ normalized.T).T[:, :2]
        uv = np.floor(uv_float).astype(np.int32)

        in_image = (
            (uv[:, 0] >= 0)
            & (uv[:, 0] < width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < height)
        )
        return uv[in_image], points_lidar_valid[in_image].astype(np.float32, copy=False)

    def project_voxels_with_indices(
        self,
        voxels: np.ndarray,
        original_indices: np.ndarray,
        image_shape: Tuple[int, int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """将体素中心投影到图像，并保留点在输入数组中的原始下标。

        Args:
            voxels: shape 为 `[M, 3]` 的 LiDAR 坐标（与 `project_lidar_to_image` 一致）。
            original_indices: shape 为 `[M]`，与 `voxels` 逐行对应的全局体素下标。
            image_shape: 图像形状 `(height, width)`。

        Returns:
            `(uv, valid_original_indices)`，`uv` 列为 `[u, v]`，仅包含 depth>0 且在图像内的点。

        Raises:
            ValueError: 输入形状非法。
        """
        if voxels.ndim != 2 or voxels.shape[1] < 3:
            raise ValueError("voxels 必须是 shape [M, >=3] 的数组。")
        if original_indices.ndim != 1 or original_indices.shape[0] != voxels.shape[0]:
            raise ValueError("original_indices 必须是长度与 voxels 行数一致的一维数组。")
        if len(image_shape) != 2:
            raise ValueError("image_shape 必须是 (height, width)。")

        height, width = image_shape
        if voxels.size == 0:
            return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.int64)

        points = voxels[:, :3].astype(np.float32, copy=False)
        points_cam = (self.rotation_lidar_to_cam @ points.T) + self.translation_lidar_to_cam
        points_cam = points_cam.T
        positive_depth = points_cam[:, 2] > 0
        if not np.any(positive_depth):
            return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.int64)

        points_cam = points_cam[positive_depth]
        original_indices_valid = original_indices[positive_depth]
        normalized = points_cam / points_cam[:, 2:3]
        uv_float = (self.cam_k @ normalized.T).T[:, :2]
        uv = np.floor(uv_float).astype(np.int32)
        in_image = (
            (uv[:, 0] >= 0)
            & (uv[:, 0] < width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < height)
        )
        return (
            uv[in_image],
            original_indices_valid[in_image].astype(np.int64, copy=False),
        )

