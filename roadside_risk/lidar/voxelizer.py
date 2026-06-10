"""LiDAR 体素化模块。"""

from typing import List, Tuple

import numpy as np


class LidarVoxelizer:
    """对 LiDAR 点云做 ROI 裁剪和体素下采样。"""

    def __init__(self, voxel_size_xyz: List[float], roi_xyz: List[float]) -> None:
        """保存体素尺寸和空间 ROI。

        Args:
            voxel_size_xyz: x/y/z 三个方向的体素尺寸。
            roi_xyz: `[xmin, xmax, ymin, ymax, zmin, zmax]`。

        Raises:
            ValueError: 参数长度或取值非法。
        """
        if len(voxel_size_xyz) != 3:
            raise ValueError("voxel_size_xyz 必须包含 3 个数值。")
        if len(roi_xyz) != 6:
            raise ValueError("roi_xyz 必须包含 6 个数值。")

        self.voxel_size_xyz = np.asarray(voxel_size_xyz, dtype=np.float32)
        self.roi_xyz = np.asarray(roi_xyz, dtype=np.float32)
        if np.any(self.voxel_size_xyz <= 0):
            raise ValueError("体素尺寸必须为正数。")
        if not (
            self.roi_xyz[0] < self.roi_xyz[1]
            and self.roi_xyz[2] < self.roi_xyz[3]
            and self.roi_xyz[4] < self.roi_xyz[5]
        ):
            raise ValueError("roi_xyz 的 min/max 顺序非法。")

        self.min_xyz = np.asarray(
            [self.roi_xyz[0], self.roi_xyz[2], self.roi_xyz[4]],
            dtype=np.float32,
        )
        self.max_xyz = np.asarray(
            [self.roi_xyz[1], self.roi_xyz[3], self.roi_xyz[5]],
            dtype=np.float32,
        )
        self.grid_shape = np.ceil(
            (self.max_xyz - self.min_xyz) / self.voxel_size_xyz
        ).astype(np.int64)

    def voxelize(self, points_xyz: np.ndarray) -> np.ndarray:
        """将 BEV 点云 ROI 裁剪并转换为体素中心点。

        Args:
            points_xyz: shape 为 `[N, 3]` 的统一 BEV 点云。

        Returns:
            shape 为 `[M, 3]` 的体素中心点。

        Raises:
            ValueError: 输入点云形状非法。
        """
        if points_xyz.ndim != 2 or points_xyz.shape[1] < 3:
            raise ValueError("points_xyz 必须是 shape [N, >=3] 的数组。")

        points = points_xyz[:, :3].astype(np.float32, copy=False)
        if points.size == 0:
            return np.empty((0, 3), dtype=np.float32)

        mask = np.all((points >= self.min_xyz) & (points <= self.max_xyz), axis=1)
        cropped = points[mask]
        if cropped.size == 0:
            return np.empty((0, 3), dtype=np.float32)

        voxel_indices = self._points_to_valid_indices(cropped)
        if voxel_indices.size == 0:
            return np.empty((0, 3), dtype=np.float32)

        unique_indices = self._unique_indices_from_3d_indices(voxel_indices)
        return self._indices_to_centers(unique_indices)

    def voxelize_batch(self, points_by_view: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """批量体素化多视角点云，并保留每个体素所属视角。

        Args:
            points_by_view: 按视角排列的点云列表。

        Returns:
            `(centers, view_indices)`，其中 `centers` 为所有视角合并后的体素中心，
            `view_indices` 为每个中心对应的视角索引。
        """
        if not points_by_view:
            return np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.int32)

        valid_points: List[np.ndarray] = []
        valid_views: List[np.ndarray] = []
        for view_index, points_xyz in enumerate(points_by_view):
            if points_xyz.ndim != 2 or points_xyz.shape[1] < 3:
                raise ValueError("points_xyz 必须是 shape [N, >=3] 的数组。")
            points = points_xyz[:, :3].astype(np.float32, copy=False)
            if points.size == 0:
                continue
            valid_points.append(points)
            valid_views.append(np.full(points.shape[0], view_index, dtype=np.int32))

        if not valid_points:
            return np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.int32)

        points_all = np.concatenate(valid_points, axis=0)
        views_all = np.concatenate(valid_views, axis=0)
        mask = np.all((points_all >= self.min_xyz) & (points_all <= self.max_xyz), axis=1)
        if not np.any(mask):
            return np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.int32)

        cropped = points_all[mask]
        cropped_views = views_all[mask]
        voxel_indices = np.floor((cropped - self.min_xyz) / self.voxel_size_xyz).astype(
            np.int64,
            copy=False,
        )
        valid_mask = np.all((voxel_indices >= 0) & (voxel_indices < self.grid_shape), axis=1)
        cropped_views = cropped_views[valid_mask].astype(np.int64, copy=False)
        voxel_indices = voxel_indices[valid_mask]
        if voxel_indices.size == 0:
            return np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.int32)

        gx, gy, gz = self.grid_shape.astype(np.int64, copy=False)
        voxel_volume = gx * gy * gz
        keys = (
            cropped_views * voxel_volume
            + voxel_indices[:, 0] * gy * gz
            + voxel_indices[:, 1] * gz
            + voxel_indices[:, 2]
        )
        unique_keys = np.unique(keys)
        unique_views = unique_keys // voxel_volume
        rem = unique_keys % voxel_volume
        ix = rem // (gy * gz)
        rem = rem % (gy * gz)
        iy = rem // gz
        iz = rem % gz
        unique_indices = np.stack([ix, iy, iz], axis=1).astype(np.int64, copy=False)
        centers = self._indices_to_centers(unique_indices)
        return (
            centers.astype(np.float32, copy=False),
            unique_views.astype(np.int32, copy=False),
        )

    def _points_to_valid_indices(self, points_xyz: np.ndarray) -> np.ndarray:
        """把点云转换为合法体素索引。"""
        voxel_indices = np.floor((points_xyz[:, :3] - self.min_xyz) / self.voxel_size_xyz).astype(
            np.int64,
            copy=False,
        )
        valid = np.all((voxel_indices >= 0) & (voxel_indices < self.grid_shape), axis=1)
        return voxel_indices[valid]

    def _unique_indices_from_3d_indices(self, voxel_indices: np.ndarray) -> np.ndarray:
        """使用 1D key 对 3D 体素索引去重。"""
        _, gy, gz = self.grid_shape.astype(np.int64, copy=False)
        keys = (
            voxel_indices[:, 0] * gy * gz
            + voxel_indices[:, 1] * gz
            + voxel_indices[:, 2]
        )
        unique_keys = np.unique(keys)
        ix = unique_keys // (gy * gz)
        rem = unique_keys % (gy * gz)
        iy = rem // gz
        iz = rem % gz
        return np.stack([ix, iy, iz], axis=1).astype(np.int64, copy=False)

    def _indices_to_centers(self, voxel_indices: np.ndarray) -> np.ndarray:
        """把体素索引转换为体素中心点。"""
        centers = self.min_xyz + (
            voxel_indices.astype(np.float32, copy=False) + 0.5
        ) * self.voxel_size_xyz
        return centers.astype(np.float32, copy=False)

