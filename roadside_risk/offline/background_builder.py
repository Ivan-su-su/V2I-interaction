"""静态背景构建器。"""

from pathlib import Path
from typing import Iterable, List

import numpy as np

from roadside_risk.io.lidar_loader import LidarLoader
from roadside_risk.lidar.voxelizer import LidarVoxelizer


class StaticBackgroundBuilder:
    """从多帧 LiDAR 点云中统计稳定出现的体素，生成静态背景栅格。

    多视角场景下应使用 `build_from_frame_groups`：每一同步帧将各 view 点云合并后再体素化，
    得到与实时「统一 BEV」一致的背景 occupancy。
    """

    def __init__(
        self,
        voxel_size_xyz: List[float],
        roi_xyz: List[float],
        min_occurrence_count: int,
        min_occurrence_ratio: float,
        dilation_radius_voxels: int = 1,
        dilation_distance_m: float = 0.0,
    ) -> None:
        """初始化背景构建器。

        Args:
            voxel_size_xyz: 体素尺寸。
            roi_xyz: ROI 范围。
            min_occurrence_count: 至少出现多少帧才视为背景。
            min_occurrence_ratio: 至少出现多少比例帧才视为背景。
            dilation_radius_voxels: 背景体素膨胀半径，用于容忍 LiDAR 抖动。
            dilation_distance_m: 背景膨胀的欧氏距离阈值；大于 0 时按真实距离过滤邻域。
        """
        if min_occurrence_count <= 0:
            raise ValueError("min_occurrence_count 必须为正整数。")
        if not 0.0 <= min_occurrence_ratio <= 1.0:
            raise ValueError("min_occurrence_ratio 必须在 [0, 1] 范围内。")

        self.voxelizer = LidarVoxelizer(voxel_size_xyz=voxel_size_xyz, roi_xyz=roi_xyz)
        self.min_xyz = self.voxelizer.min_xyz
        self.max_xyz = self.voxelizer.max_xyz
        self.voxel_size_xyz = self.voxelizer.voxel_size_xyz
        self.grid_shape = np.ceil(
            (self.max_xyz - self.min_xyz) / self.voxel_size_xyz
        ).astype(np.int32)
        self.min_occurrence_count = int(min_occurrence_count)
        self.min_occurrence_ratio = float(min_occurrence_ratio)
        self.dilation_radius_voxels = max(0, int(dilation_radius_voxels))
        self.dilation_distance_m = max(0.0, float(dilation_distance_m))
        self.lidar_loader = LidarLoader()

    def build_from_paths(self, lidar_paths: Iterable[str]) -> np.ndarray:
        """从单路点云序列构建静态背景（每文件一帧，不按 view 合并）。

        Args:
            lidar_paths: 多帧 LiDAR 文件路径。

        Returns:
            shape 为 `[nx, ny, nz]` 的布尔 occupancy grid。
        """
        voxel_indices_per_frame: List[np.ndarray] = []
        for lidar_path in lidar_paths:
            points_xyz = self.lidar_loader.load(lidar_path)
            voxel_centers = self.voxelizer.voxelize(points_xyz)
            if voxel_centers.size == 0:
                voxel_indices_per_frame.append(np.empty((0, 3), dtype=np.int32))
                continue
            voxel_indices_per_frame.append(self._centers_to_indices(voxel_centers))

        return self._build_occupancy_from_frame_indices(voxel_indices_per_frame)

    def build_from_frame_groups(self, lidar_path_groups: Iterable[List[str]]) -> np.ndarray:
        """从多视角同步帧构建统一 BEV 静态背景 occupancy。

        对每一时间戳：加载该帧所有 view 的 LiDAR，在雷达坐标系下拼接为一点云后再 `voxelize`，
        与运行时 `merge_lidar_from_views` + 统一体素化一致。

        Args:
            lidar_path_groups: 每个元素为一帧内各视角 LiDAR 路径列表，顺序与配置 `views` 一致。

        Returns:
            shape 为 `[nx, ny, nz]` 的布尔 occupancy grid。
        """
        voxel_indices_per_frame: List[np.ndarray] = []
        for lidar_paths in lidar_path_groups:
            points_list: List[np.ndarray] = []
            for lidar_path in lidar_paths:
                points_xyz = self.lidar_loader.load(lidar_path)
                if points_xyz.size > 0:
                    points_list.append(points_xyz[:, :3].astype(np.float32, copy=False))
            if not points_list:
                voxel_indices_per_frame.append(np.empty((0, 3), dtype=np.int32))
                continue

            points_all = np.concatenate(points_list, axis=0)
            voxel_centers = self.voxelizer.voxelize(points_all)
            if voxel_centers.size == 0:
                voxel_indices_per_frame.append(np.empty((0, 3), dtype=np.int32))
                continue
            voxel_indices_per_frame.append(self._centers_to_indices(voxel_centers))

        return self._build_occupancy_from_frame_indices(voxel_indices_per_frame)

    def _build_occupancy_from_frame_indices(
        self,
        voxel_indices_per_frame: List[np.ndarray],
    ) -> np.ndarray:
        """按「在多少帧中至少出现一次」统计稳定背景，而不是按点被重复观测次数。"""
        if not voxel_indices_per_frame:
            return np.zeros(tuple(self.grid_shape.tolist()), dtype=bool)

        frame_count = len(voxel_indices_per_frame)
        min_count_by_ratio = int(np.ceil(frame_count * self.min_occurrence_ratio))
        threshold = max(self.min_occurrence_count, min_count_by_ratio)

        _, gy, gz = self.grid_shape.astype(np.int64, copy=False)
        pair_blocks: List[np.ndarray] = []
        for frame_index, indices in enumerate(voxel_indices_per_frame):
            if indices.size == 0:
                continue
            indices_int64 = indices.astype(np.int64, copy=False)
            keys = (
                indices_int64[:, 0] * gy * gz
                + indices_int64[:, 1] * gz
                + indices_int64[:, 2]
            )
            unique_keys = np.unique(keys)
            pair_blocks.append(
                np.column_stack(
                    [
                        unique_keys,
                        np.full(unique_keys.shape[0], frame_index, dtype=np.int32),
                    ]
                )
            )

        if not pair_blocks:
            return np.zeros(tuple(self.grid_shape.tolist()), dtype=bool)

        pairs = np.unique(np.vstack(pair_blocks), axis=0)
        voxel_keys = pairs[:, 0].astype(np.int64, copy=False)
        uniq_keys, inverse = np.unique(voxel_keys, return_inverse=True)
        appear_in_frame_counts = np.bincount(inverse)
        selected_keys = uniq_keys[appear_in_frame_counts >= threshold]

        ix = selected_keys // (gy * gz)
        rem = selected_keys % (gy * gz)
        iy = rem // gz
        iz = rem % gz
        background_indices = np.stack([ix, iy, iz], axis=1).astype(np.int32, copy=False)

        background_indices = self._dilate_indices(background_indices)
        occupancy = np.zeros(tuple(self.grid_shape.tolist()), dtype=bool)
        if background_indices.size > 0:
            occupancy[
                background_indices[:, 0],
                background_indices[:, 1],
                background_indices[:, 2],
            ] = True
        return occupancy

    def save(self, background_occupancy: np.ndarray, output_path: str) -> None:
        """保存背景 occupancy grid。

        Args:
            background_occupancy: 背景 occupancy grid。
            output_path: 输出 `.npy` 路径。
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, background_occupancy.astype(bool, copy=False))

    def _centers_to_indices(self, voxel_centers: np.ndarray) -> np.ndarray:
        """把体素中心点转换为 grid index。"""
        indices = np.floor((voxel_centers[:, :3] - self.min_xyz) / self.voxel_size_xyz)
        indices = indices.astype(np.int32, copy=False)
        return np.clip(indices, 0, self.grid_shape - 1)

    def _dilate_indices(self, indices: np.ndarray) -> np.ndarray:
        """对背景体素索引做立方邻域膨胀。"""
        if indices.size == 0 or self.dilation_radius_voxels <= 0:
            return indices.astype(np.int32, copy=False)

        radius = self.dilation_radius_voxels
        offsets = self._build_dilation_offsets(radius)
        if offsets.size == 0:
            return indices.astype(np.int32, copy=False)
        expanded = indices[:, None, :] + offsets[None, :, :]
        expanded = expanded.reshape(-1, 3)
        valid = np.all((expanded >= 0) & (expanded < self.grid_shape), axis=1)
        if not np.any(valid):
            return np.empty((0, 3), dtype=np.int32)
        return np.unique(expanded[valid], axis=0).astype(np.int32, copy=False)

    def _build_dilation_offsets(self, radius: int) -> np.ndarray:
        """构建符合欧氏距离阈值的膨胀 offsets。"""
        offsets = np.asarray(
            [
                [dx, dy, dz]
                for dx in range(-radius, radius + 1)
                for dy in range(-radius, radius + 1)
                for dz in range(-radius, radius + 1)
            ],
            dtype=np.int32,
        )
        if self.dilation_distance_m <= 0.0:
            return offsets
        offset_distances = np.linalg.norm(
            offsets.astype(np.float32) * self.voxel_size_xyz[None, :],
            axis=1,
        )
        return offsets[offset_distances <= self.dilation_distance_m + 1e-6]

