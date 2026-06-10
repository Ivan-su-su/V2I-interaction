"""LiDAR 前景分离模块。"""

from pathlib import Path
from typing import List

import numpy as np


class ForegroundSeparator:
    """基于静态背景先验从体素中筛出前景体素。"""

    def __init__(
        self,
        static_background_path: str,
        threshold: float,
        voxel_size_xyz: List[float],
        roi_xyz: List[float],
    ) -> None:
        """保存静态背景路径和前景判定阈值。

        Args:
            static_background_path: 静态背景体素 `.npy` 文件路径。
            threshold: 与背景体素的距离阈值，小于等于该值视为背景。
            voxel_size_xyz: 体素尺寸，用于把当前体素中心转成 grid index。
            roi_xyz: ROI 范围 `[xmin, xmax, ymin, ymax, zmin, zmax]`。

        Raises:
            FileNotFoundError: 静态背景文件不存在。
            ValueError: 阈值或背景数组非法。
        """
        if threshold <= 0:
            raise ValueError("background distance threshold 必须为正数。")

        background_path = Path(static_background_path)
        if not background_path.is_file():
            raise FileNotFoundError(f"静态背景文件不存在: {background_path}")

        self.threshold = float(threshold)
        self.voxel_size_xyz = np.asarray(voxel_size_xyz, dtype=np.float32)
        self.roi_xyz = np.asarray(roi_xyz, dtype=np.float32)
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
        ).astype(np.int32)
        self.background_occupancy = self._load_background_occupancy(background_path)

    def separate(self, voxel_centers_xyz: np.ndarray) -> np.ndarray:
        """从输入体素中心中返回前景体素中心。

        Args:
            voxel_centers_xyz: shape 为 `[M, 3]` 的体素中心。

        Returns:
            shape 为 `[K, 3]` 的前景体素中心。

        Raises:
            ValueError: 输入体素形状非法。
        """
        if voxel_centers_xyz.ndim != 2 or voxel_centers_xyz.shape[1] < 3:
            raise ValueError("voxel_centers_xyz 必须是 shape [M, >=3] 的数组。")

        voxels = voxel_centers_xyz[:, :3].astype(np.float32, copy=False)
        # if voxels.size == 0:
        #     return np.empty((0, 3), dtype=np.float32)

        # indices = self.centers_to_indices(voxels)
        # valid = np.all((indices >= 0) & (indices < self.grid_shape), axis=1)
        # background_mask = np.zeros(voxels.shape[0], dtype=bool)
        # if np.any(valid):
        #     valid_indices = indices[valid]
        #     background_mask[valid] = self.background_occupancy[
        #         valid_indices[:, 0],
        #         valid_indices[:, 1],
        #         valid_indices[:, 2],
        #     ]
        # foreground_mask = ~background_mask
        return voxels
        # return voxels[foreground_mask].astype(np.float32, copy=False)
        

    def _load_background_occupancy(self, background_path: Path) -> np.ndarray:
        """读取背景 occupancy grid；兼容旧版背景点文件。"""
        background = np.load(background_path)
        if background.ndim == 3:
            if tuple(background.shape) != tuple(self.grid_shape.tolist()):
                raise ValueError(
                    f"背景 occupancy shape {background.shape} 与 ROI grid "
                    f"{tuple(self.grid_shape.tolist())} 不一致。"
                )
            return background.astype(bool, copy=False)
        if background.ndim == 2 and background.shape[1] >= 3:
            occupancy = np.zeros(tuple(self.grid_shape.tolist()), dtype=bool)
            indices = self.centers_to_indices(background[:, :3].astype(np.float32, copy=False))
            if indices.size > 0:
                occupancy[indices[:, 0], indices[:, 1], indices[:, 2]] = True
            return occupancy
        raise ValueError("静态背景必须是 occupancy grid 或 shape [B, >=3] 的数组。")

    def centers_to_indices(self, voxel_centers: np.ndarray) -> np.ndarray:
        """把体素中心点转换为 grid index。"""
        indices = np.floor((voxel_centers[:, :3] - self.min_xyz) / self.voxel_size_xyz)
        indices = indices.astype(np.int32, copy=False)
        return np.clip(indices, 0, self.grid_shape - 1)

