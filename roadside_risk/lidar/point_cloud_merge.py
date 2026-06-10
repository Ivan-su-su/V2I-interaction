"""多视角 LiDAR 点云合并。"""

from typing import List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np

from roadside_risk.domain.models import ViewInput

if TYPE_CHECKING:
    from roadside_risk.calibration.wuxi_registry import WuxiCalibRegistry


def roi_xyz_to_bounds(roi_xyz: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """将 `[xmin,xmax,ymin,ymax,zmin,zmax]` 转为 BEV 轴对齐包围盒。"""
    if len(roi_xyz) != 6:
        raise ValueError("roi_xyz 必须包含 6 个数值。")
    roi = np.asarray(roi_xyz, dtype=np.float32)
    min_xyz = np.asarray([roi[0], roi[2], roi[4]], dtype=np.float32)
    max_xyz = np.asarray([roi[1], roi[3], roi[5]], dtype=np.float32)
    return min_xyz, max_xyz


def crop_points_axis_aligned(
    points_xyz: np.ndarray,
    min_xyz: np.ndarray,
    max_xyz: np.ndarray,
) -> np.ndarray:
    """按轴对齐包围盒裁剪点云。"""
    if points_xyz.size == 0:
        return points_xyz
    mask = np.all((points_xyz >= min_xyz) & (points_xyz <= max_xyz), axis=1)
    return points_xyz[mask]


def merge_lidar_from_views(
    view_inputs: List[ViewInput],
    wuxi_registry: Optional["WuxiCalibRegistry"] = None,
) -> np.ndarray:
    """把各视角 LiDAR 变换到统一 BEV 后合并。

    wuxi 模式下每视角：变换前 pre-ROI 粗裁 → ``sensor_to_world_bev``；
    BEV ROI 精裁在 ``LidarVoxelizer.voxelize`` 对合并点云统一执行。
    """
    points_list: List[np.ndarray] = []
    for view_input in view_inputs:
        lidar_xyz = view_input.lidar_xyz
        if lidar_xyz.ndim != 2 or lidar_xyz.shape[1] < 3:
            raise ValueError("view_input.lidar_xyz 必须是 shape [N, >=3] 的数组。")
        if lidar_xyz.size == 0:
            continue

        pts = lidar_xyz[:, :3]
        if pts.dtype != np.float32:
            pts = pts.astype(np.float32, copy=False)
        if wuxi_registry is None:
            points_list.append(pts)
            continue

        view_name = view_input.view_name
        pre_min = wuxi_registry.sensor_pre_roi_min_xyz.get(view_name)
        if pre_min is not None:
            pts = crop_points_axis_aligned(
                pts,
                pre_min,
                wuxi_registry.sensor_pre_roi_max_xyz[view_name],
            )
        points_list.append(wuxi_registry.sensor_to_world_bev(pts, view_name))

    if not points_list:
        return np.empty((0, 3), dtype=np.float32)
    return np.concatenate(points_list, axis=0)
