"""无锡双雷达标定注册表：预加载 flat / ToGps / 相机内外参（与 build_bev_v6 一致）。"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from roadside_risk.lidar.point_cloud_merge import roi_xyz_to_bounds


def _parse_matrix(text: str) -> np.ndarray:
    vals = [float(x) for x in text.strip().strip('"').strip("'").split()]
    return np.array(vals, dtype=np.float64).reshape(4, 4)


def _parse_t_rel_overrides(value: object) -> Optional[Dict[str, np.ndarray]]:
    """解析 calibration.t_rel_override：{view_name: 4x4 nested list}。"""
    if not isinstance(value, dict):
        return None
    out: Dict[str, np.ndarray] = {}
    for view_name, mat in value.items():
        if not isinstance(mat, list):
            continue
        out[str(view_name)] = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    return out or None


def _apply_transform(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return (R @ pts.T).T + t


# BEV 轴序 [Fy,Fz,Fx]：对 reference flat 坐标 (Fx,Fy,Fz) 做 (y,z,x) 置换。
_BEV_AXIS_PERM_4X4 = np.array(
    [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def _compose_sensor_to_bev(T_chain: np.ndarray) -> np.ndarray:
    """合成 sensor/flat -> 统一 BEV 的单次 4x4 变换（float32）。"""
    return (_BEV_AXIS_PERM_4X4 @ T_chain).astype(np.float32, copy=False)


# BEV [Fy,Fz,Fx] -> reference flat [Fx,Fy,Fz]（_BEV_AXIS_PERM_4X4 的逆置换）。
_BEV_TO_REF_FLAT_4X4 = np.array(
    [
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class _ViewPinholeProjector:
    """预计算的 flat/BEV -> 相机系 pinhole 投影参数（float32）。"""

    R: np.ndarray
    t: np.ndarray
    K: np.ndarray


def _compose_bev_to_cam(
    T_ext: np.ndarray,
    T_bev_to_view_flat: np.ndarray,
    K: np.ndarray,
) -> _ViewPinholeProjector:
    """合成 BEV -> 相机系 3x4，与 world_bev_to_view_flat + project_flat_to_uv 等价。"""
    T_cam_from_bev = T_ext @ T_bev_to_view_flat
    return _ViewPinholeProjector(
        R=T_cam_from_bev[:3, :3].astype(np.float32, copy=False),
        t=T_cam_from_bev[:3, 3].astype(np.float32, copy=False),
        K=K.astype(np.float32, copy=False),
    )


def _compose_flat_projector(T_ext: np.ndarray, K: np.ndarray) -> _ViewPinholeProjector:
    """flat 系 -> 图像 pinhole（与 project_flat_to_uv 等价）。"""
    return _ViewPinholeProjector(
        R=T_ext[:3, :3].astype(np.float32, copy=False),
        t=T_ext[:3, 3].astype(np.float32, copy=False),
        K=K.astype(np.float32, copy=False),
    )


def _project_pinhole(
    pts: np.ndarray,
    projector: _ViewPinholeProjector,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """点云经 R/t 到相机系，再用 K 投影到像素坐标。"""
    cam = (projector.R @ pts.T).T + projector.t
    depth = cam[:, 2]
    uv = (projector.K @ cam.T).T
    inv_depth = 1.0 / np.maximum(depth, 1e-9)
    u = uv[:, 0] * inv_depth
    v = uv[:, 1] * inv_depth
    return u, v, depth


def _bev_roi_box_corners(
    min_xyz: np.ndarray,
    max_xyz: np.ndarray,
) -> np.ndarray:
    """BEV 轴对齐 ROI 的 8 个角点，shape `[8, 3]`。"""
    xs = (float(min_xyz[0]), float(max_xyz[0]))
    ys = (float(min_xyz[1]), float(max_xyz[1]))
    zs = (float(min_xyz[2]), float(max_xyz[2]))
    return np.asarray(list(itertools.product(xs, ys, zs)), dtype=np.float64)


# 反推 pre-ROI 时在 sensor AABB 各轴外扩的裕量（米），抵消 float32 变换/舍入边界漏点。
_PRE_SENSOR_ROI_MARGIN_M = 0.1


def _pre_sensor_roi_from_bev(
    T_sensor_to_bev: np.ndarray,
    bev_min_xyz: np.ndarray,
    bev_max_xyz: np.ndarray,
    margin_m: float = _PRE_SENSOR_ROI_MARGIN_M,
) -> Tuple[np.ndarray, np.ndarray]:
    """BEV ROI 8 角点经 ``inv(T_sensor_to_bev)`` 反推变换前保守 AABB。"""
    T_inv = np.linalg.inv(T_sensor_to_bev.astype(np.float64))
    corners = _bev_roi_box_corners(bev_min_xyz, bev_max_xyz)
    corners_h = np.hstack([corners, np.ones((corners.shape[0], 1), dtype=np.float64)])
    sensor_corners = (T_inv @ corners_h.T).T[:, :3]
    margin = np.float32(max(0.0, margin_m))
    pre_min = (sensor_corners.min(axis=0) - margin).astype(np.float32, copy=False)
    pre_max = (sensor_corners.max(axis=0) + margin).astype(np.float32, copy=False)
    return pre_min, pre_max


@dataclass
class ViewCalib:
    """单视角预计算标定。"""

    view_name: str
    device_id: str
    K: np.ndarray
    dist: np.ndarray
    image_size: Tuple[int, int]
    T_ext: np.ndarray
    T_flat: np.ndarray
    T_cam_from_flat: np.ndarray
    projector_dict: Dict[str, object]


class WuxiBevProjectorAdapter:
    """将统一 BEV 体素投影到图像（供 ProjectedVoxelAggregator 调用）。"""

    def __init__(self, registry: "WuxiCalibRegistry", view_name: str) -> None:
        self._registry = registry
        self._view_name = view_name

    def project_voxels_with_indices(
        self,
        voxels: np.ndarray,
        original_indices: np.ndarray,
        image_shape: Tuple[int, int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        height, width = image_shape
        u, v, depth = self._registry.project_bev_voxels_to_uv(voxels, self._view_name)
        if u.size == 0:
            return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.int64)
        in_img = (
            (depth > 0.5)
            & (u >= 0)
            & (u < width)
            & (v >= 0)
            & (v < height)
        )
        return (
            np.stack([u[in_img], v[in_img]], axis=1).astype(np.int32, copy=False),
            original_indices[in_img].astype(np.int64, copy=False),
        )


class WuxiCalibRegistry:
    """加载 Code/calib 并在 view1 flat 系下做 BEV 融合与投影。"""

    def __init__(
        self,
        calib_root: Path,
        reference_view: str,
        view_names: List[str],
        apply_flat: bool = True,
        bev_roi_xyz: Optional[Sequence[float]] = None,
        t_rel_overrides: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.calib_root = calib_root
        self.reference_view = reference_view
        self.view_names = list(view_names)
        self.apply_flat = apply_flat
        self.sensor_pre_roi_min_xyz: Dict[str, np.ndarray] = {}
        self.sensor_pre_roi_max_xyz: Dict[str, np.ndarray] = {}
        bev_roi_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if bev_roi_xyz is not None:
            bev_roi_bounds = roi_xyz_to_bounds(bev_roi_xyz)
        self.views: Dict[str, ViewCalib] = {}
        for name in view_names:
            self.views[name] = self._load_view(name)
        togps_ref = self._load_togps(reference_view)
        self.T_gps_from_reference_flat = togps_ref
        self.T_reference_flat_from_gps = np.linalg.inv(togps_ref)
        self.T_rel: Dict[str, np.ndarray] = {}
        for name in view_names:
            if name == reference_view:
                self.T_rel[name] = np.eye(4, dtype=np.float64)
            else:
                self.T_rel[name] = np.linalg.inv(togps_ref) @ self._load_togps(name)
        if t_rel_overrides:
            for name, t_override in t_rel_overrides.items():
                if name not in self.T_rel:
                    continue
                if name == reference_view:
                    continue
                self.T_rel[name] = np.asarray(t_override, dtype=np.float64).reshape(4, 4)
        self.T_sensor_to_bev: Dict[str, np.ndarray] = {}
        self.T_flat_to_bev: Dict[str, np.ndarray] = {}
        self.T_bev_to_view_flat: Dict[str, np.ndarray] = {}
        self._bev_projectors: Dict[str, _ViewPinholeProjector] = {}
        self._flat_projectors: Dict[str, _ViewPinholeProjector] = {}
        for name in view_names:
            vc = self.views[name]
            self.T_flat_to_bev[name] = _compose_sensor_to_bev(self.T_rel[name])
            if self.apply_flat:
                chain = self.T_rel[name] @ vc.T_flat
            else:
                chain = self.T_rel[name]
            self.T_sensor_to_bev[name] = _compose_sensor_to_bev(chain)

            if name == reference_view:
                T_bev_to_flat = _BEV_TO_REF_FLAT_4X4
            else:
                T_bev_to_flat = np.linalg.inv(self.T_rel[name]) @ _BEV_TO_REF_FLAT_4X4
            self.T_bev_to_view_flat[name] = T_bev_to_flat.astype(np.float32, copy=False)
            self._bev_projectors[name] = _compose_bev_to_cam(vc.T_ext, T_bev_to_flat, vc.K)
            self._flat_projectors[name] = _compose_flat_projector(vc.T_ext, vc.K)

            if bev_roi_bounds is not None:
                bev_min, bev_max = bev_roi_bounds
                pre_min, pre_max = _pre_sensor_roi_from_bev(
                    self.T_sensor_to_bev[name],
                    bev_min,
                    bev_max,
                )
                self.sensor_pre_roi_min_xyz[name] = pre_min
                self.sensor_pre_roi_max_xyz[name] = pre_max

    @classmethod
    def from_config(
        cls,
        calibration_config: Dict[str, object],
        view_names: List[str],
        bev_roi_xyz: Optional[Sequence[float]] = None,
    ) -> "WuxiCalibRegistry":
        profile = str(calibration_config.get("profile", ""))
        if profile != "wuxi":
            raise ValueError("WuxiCalibRegistry 需要 calibration.profile=wuxi")
        calib_root = Path(str(calibration_config["calib_root"]))
        reference_view = str(calibration_config.get("reference_view", "view1"))
        apply_flat = bool(calibration_config.get("apply_flat", True))
        if calibration_config.get("pcd_already_flat") is True:
            apply_flat = False
        t_rel_overrides = _parse_t_rel_overrides(calibration_config.get("t_rel_override"))
        return cls(
            calib_root=calib_root,
            reference_view=reference_view,
            view_names=view_names,
            apply_flat=apply_flat,
            bev_roi_xyz=bev_roi_xyz,
            t_rel_overrides=t_rel_overrides,
        )

    def _load_view(self, view_name: str) -> ViewCalib:
        vdir = self.calib_root / view_name
        intrinsic_path = vdir / "intrinsic.json"
        extrinsic_path = vdir / "lidar2cam.json"
        flat_path = vdir / "lidar_flat.yaml"
        with intrinsic_path.open("r", encoding="utf-8") as f:
            intrinsic_data = json.load(f)
        key = next(iter(intrinsic_data))
        param = intrinsic_data[key]["param"]
        K = np.asarray(param["cam_K"]["data"], dtype=np.float64)
        dist = np.asarray(param["cam_dist"]["data"][0], dtype=np.float64)
        image_size = (int(param["img_dist_w"]), int(param["img_dist_h"]))
        with extrinsic_path.open("r", encoding="utf-8") as f:
            ext_data = json.load(f)
        ext_key = next(iter(ext_data))
        T_ext = np.asarray(
            ext_data[ext_key]["param"]["sensor_calib"]["data"],
            dtype=np.float64,
        )
        with flat_path.open("r", encoding="utf-8") as f:
            flat_cfg = yaml.safe_load(f)
        T_flat = _parse_matrix(flat_cfg["flat"]["transform"])
        T_cam_from_flat = T_ext
        device_map = calibration_config_device_map()
        return ViewCalib(
            view_name=view_name,
            device_id=device_map.get(view_name, view_name),
            K=K,
            dist=dist,
            image_size=image_size,
            T_ext=T_ext,
            T_flat=T_flat,
            T_cam_from_flat=T_cam_from_flat,
            projector_dict={
                "cam_K": K.astype(np.float32),
                "rotation": T_ext[:3, :3].astype(np.float32),
                "translation": T_ext[:3, 3].astype(np.float32),
            },
        )

    def _load_togps(self, view_name: str) -> np.ndarray:
        path = self.calib_root / view_name / "lidar_merge.yaml"
        with path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return _parse_matrix(cfg["ToGps"]["transform"])

    def sensor_to_world_bev(self, pts_sensor: np.ndarray, view_name: str) -> np.ndarray:
        """传感器或已 flat 点云 -> 统一 BEV（reference_view 的 F 系下 [Fy,Fz,Fx]）。"""
        return _apply_transform(pts_sensor, self.T_sensor_to_bev[view_name])

    def flat_to_world_bev(self, pts_flat: np.ndarray, view_name: str) -> np.ndarray:
        """view 自身 flat 坐标下的点 -> 统一 BEV。"""
        return _apply_transform(pts_flat, self.T_flat_to_bev[view_name])

    def gps_to_reference_flat(
        self,
        longitude: float,
        latitude: float,
        elevation: float = 0.0,
    ) -> np.ndarray:
        """GPS 坐标转换到 reference_view 的 flat 坐标。"""
        pts_gps = np.asarray([[longitude, latitude, elevation]], dtype=np.float64)
        return _apply_transform(pts_gps, self.T_reference_flat_from_gps)

    def gps_to_world_bev(
        self,
        longitude: float,
        latitude: float,
        elevation: float = 0.0,
    ) -> np.ndarray:
        """GPS 坐标转换到统一 BEV 坐标。"""
        pts_reference_flat = self.gps_to_reference_flat(
            longitude=longitude,
            latitude=latitude,
            elevation=elevation,
        )
        return self.flat_to_world_bev(pts_reference_flat, self.reference_view)

    def world_bev_to_view_flat(self, pts_bev: np.ndarray, view_name: str) -> np.ndarray:
        return _apply_transform(pts_bev, self.T_bev_to_view_flat[view_name])

    def project_flat_to_uv(
        self,
        pts_flat: np.ndarray,
        view_name: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _project_pinhole(pts_flat, self._flat_projectors[view_name])

    def project_bev_voxels_to_uv(
        self,
        pts_bev: np.ndarray,
        view_name: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _project_pinhole(pts_bev, self._bev_projectors[view_name])

    def get_projector_adapter(self, view_name: str) -> WuxiBevProjectorAdapter:
        return WuxiBevProjectorAdapter(self, view_name)


def calibration_config_device_map() -> Dict[str, str]:
    return {"view1": "223", "view2": "221"}


def export_projector_json(calib_root: Path, view_name: str, output_path: Optional[Path] = None) -> Path:
    """从 calib 目录导出 Projector 兼容的 projector.json。"""
    reg = WuxiCalibRegistry(calib_root, "view1", [view_name])
    vc = reg.views[view_name]
    out = output_path or (calib_root / view_name / "projector.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cam_K": vc.K.tolist(),
        "rotation": vc.T_ext[:3, :3].tolist(),
        "translation": vc.T_ext[:3, 3].tolist(),
    }
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out
