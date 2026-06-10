"""BSM 车辆目标匹配与事件生成。"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from roadside_risk.calibration.wuxi_registry import WuxiCalibRegistry
from roadside_risk.domain.models import Object3D


def build_targeted_active_event(
    bsm_data: Optional[Dict[str, object]],
    bev_objects: List[Object3D],
    risk_results: List[Dict[str, object]],
    wuxi_registry: Optional[WuxiCalibRegistry],
    bev_roi_xyz: Sequence[float],
    vehicle_classes: Iterable[str],
    gps_match_distance_m: float,
) -> Tuple[Dict[str, object], Dict[str, Dict[str, object]]]:
    """根据单车 BSM 结果生成定向 active_event。"""
    if not isinstance(bsm_data, dict):
        return {}, {}

    vehicle_id = str(bsm_data.get("vehicle_id", "")).strip()
    if vehicle_id == "":
        return {}, {}

    projection = project_bsm_target(bsm_data, wuxi_registry, bev_roi_xyz)
    candidate_objects = [
        object_3d
        for object_3d in bev_objects
        if object_3d.class_name in set(vehicle_classes)
    ]
    matched_object, match_distance_m = match_bsm_target_to_object(
        projection.get("bsm_bev_xyz"),
        candidate_objects,
        gps_match_distance_m,
    )
    risk_by_det_id = {
        int(item["det_id"]): item
        for item in risk_results
        if isinstance(item, dict) and "det_id" in item
    }

    match_payload = {
        vehicle_id: {
            **projection,
            "matched_det_id": matched_object.det_id if matched_object is not None else None,
            "matched_view_name": matched_object.view_name if matched_object is not None else None,
            "match_distance_m": match_distance_m,
        }
    }
    active_event = {
        vehicle_id: build_single_vehicle_event(
            vehicle_id=vehicle_id,
            vehicle_bsm=bsm_data,
            projection=projection,
            matched_object=matched_object,
            match_distance_m=match_distance_m,
            risk_result=(
                risk_by_det_id.get(matched_object.det_id)
                if matched_object is not None
                else None
            ),
        )
    }
    return match_payload, active_event


def build_missing_bsm_event(vehicle_id: str) -> Dict[str, object]:
    """构建未收到 BSM 时的占位事件。"""
    return {
        vehicle_id: build_speed_fallback_event(
            vehicle_id=vehicle_id,
            vehicle_bsm={},
            match_status="missing_bsm",
            projection={},
            match_distance_m=None,
        )
    }


def project_bsm_target(
    vehicle_bsm: Dict[str, object],
    wuxi_registry: Optional[WuxiCalibRegistry],
    bev_roi_xyz: Sequence[float],
) -> Dict[str, object]:
    """将单车 BSM GPS 投影到 reference_view flat / 统一 BEV。"""
    longitude = vehicle_bsm.get("longitude")
    latitude = vehicle_bsm.get("latitude")
    if wuxi_registry is None or longitude is None or latitude is None:
        print("wuxi_registry is None or longitude is None or latitude is None")
        return {
            "has_position": False,
            "inside_roi": False,
            "reference_view_xyz": None,
            "bsm_bev_xyz": None,
            "bsm_view1_uv": None,
        }
    longitude_value = float(longitude)
    latitude_value = float(latitude)

    reference_xyz = wuxi_registry.gps_to_reference_flat(
        longitude=longitude_value,
        latitude=latitude_value,
        elevation=0.0,
    )[0]
    bev_xyz = wuxi_registry.gps_to_world_bev(
        longitude=longitude_value,
        latitude=latitude_value,
        elevation=0.0,
    )[0]
    
    u, v, depth = wuxi_registry.project_flat_to_uv(
        reference_xyz.reshape(1, 3),
        wuxi_registry.reference_view,
    )

    bsm_view1_uv: Optional[List[float]] = None
    if u.size > 0 and v.size > 0 and depth.size > 0 and float(depth[0]) > 0.0:
        bsm_view1_uv = [float(u[0]), float(v[0])]

    return {
        "has_position": True,
        "inside_roi": is_inside_bev_roi(bev_xyz, bev_roi_xyz),
        "reference_view_xyz": reference_xyz.astype(float).tolist(),
        "bsm_bev_xyz": bev_xyz.astype(float).tolist(),
        "bsm_view1_uv": bsm_view1_uv,
    }


def match_bsm_target_to_object(
    bsm_bev_xyz: object,
    candidate_objects: List[Object3D],
    gps_match_distance_m: float,
) -> Tuple[Optional[Object3D], Optional[float]]:
    """使用最近邻距离把 BSM 车辆关联到感知车辆。"""
    if not isinstance(bsm_bev_xyz, list) or len(bsm_bev_xyz) < 2 or not candidate_objects:
        return None, None

    target_xy = np.asarray(bsm_bev_xyz[:2], dtype=np.float32)
    object_xy = np.asarray(
        [object_3d.xyz[:2] for object_3d in candidate_objects],
        dtype=np.float32,
    )
    distances = np.linalg.norm(object_xy - target_xy[None, :], axis=1)
    matched_index = int(np.argmin(distances))
    match_distance_m = float(distances[matched_index])
    if match_distance_m > gps_match_distance_m:
        return None, match_distance_m
    return candidate_objects[matched_index], match_distance_m


def build_single_vehicle_event(
    vehicle_id: str,
    vehicle_bsm: Dict[str, object],
    projection: Dict[str, object],
    matched_object: Optional[Object3D],
    match_distance_m: Optional[float],
    risk_result: Optional[Dict[str, object]],
) -> Dict[str, object]:
    """构建单车 active_event。"""
    event = build_speed_fallback_event(
        vehicle_id=vehicle_id,
        vehicle_bsm=vehicle_bsm,
        match_status="speed_fallback",
        projection=projection,
        match_distance_m=match_distance_m,
    )
    if not projection.get("has_position"):
        event["match_status"] = "missing_gps"
        return event
    if not projection.get("inside_roi"):
        event["match_status"] = "outside_roi"
        return event
    if matched_object is None:
        event["match_status"] = "no_object_match"
        return event
    if risk_result is None:
        event["match_status"] = "matched_no_risk"
        event["source_det_id"] = int(matched_object.det_id)
        event["source_view_name"] = matched_object.view_name
        return event

    return {
        "vehicle_id": vehicle_id,
        "event_status": int(risk_result.get("event_status", 0)),
        "event_type": int(risk_result.get("event_type", 0)),
        "event_desc": str(risk_result.get("event_desc", "")),
        "matched_level_m": float(risk_result.get("matched_level_m", 0.0)),
        "source_det_id": int(risk_result.get("det_id", matched_object.det_id)),
        "source_view_name": str(risk_result.get("view_name", matched_object.view_name)),
        "match_status": "matched",
        "match_distance_m": match_distance_m,
        "speed_bsm_kmh": float(vehicle_bsm.get("speed_bsm_kmh", 0.0)),
        "bsm_bev_xyz": projection.get("bsm_bev_xyz"),
        "reference_view_xyz": projection.get("reference_view_xyz"),
        "bsm_view1_uv": projection.get("bsm_view1_uv"),
    }


def build_speed_fallback_event(
    vehicle_id: str,
    vehicle_bsm: Dict[str, object],
    match_status: str,
    projection: Dict[str, object],
    match_distance_m: Optional[float],
) -> Dict[str, object]:
    """根据 BSM 车速构建最小回退事件。"""
    speed_bsm_kmh = float(vehicle_bsm.get("speed_bsm_kmh", 0.0))
    event_type = 913 if speed_bsm_kmh > 30.0 else 0
    event_status = 3 if event_type == 913 else 0
    return {
        "vehicle_id": vehicle_id,
        "event_status": event_status,
        "event_type": event_type,
        "event_desc": "",
        "matched_level_m": None,
        "source_det_id": None,
        "source_view_name": None,
        "match_status": match_status,
        "match_distance_m": match_distance_m,
        "speed_bsm_kmh": speed_bsm_kmh,
        "bsm_bev_xyz": projection.get("bsm_bev_xyz"),
        "reference_view_xyz": projection.get("reference_view_xyz"),
        "bsm_view1_uv": projection.get("bsm_view1_uv"),
    }


def is_inside_bev_roi(bev_xyz: np.ndarray, bev_roi_xyz: Sequence[float]) -> bool:
    """判断 BEV 点是否落在当前 ROI 中。"""
    x_min, x_max, y_min, y_max, _, _ = bev_roi_xyz
    return (
        float(x_min) <= float(bev_xyz[0]) <= float(x_max)
        and float(y_min) <= float(bev_xyz[1]) <= float(y_max)
    )
