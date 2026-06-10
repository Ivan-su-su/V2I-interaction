"""项目主入口。"""

import argparse
import socket
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from roadside_risk.bsm_data import build_bsm_socket
from roadside_risk.bsm_data import build_missing_bsm_event
from roadside_risk.bsm_data import build_targeted_active_event
from roadside_risk.bsm_data import read_bsm_data
from roadside_risk.calibration.projector import Projector
from roadside_risk.calibration.wuxi_registry import WuxiCalibRegistry
from roadside_risk.detection.mock_detector import MockDetector
from roadside_risk.detection.yolo_detector import YOLODetector
from roadside_risk.domain.models import Detection2D
from roadside_risk.domain.models import FrameInput
from roadside_risk.domain.models import Object3D
from roadside_risk.domain.models import ViewInput
from roadside_risk.fusion.bbox_shrink import apply_bbox_shrink_batch
from roadside_risk.fusion.cross_view_deduplicator import CrossViewObjectDeduplicator
from roadside_risk.fusion.image_anchor_localizer import ImageAnchorLocalizer
from roadside_risk.frontier.pedestrian_frontier_extractor import PedestrianFrontierExtractor
from roadside_risk.fusion.id_map_builder import IDMapBuilder
from roadside_risk.fusion.projected_voxel_aggregator import ProjectedVoxelAggregator
from roadside_risk.fusion.view_zone_bias import ViewZoneBiasApplier
from roadside_risk.lidar.foreground_separator import ForegroundSeparator
from roadside_risk.lidar.point_cloud_merge import merge_lidar_from_views
from roadside_risk.lidar.voxelizer import LidarVoxelizer
from roadside_risk.output.json_writer import JSONWriter
from roadside_risk.output.risk_result_writer import RiskResultWriter
from roadside_risk.risk.risk_evaluator import RiskEvaluator
from roadside_risk.scene.zone_manager import ZoneManager
from roadside_risk.sources.base_source import BaseFrameSource
from roadside_risk.sources.offline_dataset_source import OfflineDatasetSource
from roadside_risk.sources.online_device_source import OnlineDeviceSource
from roadside_risk.utils.config import ConfigLoader
from roadside_risk.utils.logging import LoggerFactory
from roadside_risk.visualization.bev_debugger import BEVDebugger
from roadside_risk.visualization.image_debugger import ImageDebugger
from roadside_risk.warning.warning_zone_builder import WarningZoneBuilder


class RoadsideRiskApplication:
    """负责根据运行模式组织数据源、感知融合管线和输出模块。"""

    def __init__(self, config: Dict[str, object], mode: str) -> None:
        """保存运行配置和在线/离线模式。

        Args:
            config: 全局配置字典。
            mode: 运行模式，当前仅支持 `offline`。
        """
        self.config = config
        self.mode = mode
        self.logger = LoggerFactory().get_logger("roadside_risk.app")
        runtime = self._require_dict(config, "runtime")
        self.output_dir = Path(str(runtime.get("output_dir", "outputs/debug")))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.save_visualization = bool(runtime.get("save_visualization", True))
        self.use_car_gps = bool(runtime.get("use_car_gps", False))
        self.vehicle_id = str(runtime.get("vehicle_id", "")).strip()
        self.bsm_bind_ip = str(runtime.get("bsm_udp_ip", "0.0.0.0"))
        self.bsm_udp_port = int(runtime.get("bsm_udp_port", 4000))
        self.bsm_timeout_s = float(runtime.get("bsm_timeout_s", 0.1))
        self.gps_match_distance_m = float(runtime.get("gps_match_distance_m", 6.0))
        fusion_config = self._require_dict(config, "fusion")
        self.fusion_mode = str(fusion_config.get("mode", "lidar_voxel"))
        shrink_cfg = fusion_config.get("bbox_shrink_scale", {})
        self.bbox_shrink_scale = (
            {str(key): float(value) for key, value in shrink_cfg.items()}
            if isinstance(shrink_cfg, dict)
            else {}
        )
        self.cross_view_deduplicator = CrossViewObjectDeduplicator(
            self._require_dict(fusion_config, "cross_view_dedup")
        )
        self.view_zone_bias_applier = ViewZoneBiasApplier(
            self._require_dict(fusion_config, "view_zone_bias")
        )
        image_anchor_config = config.get("image_anchor", {})
        self.image_anchor_config = image_anchor_config

        source_cfg = self._require_dict(config, "source")
        if "height" not in source_cfg or "width" not in source_cfg:
            raise ValueError("source 配置必须包含 height 与 width（所有视角统一的图像高宽）。")
        self.camera_image_height = int(source_cfg["height"])
        self.camera_image_width = int(source_cfg["width"])
        if self.camera_image_height <= 0 or self.camera_image_width <= 0:
            raise ValueError("source.height 与 source.width 必须为正整数。")

        self.source = self._build_source()
        self.detector = self._build_detector()
        self.voxelizer = self._build_voxelizer()
        self.foreground_separator = self._build_foreground_separator_unified()
        self.foreground_separators: Dict[str, ForegroundSeparator] = {}
        self.aggregator = self._build_aggregator()
        self.zone_manager = self._build_zone_manager()
        self.frontier_extractor = self._build_frontier_extractor()
        self.warning_builder = self._build_warning_builder()
        self.id_map_builders: List[IDMapBuilder] = self._build_id_map_builders()
        shape = (self.camera_image_height, self.camera_image_width)
        self.image_shapes: List[Tuple[int, int]] = [shape] * len(self.id_map_builders)
        risk_config = self._require_dict(config, "risk")
        self.risk_evaluator = RiskEvaluator(
            enabled=bool(risk_config.get("enabled", False)),
            config=risk_config,
        )
        self.json_writer = JSONWriter(str(self.output_dir / "json"))
        risk_result_path = runtime.get("risk_result_path")
        self.risk_result_writer = RiskResultWriter(str(risk_result_path))
        self.image_debugger = ImageDebugger()
        lidar_config = self._require_dict(config, "lidar")
        roi_xyz = self._as_float_list(lidar_config["roi_xyz"])
        self.bev_roi_xyz = tuple(roi_xyz)
        self.bev_debugger = BEVDebugger(
            bev_xy_limits=(roi_xyz[0], roi_xyz[1], roi_xyz[2], roi_xyz[3]),
            zone_polygons=self.zone_manager.zone_polygons,
        )
        self.projectors: Dict[str, Projector] = {}
        self.wuxi_registry: Optional[WuxiCalibRegistry] = self._build_wuxi_registry()
        if self.fusion_mode == "image_anchor" and self.wuxi_registry is None:
            raise ValueError("image_anchor 模式当前仅支持 calibration.profile=wuxi。")
        self.bsm_socket: Optional[socket.socket] = None
        if self.use_car_gps:
            self.bsm_socket = build_bsm_socket(self.bsm_bind_ip, self.bsm_udp_port)
        ground_fx = self.image_anchor_config.get("ground_fx")
        if ground_fx is None:
            ground_fx = self.image_anchor_config.get("ground_z", 0.0)
        self.image_anchor_localizer = ImageAnchorLocalizer(
            ground_fx=float(ground_fx),
            clip_to_image=bool(self.image_anchor_config.get("clip_to_image", True)),
            parallel_epsilon=float(self.image_anchor_config.get("parallel_epsilon", 1e-6)),
        )
        self.background_occupancy_stack: Optional[np.ndarray] = None
        self.background_occupancy_view_names: List[str] = []
        self._batch_projector_key: Optional[Tuple[Tuple[str, ...], Tuple[Tuple[int, int], ...]]] = None
        self._batch_rotations: Optional[np.ndarray] = None
        self._batch_translations: Optional[np.ndarray] = None
        self._batch_intrinsics: Optional[np.ndarray] = None

    def run(self, max_frames: Optional[int] = None) -> None:
        """启动主循环并逐帧处理输入。

        Args:
            max_frames: 最大处理帧数，None 表示处理到数据结束。
        """
        self.logger.info("开始运行，mode=%s", self.mode)
        self.source.start()
        processed = 0

        try:
            while True:
                if max_frames is not None and processed >= max_frames:
                    break

                frame_input = None
                for _ in range(5):
                    frame_input = self.source.read()
                    if frame_input is not None:
                        break
                if frame_input is None:
                    self.logger.error("连续 5 次读取帧失败，退出")
                    break

                bsm_data = None
                if self.use_car_gps:
                    bsm_data = read_bsm_data(
                        self.bsm_socket,
                        self.vehicle_id,
                        timeout=self.bsm_timeout_s,
                    )
                frame_result = self._process_frame(frame_input, bsm_data=bsm_data)
                self.json_writer.write_frame(frame_input.frame_id, frame_result)
                self.risk_result_writer.write_latest(
                    frame_id=frame_input.frame_id,
                    timestamp=frame_input.timestamp,
                    active_event=frame_result["active_event"],
                    risk_results=frame_result["risk_results"],
                )
                processed += 1
                self.logger.info("已处理帧 %s", frame_input.frame_id)
        finally:
            self.source.stop()
            if self.bsm_socket is not None:
                self.bsm_socket.close()

    def _process_frame(
        self,
        frame_input: FrameInput,
        bsm_data: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        """处理单帧多视角输入，输出统一 BEV objects。"""
        t_frame = time.perf_counter()
        timings_ms: Dict[str, float] = {}

        views_result: Dict[str, object] = {}
        view_names = [view_input.view_name for view_input in frame_input.views]
        images = [view_input.image for view_input in frame_input.views]

        t0 = time.perf_counter()
        batch_detections = self.detector.detect_batch(images, view_names)
        batch_detections = apply_bbox_shrink_batch(batch_detections, self.bbox_shrink_scale)
        timings_ms["detect_batch"] = (time.perf_counter() - t0) * 1000.0

        foreground_voxels = np.empty((0, 3), dtype=np.float32)
        foreground_voxel_count = 0
        anchor_uv_by_view: List[np.ndarray] = [
            np.empty((0, 2), dtype=np.int32) for _ in frame_input.views
        ]
        anchor_det_ids_by_view: List[np.ndarray] = [
            np.empty(0, dtype=np.int32) for _ in frame_input.views
        ]
        if self.fusion_mode == "image_anchor":
            t0 = time.perf_counter()
            bev_objects, anchor_uv_by_view, anchor_det_ids_by_view = (
                self.image_anchor_localizer.localize_batch(
                    frame_input.views,
                    batch_detections,
                    self.image_shapes,
                    self.wuxi_registry,
                )
            )
            timings_ms["image_anchor_localize"] = (time.perf_counter() - t0) * 1000.0
        else:
            t0 = time.perf_counter()
            id_maps: List[np.ndarray] = []
            for builder, detections in zip(self.id_map_builders, batch_detections):
                id_maps.append(builder.build(detections))
            timings_ms["id_map_build"] = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            lidar_all = merge_lidar_from_views(frame_input.views, self.wuxi_registry)
            timings_ms["lidar_merge"] = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            voxel_centers = self.voxelizer.voxelize(lidar_all)
            timings_ms["voxelize"] = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            foreground_voxels = self.foreground_separator.separate(voxel_centers)
            timings_ms["foreground_separate"] = (time.perf_counter() - t0) * 1000.0
            foreground_voxel_count = int(foreground_voxels.shape[0])

            t0 = time.perf_counter()
            assigned_view_indices, assigned_det_ids = self.aggregator.assign_voxels_by_id_map_priority(
                foreground_voxels,
                frame_input.views,
                self.image_shapes,
                id_maps,
                self._get_projector,
            )
            timings_ms["assign_voxels"] = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            bev_objects = self.aggregator.aggregate_assigned_voxels_to_objects(
                foreground_voxels,
                assigned_view_indices,
                assigned_det_ids,
                batch_detections,
            )
            timings_ms["aggregate_objects"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        self.zone_manager.assign_zone(bev_objects)
        timings_ms["zone_assign"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        bev_objects = self.view_zone_bias_applier.apply(bev_objects, self.zone_manager)
        timings_ms["view_zone_bias"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        bev_objects = self.cross_view_deduplicator.deduplicate(bev_objects)
        timings_ms["cross_view_dedup"] = (time.perf_counter() - t0) * 1000.0
       

        t0 = time.perf_counter()
        for view_input, detections in zip(frame_input.views, batch_detections):
            objects = [obj for obj in bev_objects if obj.view_name == view_input.view_name]
            views_result[view_input.view_name] = {
                "detections_2d": [self._serialize_detection(item) for item in detections],
                "objects_3d": [self._serialize_object(item) for item in objects],
            }
        timings_ms["serialize_views"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        frontier_summaries = self.frontier_extractor.extract(bev_objects, self.zone_manager)
        timings_ms["frontier_extract"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        warning_zones = self.warning_builder.build(frontier_summaries)
        timings_ms["warning_build"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        risk_output = self.risk_evaluator.evaluate(bev_objects, warning_zones)
        timings_ms["risk_evaluate"] = (time.perf_counter() - t0) * 1000.0
        risk_results = risk_output["risk_results"]
        global_active_event = risk_output["active_event"]
        active_event = global_active_event
        bsm_matches: Dict[str, Dict[str, object]] = {}
        if self.use_car_gps:
            if bsm_data:
                bsm_matches, active_event = build_targeted_active_event(
                    bsm_data=bsm_data,
                    bev_objects=bev_objects,
                    risk_results=risk_results,
                    wuxi_registry=self.wuxi_registry,
                    bev_roi_xyz=self.bev_roi_xyz,
                    vehicle_classes=self.risk_evaluator.vehicle_classes,
                    gps_match_distance_m=self.gps_match_distance_m,
                )
            elif self.vehicle_id:
                active_event = build_missing_bsm_event(self.vehicle_id)

        if self.save_visualization:
            t0 = time.perf_counter()
            image_vis_root = self.output_dir / "vis" / "image"
            for view_index, (view_input, detections) in enumerate(
                zip(frame_input.views, batch_detections)
            ):
                path_det_only = (
                    image_vis_root / view_input.view_name / f"{frame_input.frame_id}_detections_only.jpg"
                )
                self.image_debugger.draw_detections_only(
                    view_input.image, detections, str(path_det_only)
                )
                if self.fusion_mode == "image_anchor":
                    uv_vis = anchor_uv_by_view[view_index]
                    det_ids_uv = anchor_det_ids_by_view[view_index]
                    header_lines = [
                        f"foreground_voxels(all)={foreground_voxel_count}",
                        f"image_anchor_points K={uv_vis.shape[0]}",
                    ]
                    point_radius = 4
                else:
                    uv_vis, det_ids_uv = self._foreground_uv_for_view_visualization(
                        view_index=view_index,
                        foreground_voxels=foreground_voxels,
                        assigned_view_indices=assigned_view_indices,
                        assigned_det_ids=assigned_det_ids,
                        view_input=view_input,
                        image_shape=self.image_shapes[view_index],
                    )
                    header_lines = [
                        f"foreground_voxels(all)={foreground_voxel_count}",
                        f"projected_points_in_fov K={uv_vis.shape[0]}",
                    ]
                    point_radius = 1
                path_det_vox = (
                    image_vis_root / view_input.view_name / f"{frame_input.frame_id}_det_voxels.jpg"
                )
                bsm_markers = self._bsm_markers_for_view(bsm_matches, view_input.view_name)
                self.image_debugger.draw(
                    view_input.image,
                    detections,
                    uv_vis,
                    det_ids_uv,
                    str(path_det_vox),
                    header_lines=header_lines,
                    point_radius=point_radius,
                    bsm_markers=bsm_markers,
                )
            timings_ms["vis_image"] = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            bev_root = self.output_dir / "vis" / "bev" / "unified"
            bev_path = bev_root / f"{frame_input.frame_id}.png"
            self.bev_debugger.draw(
                foreground_voxels,
                bev_objects,
                str(bev_path),
                view_name="unified",
                warning_zones=warning_zones,
                frontier_summaries=frontier_summaries,
                risk_results=risk_results,
                foreground_voxel_count=foreground_voxel_count,
                bsm_matches=bsm_matches or None,
            )
            frontier_warning_path = bev_root / f"{frame_input.frame_id}_frontier_warning.png"
            self.bev_debugger.draw_frontier_warning(
                foreground_voxels,
                bev_objects,
                str(frontier_warning_path),
                frontier_summaries=frontier_summaries,
                warning_zones=warning_zones,
                risk_results=risk_results,
                foreground_voxel_count=foreground_voxel_count,
                bsm_matches=bsm_matches or None,
            )
            timings_ms["vis_bev"] = (time.perf_counter() - t0) * 1000.0

        timings_ms["total"] = (time.perf_counter() - t_frame) * 1000.0
        timing_text = " ".join(f"{name}={elapsed:.1f}ms" for name, elapsed in timings_ms.items())
        self.logger.info("帧 %s 耗时: %s", frame_input.frame_id, timing_text)

        return {
            "frame_id": frame_input.frame_id,
            "views": views_result,
            "objects_bev": [self._serialize_object(item) for item in bev_objects],
            "foreground_voxel_count": foreground_voxel_count,
            "frontier_summaries": frontier_summaries,
            "warning_zones": warning_zones,
            "risk_results": risk_results,
            "active_event": active_event,
            "global_active_event": global_active_event,
            "bsm_data": bsm_data,
            "bsm_matches": bsm_matches,
        }

    def _save_image_visualization(
        self,
        frame_id: str,
        view_name: str,
        image: np.ndarray,
        detections: List[Detection2D],
        uv: np.ndarray,
        det_ids_for_uv: Optional[np.ndarray],
    ) -> None:
        """保存图像调试可视化。"""
        image_path = self.output_dir / "vis" / "image" / view_name / f"{frame_id}.jpg"
        self.image_debugger.draw(image, detections, uv, det_ids_for_uv, str(image_path))

    def _get_projector(self, view_name: str, calib: Dict[str, object]) -> object:
        """按视角缓存投影器；wuxi 模式下 BEV 体素走复合外参适配器。"""
        if self.wuxi_registry is not None:
            adapter = self.projectors.get(view_name)
            if adapter is None:
                adapter = self.wuxi_registry.get_projector_adapter(view_name)
                self.projectors[view_name] = adapter
            return adapter
        projector = self.projectors.get(view_name)
        if projector is None:
            projector = Projector(calib)
            self.projectors[view_name] = projector
        return projector

    def _foreground_uv_for_view_visualization(
        self,
        view_index: int,
        foreground_voxels: np.ndarray,
        assigned_view_indices: np.ndarray,
        assigned_det_ids: np.ndarray,
        view_input: ViewInput,
        image_shape: Tuple[int, int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """将前景体素投影到指定视角图像，并生成与 uv 逐行对应的 det_id（本 view 命中时有效）。"""
        if foreground_voxels.size == 0:
            return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.int32)

        voxel_count = foreground_voxels.shape[0]
        original_indices = np.arange(voxel_count, dtype=np.int64)
        projector = self._get_projector(view_input.view_name, view_input.calib)
        uv, valid_original_indices = projector.project_voxels_with_indices(
            foreground_voxels,
            original_indices,
            image_shape,
        )
        if uv.size == 0:
            return uv, np.empty(0, dtype=np.int32)

        det_ids_for_uv = np.full(uv.shape[0], -1, dtype=np.int32)
        av = assigned_view_indices[valid_original_indices]
        matched = av == np.int16(view_index)
        if np.any(matched):
            det_ids_for_uv[matched] = assigned_det_ids[valid_original_indices[matched]].astype(
                np.int32,
                copy=False,
            )
        return uv, det_ids_for_uv

    def _build_id_map_builders(self) -> List[IDMapBuilder]:
        """在应用启动时为每个视角构造 IDMapBuilder（共用 source.height/width）。"""
        source_config = self._require_dict(self.config, "source")
        views = source_config.get("views")
        if not isinstance(views, list) or not views:
            raise ValueError("source.views 必须为非空列表。")
        fusion_config = self.config.get("fusion")
        dtype: object = np.int16
        if isinstance(fusion_config, dict) and fusion_config.get("id_map_dtype") is not None:
            dtype = np.dtype(str(fusion_config["id_map_dtype"]))
        return [
            IDMapBuilder(self.camera_image_height, self.camera_image_width, dtype=dtype)
            for _ in views
        ]

    def _separate_foreground_batch(
        self,
        voxel_centers: np.ndarray,
        voxel_view_indices: np.ndarray,
        view_names: List[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """批量前景分离，多视角共享一次数组查表。"""
        if voxel_centers.size == 0:
            return voxel_centers, voxel_view_indices

        if not self.foreground_separators:
            self.foreground_separators = self._build_foreground_separators()
        reference_separator = self.foreground_separators[view_names[0]]
        indices = reference_separator.centers_to_indices(voxel_centers)
        valid = np.all((indices >= 0) & (indices < reference_separator.grid_shape), axis=1)
        background_mask = np.zeros(voxel_centers.shape[0], dtype=bool)
        if np.any(valid):
            occupancy_stack = self._get_background_occupancy_stack(view_names)
            valid_indices = indices[valid]
            valid_views = voxel_view_indices[valid]
            background_mask[valid] = occupancy_stack[
                valid_views,
                valid_indices[:, 0],
                valid_indices[:, 1],
                valid_indices[:, 2],
            ]
        foreground_mask = ~background_mask
        return (
            voxel_centers[foreground_mask].astype(np.float32, copy=False),
            voxel_view_indices[foreground_mask].astype(np.int32, copy=False),
        )

    def _get_background_occupancy_stack(self, view_names: List[str]) -> np.ndarray:
        """按当前 view 顺序缓存背景 occupancy stack。"""
        if (
            self.background_occupancy_stack is None
            or self.background_occupancy_view_names != view_names
        ):
            self.background_occupancy_stack = np.stack(
                [
                    self.foreground_separators[view_name].background_occupancy
                    for view_name in view_names
                ],
                axis=0,
            )
            self.background_occupancy_view_names = list(view_names)
        return self.background_occupancy_stack

    def _project_foreground_batch(
        self,
        foreground_voxels: np.ndarray,
        foreground_view_indices: np.ndarray,
        view_inputs: List[ViewInput],
        image_shapes: List[Tuple[int, int]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """批量把多视角前景体素投影到对应图像平面。"""
        if foreground_voxels.size == 0:
            return (
                np.empty((0, 2), dtype=np.int32),
                np.empty((0, 3), dtype=np.float32),
                np.empty(0, dtype=np.int32),
            )

        key: Tuple[Tuple[str, ...], Tuple[Tuple[int, int], ...]] = (
            tuple(view_input.view_name for view_input in view_inputs),
            tuple(image_shapes),
        )
        if key != self._batch_projector_key or self._batch_rotations is None:
            projectors = [
                self._get_projector(view_input.view_name, view_input.calib)
                for view_input in view_inputs
            ]
            self._batch_rotations = np.stack(
                [projector.rotation_lidar_to_cam for projector in projectors],
                axis=0,
            )
            self._batch_translations = np.stack(
                [projector.translation_lidar_to_cam.reshape(3) for projector in projectors],
                axis=0,
            )
            self._batch_intrinsics = np.stack([projector.cam_k for projector in projectors], axis=0)
            self._batch_projector_key = key

        rotations = self._batch_rotations
        translations = self._batch_translations
        intrinsics = self._batch_intrinsics

        points = foreground_voxels[:, :3].astype(np.float32, copy=False)
        view_indices = foreground_view_indices.astype(np.int32, copy=False)
        points_cam = (
            np.einsum("nij,nj->ni", rotations[view_indices], points)
            + translations[view_indices]
        )
        positive_depth = points_cam[:, 2] > 0
        if not np.any(positive_depth):
            return (
                np.empty((0, 2), dtype=np.int32),
                np.empty((0, 3), dtype=np.float32),
                np.empty(0, dtype=np.int32),
            )

        points_cam = points_cam[positive_depth]
        points_lidar_valid = points[positive_depth]
        view_indices_valid = view_indices[positive_depth]
        normalized = points_cam / points_cam[:, 2:3]
        uv_float = np.einsum(
            "nij,nj->ni",
            intrinsics[view_indices_valid],
            normalized,
        )[:, :2]
        uv = np.floor(uv_float).astype(np.int32)
        heights = np.asarray([shape[0] for shape in image_shapes], dtype=np.int32)
        widths = np.asarray([shape[1] for shape in image_shapes], dtype=np.int32)
        in_image = (
            (uv[:, 0] >= 0)
            & (uv[:, 0] < widths[view_indices_valid])
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < heights[view_indices_valid])
        )
        return (
            uv[in_image],
            points_lidar_valid[in_image].astype(np.float32, copy=False),
            view_indices_valid[in_image].astype(np.int32, copy=False),
        )

    def _build_source(self) -> BaseFrameSource:
        """构建数据源。"""
        source_config = self._require_dict(self.config, "source")
        if self.mode == "offline":
            return OfflineDatasetSource(source_config)
        if self.mode == "online":
            return OnlineDeviceSource(source_config)
        raise ValueError(f"不支持的 mode: {self.mode}")

    def _build_detector(self) -> object:
        """构建检测器。"""
        detector_config = self._require_dict(self.config, "detector")
        detector_type = str(detector_config.get("type", "yolov8"))

        if detector_type == "mock":
            return MockDetector()

        class_groups = {
            "person": self._as_str_list(
                detector_config.get("coco_person_names", ["person"])
            ),
            "vehicle": self._as_str_list(
                detector_config.get(
                    "coco_vehicle_names",
                    ["car", "truck", "bus", "motorcycle", "bicycle"],
                )
            ),
        }

        runtime_config = self._require_dict(self.config, "runtime")

        return YOLODetector(
            checkpoint=str(detector_config["checkpoint"]),
            conf_threshold=float(detector_config.get("conf_threshold", 0.25)),
            iou_threshold=float(detector_config.get("iou_threshold", 0.45)),
            class_groups=class_groups,
            device=str(runtime_config.get("device", "cpu")),
            imgsz=int(detector_config.get("imgsz", 640)),
            half=bool(detector_config.get("half", False)),
            agnostic_nms=bool(detector_config.get("agnostic_nms", False)),
        )

    def _build_voxelizer(self) -> LidarVoxelizer:
        """构建体素化器。"""
        lidar_config = self._require_dict(self.config, "lidar")
        return LidarVoxelizer(
            voxel_size_xyz=self._as_float_list(lidar_config["voxel_size_xyz"]),
            roi_xyz=self._as_float_list(lidar_config["roi_xyz"]),
        )

    def _build_foreground_separator_unified(self) -> ForegroundSeparator:
        """构建统一 BEV 前景分离器。"""
        foreground_config = self._require_dict(self.config, "foreground")
        lidar_config = self._require_dict(self.config, "lidar")
        mode = str(foreground_config.get("mode", "static_background_diff"))
        if mode != "static_background_diff":
            raise ValueError("当前版本仅支持 foreground.mode=static_background_diff。")

        threshold = float(foreground_config.get("background_distance_threshold", 0.25))
        return ForegroundSeparator(
            static_background_path=self._resolve_unified_background_path(
                foreground_config,
                lidar_config,
            ),
            threshold=threshold,
            voxel_size_xyz=self._as_float_list(lidar_config["voxel_size_xyz"]),
            roi_xyz=self._as_float_list(lidar_config["roi_xyz"]),
        )

    def _resolve_unified_background_path(
        self,
        foreground_config: Dict[str, object],
        lidar_config: Dict[str, object],
    ) -> str:
        """唯一静态背景 occupancy：仅使用统一 ``background_occupancy.npy`` 路径。"""
        path = lidar_config.get("static_background_path")
        if path is None:
            path = foreground_config.get("static_background_path")
        if path is None or str(path).strip() == "":
            raise ValueError(
                "必须在 lidar.static_background_path（推荐）或 foreground.static_background_path "
                "中配置统一背景文件，例如离线脚本生成的 background_occupancy.npy。"
            )
        return str(path)

    def _build_foreground_separators(self) -> Dict[str, ForegroundSeparator]:
        """按视角构建前景分离器（旧路径兼容）；各视角共用同一份统一背景 occupancy。"""
        foreground_config = self._require_dict(self.config, "foreground")
        lidar_config = self._require_dict(self.config, "lidar")
        mode = str(foreground_config.get("mode", "static_background_diff"))
        if mode != "static_background_diff":
            raise ValueError("当前版本仅支持 foreground.mode=static_background_diff。")

        unified_background_path = self._resolve_unified_background_path(
            foreground_config,
            lidar_config,
        )
        source_config = self._require_dict(self.config, "source")
        views = source_config.get("views")
        if not isinstance(views, list):
            raise ValueError("source.views 必须是列表。")

        threshold = float(foreground_config.get("background_distance_threshold", 0.25))
        separators: Dict[str, ForegroundSeparator] = {}
        for view in views:
            if not isinstance(view, dict):
                raise ValueError("source.views 中的每个元素必须是字典。")
            view_name = str(view["name"])
            separators[view_name] = ForegroundSeparator(
                static_background_path=unified_background_path,
                threshold=threshold,
                voxel_size_xyz=self._as_float_list(lidar_config["voxel_size_xyz"]),
                roi_xyz=self._as_float_list(lidar_config["roi_xyz"]),
            )
        return separators

    def _build_wuxi_registry(self) -> Optional[WuxiCalibRegistry]:
        """若 calibration.profile=wuxi，加载无锡双雷达标定注册表。"""
        calibration_config = self.config.get("calibration")
        if not isinstance(calibration_config, dict):
            return None
        if str(calibration_config.get("profile", "")) != "wuxi":
            return None
        source_config = self._require_dict(self.config, "source")
        views = source_config.get("views")
        if not isinstance(views, list) or not views:
            raise ValueError("wuxi 模式需要 source.views 非空列表。")
        view_names = [str(view["name"]) for view in views if isinstance(view, dict)]
        lidar_config = self._require_dict(self.config, "lidar")
        registry = WuxiCalibRegistry.from_config(
            calibration_config,
            view_names,
            bev_roi_xyz=self._as_float_list(lidar_config["roi_xyz"]),
        )
        self.logger.info(
            "Wuxi 标定: apply_flat=%s calib_root=%s",
            registry.apply_flat,
            registry.calib_root,
        )
        for view_name in view_names:
            pre_min = registry.sensor_pre_roi_min_xyz.get(view_name)
            if pre_min is None:
                continue
            self.logger.info(
                "  %s pre-ROI: min=%s max=%s",
                view_name,
                pre_min.tolist(),
                registry.sensor_pre_roi_max_xyz[view_name].tolist(),
            )
        return registry

    def _build_aggregator(self) -> ProjectedVoxelAggregator:
        """构建投影体素聚合器。"""
        fusion_config = self._require_dict(self.config, "fusion")
        min_voxel_count = self._require_dict(fusion_config, "min_voxel_count")
        return ProjectedVoxelAggregator(
            min_voxel_count={str(key): int(value) for key, value in min_voxel_count.items()},
            aggregation=str(fusion_config.get("aggregation", "mean")),
        )

    def _build_zone_manager(self) -> ZoneManager:
        """构建场景区域管理器。"""
        scene_config = self._require_dict(self.config, "scene")
        return ZoneManager(scene_config)

    def _build_frontier_extractor(self) -> PedestrianFrontierExtractor:
        """构建外圈行人提取器。"""
        frontier_config = self._require_dict(self.config, "frontier")
        return PedestrianFrontierExtractor(frontier_config)

    def _build_warning_builder(self) -> WarningZoneBuilder:
        """构建危险区生成器。"""
        warning_config = self._require_dict(self.config, "warning")
        return WarningZoneBuilder(warning_config)

    def _bsm_markers_for_view(
        self,
        bsm_matches: Dict[str, Dict[str, object]],
        view_name: str,
    ) -> Optional[List[Tuple[int, int, str]]]:
        """为指定视角生成 BSM GPS 图像标记。"""
        reference_view = (
            self.wuxi_registry.reference_view
            if self.wuxi_registry is not None
            else "view1"
        )
        if not bsm_matches or view_name != reference_view:
            return None

        markers: List[Tuple[int, int, str]] = []
        for vehicle_id, match in bsm_matches.items():
            bsm_view_uv = match.get("bsm_view1_uv")
            if not isinstance(bsm_view_uv, list) or len(bsm_view_uv) < 2:
                continue
            label = f"BSM:{vehicle_id}"
            matched_det_id = match.get("matched_det_id")
            if matched_det_id is not None:
                label += f"->{matched_det_id}"
            markers.append((int(bsm_view_uv[0]), int(bsm_view_uv[1]), label))
        return markers or None

    def _serialize_detection(self, detection: Detection2D) -> Dict[str, object]:
        """把检测结果转换为 JSON 友好结构。"""
        return {
            "det_id": detection.det_id,
            "class_name": detection.class_name,
            "class_id": detection.class_id,
            "score": detection.score,
            "bbox_xyxy": detection.bbox_xyxy.astype(float).tolist(),
        }

    def _serialize_object(self, object_3d: Object3D) -> Dict[str, object]:
        """把 3D 目标转换为 JSON 友好结构。"""
        return {
            "det_id": object_3d.det_id,
            "view_name": object_3d.view_name,
            "class_name": object_3d.class_name,
            "score": object_3d.score,
            "xyz": object_3d.xyz.astype(float).tolist(),
            "voxel_count": object_3d.voxel_count,
            "has_lidar_support": object_3d.has_lidar_support,
            "zone_name": object_3d.zone_name,
        }

    def _require_dict(self, container: Dict[str, object], key: str) -> Dict[str, object]:
        """读取字典类型配置项。"""
        value = container.get(key)
        if not isinstance(value, dict):
            raise ValueError(f"配置项 `{key}` 必须是字典。")
        return value

    def _as_float_list(self, value: object) -> List[float]:
        """把配置项转换为 float 列表。"""
        if not isinstance(value, list):
            raise ValueError("配置项必须是列表。")
        return [float(item) for item in value]

    def _as_str_list(self, value: object) -> List[str]:
        """把配置项转换为字符串列表。"""
        if not isinstance(value, list):
            raise ValueError("配置项必须是列表。")
        return [str(item) for item in value]


def build_arg_parser() -> argparse.ArgumentParser:
    """创建命令行参数解析器。"""
    parser = argparse.ArgumentParser(description="Roadside risk offline pipeline")
    parser.add_argument("--mode", type=str, default="offline", help="运行模式，当前仅支持 offline。")
    parser.add_argument("--config", type=str, required=True, help="YAML 配置文件路径。")
    parser.add_argument("--output-dir", type=str, default=None, help="覆盖配置中的输出目录。")
    parser.add_argument("--max-frames", type=int, default=None, help="最大处理帧数。")
    return parser


def main() -> None:
    """命令行入口。"""
    args = build_arg_parser().parse_args()
    config = ConfigLoader().load(args.config)
    runtime = config.get("runtime")
    if not isinstance(runtime, dict):
        raise ValueError("配置文件缺少 runtime 字段。")

    if args.output_dir is not None:
        runtime["output_dir"] = args.output_dir
    if args.max_frames is not None:
        runtime["max_frames"] = args.max_frames

    application = RoadsideRiskApplication(config=config, mode=args.mode)
    max_frames = int(runtime["max_frames"]) if "max_frames" in runtime else None
    application.run(max_frames=max_frames)


if __name__ == "__main__":
    main()

# python -m roadside_risk.main \
#   --mode offline \
#   --config configs/sample_offline_wuhan.yaml \
#   --output-dir outputs/debug \
#   --max-frames 10                         validation on offline dataset

# python -m roadside_risk.offline.collect_online_dataset \
#   --config configs/sample_collect_wuxi.yaml                   collect data

# python -m roadside_risk.main 
# --mode online 
# --config configs/sample_online_wuxi.yaml 
# --output-dir outputs/wuxi            run online