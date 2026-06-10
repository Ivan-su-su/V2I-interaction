"""单帧流水线各阶段耗时测量（使用 time.perf_counter）。"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from roadside_risk.datasets.custom_folder_dataset import CustomFolderDataset
from roadside_risk.domain.models import FrameInput
from roadside_risk.domain.models import Object3D
from roadside_risk.main import RoadsideRiskApplication
from roadside_risk.utils.config import ConfigLoader


def _now() -> float:
    return time.perf_counter()


def profile_frame(app: RoadsideRiskApplication, frame_input: FrameInput) -> Dict[str, float]:
    """复现 `_process_frame` 主路径并记录各段耗时（秒）。"""
    timings: Dict[str, float] = {}
    views_result: Dict[str, object] = {}
    all_objects: List[Object3D] = []
    bev_draw_queue: List[Tuple[str, np.ndarray, List[Object3D]]] = []

    view_names = [view_input.view_name for view_input in frame_input.views]
    images = [view_input.image for view_input in frame_input.views]
    image_shapes = [(int(image.shape[0]), int(image.shape[1])) for image in images]

    t0 = _now()
    batch_detections = app.detector.detect_batch(images, view_names)
    timings["1_yolo_detect_batch"] = _now() - t0

    t0 = _now()
    voxel_centers, voxel_view_indices = app.voxelizer.voxelize_batch(
        [view_input.lidar_xyz for view_input in frame_input.views]
    )
    timings["2_voxelize_batch"] = _now() - t0

    t0 = _now()
    foreground_voxels, foreground_view_indices = app._separate_foreground_batch(
        voxel_centers,
        voxel_view_indices,
        view_names,
    )
    timings["3_foreground_occupancy_batch"] = _now() - t0

    t0 = _now()
    uv_all, xyz_valid_all, uv_view_indices = app._project_foreground_batch(
        foreground_voxels,
        foreground_view_indices,
        frame_input.views,
        image_shapes,
    )
    timings["4_project_foreground_batch"] = _now() - t0

    t0 = _now()
    objects_by_view, det_ids_for_uv_by_view = app.aggregator.aggregate_batch(
        batch_detections,
        uv_all,
        xyz_valid_all,
        uv_view_indices,
        image_shapes,
    )
    timings["5_aggregate_batch_bbox_match"] = _now() - t0

    t0 = _now()
    flat_objects = [obj for objs in objects_by_view for obj in objs]
    app.zone_manager.assign_zone(flat_objects)
    timings["6_zone_assign_zone_batch"] = _now() - t0

    t_masks = 0.0
    t_img = 0.0
    t_ser = 0.0
    for view_index, (view_input, detections) in enumerate(
        zip(frame_input.views, batch_detections)
    ):
        t0 = _now()
        view_mask = uv_view_indices == view_index
        foreground_mask = foreground_view_indices == view_index
        uv = uv_all[view_mask]
        foreground_voxels_for_view = foreground_voxels[foreground_mask]
        det_ids_for_uv = det_ids_for_uv_by_view[view_index]
        objects = objects_by_view[view_index]
        all_objects.extend(objects)
        t_masks += _now() - t0

        if app.save_visualization:
            t0 = _now()
            app._save_image_visualization(
                frame_id=frame_input.frame_id,
                view_name=view_input.view_name,
                image=view_input.image,
                detections=detections,
                uv=uv,
                det_ids_for_uv=det_ids_for_uv,
            )
            bev_draw_queue.append(
                (view_input.view_name, foreground_voxels_for_view, objects),
            )
            t_img += _now() - t0

        t0 = _now()
        views_result[view_input.view_name] = {
            "detections_2d": [app._serialize_detection(item) for item in detections],
            "objects_3d": [app._serialize_object(item) for item in objects],
        }
        t_ser += _now() - t0

    timings["7a_view_masks_extend"] = t_masks
    timings["7b_image_vis_optional"] = t_img
    timings["7c_json_dict_serialize"] = t_ser

    t0 = _now()
    frontier_summaries = app.frontier_extractor.extract(all_objects, app.zone_manager)
    timings["8_frontier_extract"] = _now() - t0

    t0 = _now()
    warning_zones = app.warning_builder.build(frontier_summaries)
    timings["9_warning_build"] = _now() - t0

    t0 = _now()
    risk_output = app.risk_evaluator.evaluate(all_objects, warning_zones)
    risk_results = risk_output["risk_results"]
    timings["10_risk_evaluate"] = _now() - t0

    t0 = _now()
    if app.save_visualization:
        for view_name, fg_vox, objects in bev_draw_queue:
            bev_path = (
                app.output_dir
                / "vis"
                / "bev"
                / view_name
                / f"{frame_input.frame_id}.png"
            )
            app.bev_debugger.draw(
                fg_vox,
                objects,
                str(bev_path),
                view_name=view_name,
                warning_zones=warning_zones,
                frontier_summaries=frontier_summaries,
                risk_results=risk_results,
            )
    timings["11_bev_vis_optional"] = _now() - t0

    timings["_total_profiled"] = sum(
        value for key, value in timings.items() if not key.startswith("_")
    )
    return timings


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile one frame pipeline timing")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument(
        "--with-viz",
        action="store_true",
        help="打开 save_visualization（计入图像+BEV 保存时间）",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = ConfigLoader().load(args.config)
    runtime = config.setdefault("runtime", {})
    if not isinstance(runtime, dict):
        raise ValueError("runtime 必须是字典")
    runtime["save_visualization"] = bool(args.with_viz)
    runtime["output_dir"] = str(
        Path(str(runtime.get("output_dir", "outputs/debug"))) / "profile_scratch"
    )
    Path(runtime["output_dir"]).mkdir(parents=True, exist_ok=True)

    app = RoadsideRiskApplication(config=config, mode="offline")
    source_cfg = app._require_dict(config, "source")
    views = source_cfg["views"]
    if not isinstance(views, list):
        raise ValueError("source.views 必须是列表")
    dataset = CustomFolderDataset(str(source_cfg["root"]), views)
    frame_input = dataset.get_frame(args.frame_index)

    print(f"frame_id={frame_input.frame_id!r} index={args.frame_index}")
    times = profile_frame(app, frame_input)
    total = times["_total_profiled"]
    ordered = sorted((k, v) for k, v in times.items() if not k.startswith("_"))

    print("\n--- latency (seconds) ---")
    for name, sec in ordered:
        pct = 100.0 * sec / total if total > 0 else 0.0
        print(f"  {name:40s} {sec*1000:10.3f} ms  ({pct:5.1f}%)")
    print(f"\n  {'TOTAL (sum of stages)':40s} {total*1000:10.3f} ms")


if __name__ == "__main__":
    main()
