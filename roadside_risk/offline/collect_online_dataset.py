"""在线采集双 view 图像与 LiDAR，落盘为 offline 可读格式。

用法:
  python -m roadside_risk.offline.collect_online_dataset --config configs/sample_collect_wuhan.yaml

停止方式:
  - 达到 collect.max_frames
  - Ctrl+C 手动停止
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Dict, List

import numpy as np

from roadside_risk.domain.models import FrameInput
from roadside_risk.io.dataset_writer import DatasetWriter
from roadside_risk.sources.online_device_source import OnlineDeviceSource
from roadside_risk.utils.config import ConfigLoader


def _require_dict(container: Dict[str, object], key: str) -> Dict[str, object]:
    value = container.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"配置项 `{key}` 必须是字典。")
    return value


def _frame_is_valid(frame_input: FrameInput, view_names: List[str]) -> bool:
    if len(frame_input.views) != len(view_names):
        print(f"跳过: view 数量不一致，期望 {len(view_names)}，实际 {len(frame_input.views)}")
        return False

    for view_input in frame_input.views:
        if view_input.image is None or view_input.image.size == 0:
            print(f"跳过: view={view_input.view_name} 图像为空")
            return False
        if view_input.lidar_xyz.size == 0:
            print(f"跳过: view={view_input.view_name} 点云为空")
            return False
    return True


def collect_dataset(config_path: str) -> int:
    """执行采集，返回成功保存的帧数。"""
    config = ConfigLoader().load(config_path)
    collect_cfg = _require_dict(config, "collect")
    source_cfg = _require_dict(config, "source")

    output_root = str(collect_cfg["output_root"])
    max_frames = int(collect_cfg.get("max_frames", 1000))
    interval_sec = float(collect_cfg.get("interval_sec", 0.0))
    warmup_frames = int(collect_cfg.get("warmup_frames", 0))
    image_dir_template = str(collect_cfg.get("image_dir_template", "frame/{view_name}"))
    lidar_dir_template = str(collect_cfg.get("lidar_dir_template", "pointcloud/{view_name}"))

    views = source_cfg.get("views")
    if not isinstance(views, list) or not views:
        raise ValueError("source.views 必须为非空列表。")
    view_names = [str(view["name"]) for view in views]

    writer = DatasetWriter(
        output_root=output_root,
        view_names=view_names,
        image_dir_template=image_dir_template,
        lidar_dir_template=lidar_dir_template,
    )
    source = OnlineDeviceSource(source_cfg)

    saved = 0
    warmup_remaining = max(0, warmup_frames)

    print(f"输出目录: {output_root}")
    print(f"max_frames={max_frames}, interval_sec={interval_sec}, warmup_frames={warmup_frames}")
    print("按 Ctrl+C 可提前停止。")

    source.start()
    try:
        while saved < max_frames:
            try:
                frame = source.read()
            except Exception as exc:
                print(f"异常跳过: 读取失败 -> {exc}", file=sys.stderr)
                time.sleep(0.01)
                continue

            if frame is None:
                print("跳过: 当前帧读取为空（相机或 LiDAR 未就绪）")
                time.sleep(0.01)
                continue

            if not _frame_is_valid(frame, view_names):
                time.sleep(0.01)
                continue

            if warmup_remaining > 0:
                warmup_remaining -= 1
                done = warmup_frames - warmup_remaining
                print(f"预热中 {done}/{warmup_frames}")
                if interval_sec > 0:
                    time.sleep(interval_sec)
                continue

            frame_id = f"{saved + 1:06d}"
            try:
                writer.save_frame(frame_id, frame)
            except Exception as exc:
                print(f"异常跳过: 保存 {frame_id} 失败 -> {exc}", file=sys.stderr)
                time.sleep(0.01)
                continue

            saved += 1
            point_counts = {
                view.view_name: int(view.lidar_xyz.shape[0]) for view in frame.views
            }
            print(f"已采集 {saved}/{max_frames} 帧 -> {frame_id}  点云数={point_counts}")

            if interval_sec > 0:
                time.sleep(interval_sec)
    except KeyboardInterrupt:
        print("\n收到手动停止信号。")
    finally:
        try:
            source.stop()
        except Exception as exc:
            print(f"停止数据源时异常: {exc}", file=sys.stderr)

    print(f"采集结束，共保存 {saved} 帧到 {output_root}")
    return saved


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect online multi-view image and LiDAR dataset")
    parser.add_argument("--config", type=str, required=True, help="采集配置文件路径。")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    collect_dataset(config_path=args.config)


if __name__ == "__main__":
    main()
