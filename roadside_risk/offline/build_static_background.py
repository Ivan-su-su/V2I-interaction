"""多视角 LiDAR 离线静态背景：每帧合并各 view 点云后统计，输出统一 BEV occupancy。

用法：
  python -m roadside_risk.offline.build_static_background --config <yaml>

输出默认为 ``background_builder.output_dir/background_occupancy.npy``（与运行时
``merge_lidar_from_views`` + 统一体素化一致）。请在主配置 ``lidar.static_background_path``
指向该文件。
"""

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

from roadside_risk.offline.background_builder import StaticBackgroundBuilder
from roadside_risk.utils.config import ConfigLoader


def _require_dict(container: Dict[str, object], key: str) -> Dict[str, object]:
    """读取字典类型配置项。"""
    value = container.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"配置项 `{key}` 必须是字典。")
    return value


def _require_list(container: Dict[str, object], key: str) -> List[object]:
    """读取列表类型配置项。"""
    value = container.get(key)
    if not isinstance(value, list):
        raise ValueError(f"配置项 `{key}` 必须是列表。")
    return value


def _natural_key(value: str) -> List[object]:
    """生成自然排序 key。"""
    parts: List[object] = []
    current = ""
    is_digit = value[:1].isdigit()
    for char in value:
        if char.isdigit() == is_digit:
            current += char
        else:
            parts.append(int(current) if is_digit else current)
            current = char
            is_digit = char.isdigit()
    if current:
        parts.append(int(current) if is_digit else current)
    return parts


def _list_lidar_files(root: Path, lidar_dir: str) -> List[str]:
    """列出单个视角下的 LiDAR 文件。"""
    directory = root / lidar_dir
    if not directory.is_dir():
        raise FileNotFoundError(f"点云目录不存在: {directory}")

    lidar_files = sorted(
        [
            path
            for path in directory.iterdir()
            if path.suffix.lower() in {".pcd", ".npy", ".bin"}
        ],
        key=lambda path: _natural_key(path.stem),
    )
    return [str(path) for path in lidar_files]


def build_backgrounds(config_path: str, max_frames: int = 0) -> None:
    """按配置构建统一 BEV 静态背景。

    Args:
        config_path: 配置文件路径。
        max_frames: 若大于 0，则只用前 `max_frames` 帧构建背景。
    """
    config = ConfigLoader().load(config_path)
    source_config = _require_dict(config, "source")
    lidar_config = _require_dict(config, "lidar")
    foreground_config = _require_dict(config, "foreground")
    background_config = _require_dict(config, "background_builder")
    views = _require_list(source_config, "views")
    root = Path(str(source_config["root"]))
    output_dir = Path(str(background_config["output_dir"]))

    voxel_size_xyz = [float(value) for value in lidar_config["voxel_size_xyz"]]  # type: ignore[index]
    background_threshold = float(foreground_config.get("background_distance_threshold", 0.25))
    default_dilation_radius = max(0, int(np.floor(background_threshold / min(voxel_size_xyz))))
    builder = StaticBackgroundBuilder(
        voxel_size_xyz=voxel_size_xyz,
        roi_xyz=[float(value) for value in lidar_config["roi_xyz"]],  # type: ignore[index]
        min_occurrence_count=int(background_config.get("min_occurrence_count", 3)),
        min_occurrence_ratio=float(background_config.get("min_occurrence_ratio", 0.7)),
        dilation_radius_voxels=int(
            background_config.get("dilation_radius_voxels", default_dilation_radius)
        ),
        dilation_distance_m=float(
            background_config.get("dilation_distance_m", background_threshold)
        ),
    )

    lidar_files_by_view: List[List[str]] = []
    for view in views:
        if not isinstance(view, dict):
            raise ValueError("source.views 中的每个元素必须是字典。")
        lidar_paths = _list_lidar_files(root, str(view["lidar_dir"]))
        if max_frames > 0:
            lidar_paths = lidar_paths[:max_frames]
        lidar_files_by_view.append(lidar_paths)

    if not lidar_files_by_view:
        raise ValueError("source.views 不能为空。")

    n_views = len(lidar_files_by_view)
    frame_count = min(len(paths) for paths in lidar_files_by_view)
    if frame_count <= 0:
        raise ValueError("没有可用于构建背景的 LiDAR 文件。")

    # 每一同步帧：长度为 n_views 的路径列表，依次为各 view 的 LiDAR；合并后再体素化。
    lidar_path_groups = [
        [view_paths[frame_index] for view_paths in lidar_files_by_view]
        for frame_index in range(frame_count)
    ]
    output_name = str(background_config.get("output_filename", "background_occupancy.npy"))
    out_path = output_dir / output_name
    background_occupancy = builder.build_from_frame_groups(lidar_path_groups)
    builder.save(background_occupancy, str(out_path))
    print(
        f"统一 BEV 背景已写入 {out_path} ，"
        f"占用体素约 {int(background_occupancy.sum())}（{n_views} 个 view 按帧合并后统计）。"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """创建命令行解析器。"""
    parser = argparse.ArgumentParser(description="Build unified static LiDAR background")
    parser.add_argument("--config", type=str, required=True, help="配置文件路径。")
    parser.add_argument("--max-frames", type=int, default=0, help="用于构建背景的最大帧数。")
    return parser


def main() -> None:
    """命令行入口。"""
    args = build_arg_parser().parse_args()
    build_backgrounds(config_path=args.config, max_frames=args.max_frames)


if __name__ == "__main__":
    main()
