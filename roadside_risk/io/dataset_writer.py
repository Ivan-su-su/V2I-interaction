"""采集数据落盘。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

from roadside_risk.domain.models import FrameInput


class DatasetWriter:
    """将 FrameInput 写入与 offline 对齐的目录结构。"""

    def __init__(
        self,
        output_root: str,
        view_names: List[str],
        image_dir_template: str = "frame/{view_name}",
        lidar_dir_template: str = "pointcloud/{view_name}",
    ) -> None:
        self.output_root = Path(output_root)
        self.view_names = list(view_names)
        self.image_dirs: Dict[str, Path] = {}
        self.lidar_dirs: Dict[str, Path] = {}

        for view_name in self.view_names:
            image_dir = self.output_root / image_dir_template.format(view_name=view_name)
            lidar_dir = self.output_root / lidar_dir_template.format(view_name=view_name)
            image_dir.mkdir(parents=True, exist_ok=True)
            lidar_dir.mkdir(parents=True, exist_ok=True)
            self.image_dirs[view_name] = image_dir
            self.lidar_dirs[view_name] = lidar_dir

    def save_frame(self, frame_id: str, frame_input: FrameInput) -> None:
        """保存一帧多视角图像与点云。"""
        import cv2  # type: ignore[import-not-found]

        for view_input in frame_input.views:
            view_name = view_input.view_name
            image_path = self.image_dirs[view_name] / f"{frame_id}.jpg"
            lidar_path = self.lidar_dirs[view_name] / f"{frame_id}.npy"

            cv2.imwrite(str(image_path), view_input.image.copy())
            np.save(lidar_path, view_input.lidar_xyz[:, :3].astype(np.float32, copy=False))
