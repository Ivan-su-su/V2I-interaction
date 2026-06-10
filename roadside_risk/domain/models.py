"""核心数据结构定义。"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class Detection2D:
    """单个相机视角下的 2D 检测框结果。"""

    det_id: int
    view_name: str
    class_name: str
    class_id: int
    score: float
    bbox_xyxy: np.ndarray


@dataclass
class Object3D:
    """由投影前景体素聚合得到的 3D/BEV 目标结果。"""

    det_id: int
    view_name: str
    class_name: str
    score: float
    xyz: np.ndarray
    voxel_count: int
    has_lidar_support: bool
    zone_name: Optional[str] = None


@dataclass
class ViewInput:
    """单个视角的一帧输入，统一在线与离线的数据格式。"""

    view_name: str
    image: np.ndarray
    lidar_xyz: np.ndarray
    calib: Dict[str, object]


@dataclass
class FrameInput:
    """一帧多视角同步输入。"""

    frame_id: str
    timestamp: Optional[float]
    views: List[ViewInput]


@dataclass
class FrameResult:
    """一帧处理后的 3D 目标与风险结果。"""

    frame_id: str
    objects_3d: List[Object3D]
    risk_results: List[Dict[str, object]]

