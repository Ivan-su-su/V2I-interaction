"""检测框中心缩放，减少过大 bbox 纳入无关投影点。"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

import numpy as np

from roadside_risk.domain.models import Detection2D


def shrink_bbox_xyxy(bbox: np.ndarray, scale: float) -> np.ndarray:
    """围绕中心缩放 xyxy 框。"""
    x1, y1, x2, y2 = bbox[:4].astype(np.float32)
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    w, h = (x2 - x1) * scale, (y2 - y1) * scale
    return np.array([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dtype=np.float32)


def apply_bbox_shrink_batch(
    batch_detections: List[List[Detection2D]],
    scales: Dict[str, float],
) -> List[List[Detection2D]]:
    """按类别缩放多视角检测框；未配置或 scale>=1 时保持原框。"""
    if not scales:
        return batch_detections

    def _scale_for(class_name: str) -> float:
        return float(scales.get(class_name, scales.get("default", 1.0)))

    shrunk_batch: List[List[Detection2D]] = []
    for detections in batch_detections:
        shrunk: List[Detection2D] = []
        for detection in detections:
            scale = _scale_for(detection.class_name)
            if scale >= 1.0:
                shrunk.append(detection)
            else:
                shrunk.append(
                    replace(
                        detection,
                        bbox_xyxy=shrink_bbox_xyxy(detection.bbox_xyxy, scale),
                    )
                )
        shrunk_batch.append(shrunk)
    return shrunk_batch
