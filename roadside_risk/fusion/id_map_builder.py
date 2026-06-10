"""2D 检测框 id_map 构建器。"""

from typing import List, Tuple

import numpy as np

from roadside_risk.domain.models import Detection2D


class IDMapBuilder:
    """把 2D 检测框写入图像大小的检测 ID 映射图。"""

    def __init__(
        self,
        image_height: int,
        image_width: int,
        dtype: object = np.int16,
    ) -> None:
        """保存图像高度、宽度和 id_map dtype。

        Args:
            image_height: 图像高度。
            image_width: 图像宽度。
            dtype: id_map 使用的数据类型，默认 `int16`。

        Raises:
            ValueError: 图像尺寸非法。
        """
        if image_height <= 0 or image_width <= 0:
            raise ValueError("图像高度和宽度必须为正数。")
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        self.dtype = np.dtype(dtype)
        if not np.issubdtype(self.dtype, np.signedinteger):
            raise ValueError("id_map dtype 必须是有符号整数类型。")

    def build(self, detections: List[Detection2D]) -> np.ndarray:
        """根据检测框构建 id_map。

        Args:
            detections: 单视角 2D 检测结果列表。

        Returns:
            shape 为 `[H, W]` 的 id_map，背景值为 `-1`。
        """
        id_map = np.full(
            (self.image_height, self.image_width),
            -1,
            dtype=self.dtype,
        )

        # 低置信度先填，高置信度后填，从而自然覆盖重叠区域。
        for detection in sorted(detections, key=lambda item: item.score):
            x1, y1, x2, y2 = self._clip_bbox(detection.bbox_xyxy)
            if x2 <= x1 or y2 <= y1:
                continue
            id_map[y1:y2, x1:x2] = int(detection.det_id)

        return id_map

    def _clip_bbox(self, bbox_xyxy: np.ndarray) -> Tuple[int, int, int, int]:
        """把 bbox 裁剪到图像范围内。"""
        if bbox_xyxy.shape[0] != 4:
            raise ValueError("bbox_xyxy 必须包含 4 个数值。")

        x1, y1, x2, y2 = bbox_xyxy.astype(np.float32)
        clipped_x1 = int(np.clip(np.floor(x1), 0, self.image_width))
        clipped_y1 = int(np.clip(np.floor(y1), 0, self.image_height))
        clipped_x2 = int(np.clip(np.ceil(x2), 0, self.image_width))
        clipped_y2 = int(np.clip(np.ceil(y2), 0, self.image_height))
        return clipped_x1, clipped_y1, clipped_x2, clipped_y2

