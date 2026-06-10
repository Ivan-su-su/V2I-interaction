"""测试用模拟检测器。"""

from typing import List, Sequence

import numpy as np

from roadside_risk.domain.models import Detection2D


class MockDetector:
    """在没有真实模型时返回可控的测试检测结果。"""

    def detect(self, image: np.ndarray, view_name: str) -> List[Detection2D]:
        """生成模拟的 2D 检测结果。

        Args:
            image: 输入图像。
            view_name: 视角名称。

        Returns:
            空检测列表；后续可替换为固定测试框。
        """
        _ = image
        _ = view_name
        return []

    def detect_batch(
        self,
        images: Sequence[np.ndarray],
        view_names: Sequence[str],
    ) -> List[List[Detection2D]]:
        """按 batch 形式返回空检测结果。"""
        _ = view_names
        return [[] for _ in images]

