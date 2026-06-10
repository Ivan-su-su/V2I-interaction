"""图像读取器。"""

from pathlib import Path

import numpy as np


class ImageLoader:
    """从磁盘读取图像并返回数组。"""

    def load(self, path: str) -> np.ndarray:
        """读取指定路径的图像。

        Args:
            path: 图像文件路径。

        Returns:
            BGR 或 RGB 图像数组，取决于可用后端。

        Raises:
            FileNotFoundError: 图像文件不存在。
            ImportError: 未安装可用的图像读取库。
            ValueError: 图像读取失败。
        """
        image_path = Path(path)
        if not image_path.is_file():
            raise FileNotFoundError(f"图像文件不存在: {image_path}")

        try:
            import cv2  # type: ignore[import-not-found]

            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"OpenCV 读取图像失败: {image_path}")
            return image
        except ImportError:
            try:
                from PIL import Image
            except ImportError as exc:
                raise ImportError("需要安装 opencv-python 或 Pillow 来读取图像。") from exc

            with Image.open(image_path) as image_file:
                return np.asarray(image_file.convert("RGB"))

