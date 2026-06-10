"""标定文件读取器。"""

import json
from pathlib import Path
from typing import Dict


class CalibrationLoader:
    """读取相机与 LiDAR 标定参数。"""

    def load(self, path: str) -> Dict[str, object]:
        """读取指定路径的标定 JSON。

        Args:
            path: 标定 JSON 文件路径。

        Returns:
            标定参数字典。

        Raises:
            FileNotFoundError: 标定文件不存在。
            ValueError: 标定文件不是合法 JSON 对象。
        """
        calib_path = Path(path)
        if not calib_path.is_file():
            raise FileNotFoundError(f"标定文件不存在: {calib_path}")

        with calib_path.open("r", encoding="utf-8") as file:
            calib = json.load(file)

        if not isinstance(calib, dict):
            raise ValueError(f"标定文件必须是 JSON object: {calib_path}")

        return calib

