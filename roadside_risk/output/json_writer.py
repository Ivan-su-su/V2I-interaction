"""帧结果 JSON 写出器。"""

import json
from pathlib import Path
from typing import Dict


class JSONWriter:
    """将每帧检测、融合和风险结果保存为 JSON 文件。"""

    def __init__(self, output_dir: str) -> None:
        """保存 JSON 输出目录。

        Args:
            output_dir: 输出目录路径。
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_frame(self, frame_id: str, result: Dict[str, object]) -> None:
        """写出单帧结果。

        Args:
            frame_id: 帧 ID。
            result: 可 JSON 序列化的结果字典。
        """
        output_path = self.output_dir / f"{frame_id}.json"
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2)

