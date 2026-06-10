"""最新风险结果 JSON 写出器。"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional


class RiskResultWriter:
    """将每帧风险结果原子覆盖写入固定路径，供 RSU 发送端读取。"""

    def __init__(self, output_path: str) -> None:
        """保存输出文件路径。

        Args:
            output_path: 固定 result.json 路径。
        """
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0

    def write_latest(
        self,
        frame_id: str,
        timestamp: Optional[float],
        active_event: Optional[Dict[str, object]],
        risk_results: List[Dict[str, object]],
    ) -> None:
        """原子覆盖写入最新一帧风险结果。

        Args:
            frame_id: 帧 ID。
            timestamp: 帧时间戳，可为 None。
            active_event: 本帧最终 RSI 车辆事件，无风险时为 None。
            risk_results: 每车风险明细。
        """
        self._seq += 1
        payload = {
            "frame_id": frame_id,
            "timestamp": timestamp,
            "seq": self._seq,
            "active_event": active_event,
            "risk_results": risk_results,
        }
        tmp_path = self.output_path.with_name(self.output_path.name + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
            file.flush()
            os.fsync(file.fileno())
        tmp_path.replace(self.output_path)
