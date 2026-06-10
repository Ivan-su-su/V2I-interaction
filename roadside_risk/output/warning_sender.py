"""在线告警发送器。"""

from typing import Dict, List


class WarningSender:
    """将在线风险结果发送给外部控制或告警系统。"""

    def send(self, risk_results: List[Dict[str, object]]) -> None:
        """发送一帧风险告警结果。

        Args:
            risk_results: 风险结果列表。

        Notes:
            真实在线发送通道尚未确定，首版保持 no-op。
        """
        _ = risk_results

