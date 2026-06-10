"""RSU 事件决策：读 active_event，无 risk 时再判断超速。"""

from typing import Dict, Optional, Tuple

EventTuple = Tuple[int, int, str]


class DecisionEngine:
    """将 roadside_risk active_event 与 OBU/BSM 信息映射为 RSI 事件。"""

    def __init__(self) -> None:
        self.hysteresis_flag = False

    def run_decision(
        self,
        result_data: Optional[Dict[str, object]],
        bsm_data: Optional[Dict[str, object]],
    ) -> EventTuple:
        """按优先级生成发送事件：active_event > 超速 > 无事件。"""
        risk_event = self.decide_risk_event(result_data, bsm_data)
        if risk_event is not None:
            return risk_event

        speed_event = self.decide_overspeed_event(bsm_data)
        if speed_event is not None:
            return speed_event
        print(speed_event)

        return self.build_none_event()

    def decide_risk_event(
        self,
        result_data: Optional[Dict[str, object]],
        bsm_data: Optional[Dict[str, object]],
    ) -> Optional[EventTuple]:
        """读取 result.json 中的 active_event。"""
        if not result_data:
            return None

        active_event = result_data.get("active_event")
        if not isinstance(active_event, dict):
            return None

        vehicle_id = ""
        if isinstance(bsm_data, dict):
            vehicle_id = str(bsm_data.get("vehicle_id", ""))

        if vehicle_id and vehicle_id in active_event:
            event_payload = active_event.get(vehicle_id)
            if not isinstance(event_payload, dict):
                return None
        else:
            event_payload = active_event

        event_type = int(event_payload.get("event_type", 0))
        if event_type == 0:
            return None

        return (
            int(event_payload.get("event_status", 3)),
            event_type,
            str(event_payload.get("event_desc", "")),
        )

    def decide_overspeed_event(self, bsm_data: Optional[Dict[str, object]]) -> Optional[EventTuple]:
        """根据 BSM 速度判断 913 超速事件（带滞回）。"""
        speed = self.get_vehicle_speed_from_bsm(bsm_data)

        if self.hysteresis_flag:
            if speed < 20.0:
                self.hysteresis_flag = False
                return None
            return 3, 913, ""

        if speed > 30.0:
            self.hysteresis_flag = True
            return 3, 913, ""

        return None

    def get_vehicle_speed_from_bsm(self, bsm_data: Optional[Dict[str, object]]) -> float:
        """从 BSM 读取车速 (km/h)。"""
        if bsm_data is None:
            return 0.0
        return float(bsm_data.get("speed_bsm_kmh", 0.0))

    def build_none_event(self) -> EventTuple:
        """无事件。"""
        return 0, 0, ""
