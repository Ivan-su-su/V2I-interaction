import json
import socket
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

_CODE_ROOT = Path(__file__).resolve().parents[1]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from decision.msg_warp import get_message

RSU_ADDR = ("192.168.20.224", 10086)
RESULT_JSON = "/home/nebula/WuXi/Code/result/result.json"
LOOP_INTERVAL_S = 0.1

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def load_result_json(path: str) -> Optional[dict]:
    """读取最新 result.json。"""
    result_path = Path(path)
    if not result_path.exists():
        return None
    with result_path.open(encoding="utf-8") as file:
        return json.load(file)


def iter_active_events(
    result_data: Optional[Dict[str, object]],
) -> Iterator[Tuple[Optional[str], Dict[str, object]]]:
    """兼容旧版单事件和新版按车辆嵌套事件结构。"""
    if not isinstance(result_data, dict):
        return

    active_event = result_data.get("active_event")
    if not isinstance(active_event, dict) or not active_event:
        return

    if "event_type" in active_event:
        yield None, active_event
        return

    for vehicle_id, event_payload in active_event.items():
        if isinstance(event_payload, dict):
            yield str(vehicle_id), event_payload


def send_to_rsu_func(message: bytes) -> None:
    """发送消息到 RSU。"""
    sock.sendto(message, RSU_ADDR)


def run_send_loop() -> None:
    """循环读取 result.json 并发送 active_event。"""
    test_count = 0
    while True:
        start_time = time.time()
        result_data = load_result_json(RESULT_JSON)

        for vehicle_id, event_payload in iter_active_events(result_data):
            event_status = int(event_payload.get("event_status", 0))
            event_type = int(event_payload.get("event_type", 0))
            event_desc = str(event_payload.get("event_desc", ""))
            message = get_message(test_count, event_status, event_type, event_desc)
            if message:
                send_to_rsu_func(message)
                print(
                    "Send Result:",
                    f"vehicle_id={vehicle_id}",
                    f"event_status={event_status}",
                    f"event_type={event_type}",
                    f"event_desc={event_desc}",
                )
            test_count += 1

        elapsed = time.time() - start_time
        sleep_time = max(0.0, LOOP_INTERVAL_S - elapsed)
        time.sleep(sleep_time)


if __name__ == "__main__":
    run_send_loop()
