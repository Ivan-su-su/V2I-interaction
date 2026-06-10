import json
import socket
import sys
import time
from pathlib import Path
from typing import Optional

_CODE_ROOT = Path(__file__).resolve().parents[1]
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

from decision.decision_making import DecisionEngine
from decision.msg_warp import get_message
from decision.get_bsm import get_bsm_valid_info

RSU_ADDR = ("192.168.20.224", 10086)  # 可替换为你的RSU地址
UDP_IP = "0.0.0.0"
UDP_PORT = 4000
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((UDP_IP, UDP_PORT))
vehicle_id = "DFRD0001"
json_file = "result/result.json"


def load_result_json(path: str) -> Optional[dict]:
    """读取最新 risk result.json。"""
    result_path = Path(path)
    if not result_path.exists():
        return None
    with result_path.open(encoding="utf-8") as file:
        return json.load(file)


def send_to_rsu_func(msg):
    sock.sendto(msg, RSU_ADDR)


def run_decision_loop():
    decision_engine = DecisionEngine()
    test_count = 0
    while True:
        start_time = time.time()

        result_data = load_result_json(json_file)
        bsm_data = get_bsm_valid_info(sock, vehicle_id, timeout=0.1) #读车辆信息

        event_status, event_type, event_desc = decision_engine.run_decision(result_data, bsm_data)
        print(f"Decision Result: event_status={event_status}, event_type={event_type}, event_desc={event_desc}")
        msg = get_message(test_count, event_status, event_type, event_desc)
        if msg:
            send_to_rsu_func(msg)

        elapsed = time.time() - start_time
        sleep_time = max(0, 0.1 - elapsed)
        time.sleep(sleep_time)
        test_count += 1


if __name__ == "__main__":
    run_decision_loop()
