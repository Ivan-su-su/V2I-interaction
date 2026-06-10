"""BSM 数据读取工具。"""

from __future__ import annotations

import socket
from typing import Dict, Optional

from decision.get_bsm import get_bsm_valid_info


def build_bsm_socket(bind_ip: str, bind_port: int) -> socket.socket:
    """构建 BSM UDP socket。"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((bind_ip, bind_port))
    return sock


def read_bsm_data(
    sock: Optional[socket.socket],
    vehicle_id: str,
    timeout: float,
) -> Optional[Dict[str, object]]:
    """读取指定车辆的单条 BSM 数据。"""
    if sock is None or vehicle_id.strip() == "":
        return None
    return get_bsm_valid_info(sock, vehicle_id, timeout=timeout)
