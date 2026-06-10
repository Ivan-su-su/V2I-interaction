"""Innovusion LiDAR 共享工具与会话基类。"""

from __future__ import annotations

import queue
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

_EMPTY_XYZ = np.empty((0, 3), dtype=np.float32)

_INNO_ITEM_TYPE_XYZ_POINTCLOUD: Optional[int] = None
_EN_XYZ_TYPES: Optional[Tuple[int, ...]] = None
_SPHERE_TYPES: Optional[Tuple[int, ...]] = None
_COMPACT_TYPES: Optional[Tuple[int, ...]] = None
_KNOWN_TYPES: Optional[Set[int]] = None

_CONVERT_DEST_SIZE = 4 * 1024 * 1024


def load_sdk_types() -> None:
    """延迟加载 SDK 点云 packet 类型常量。"""
    global _INNO_ITEM_TYPE_XYZ_POINTCLOUD, _EN_XYZ_TYPES, _SPHERE_TYPES, _COMPACT_TYPES, _KNOWN_TYPES
    if _KNOWN_TYPES is not None:
        return
    from innovusion.lidar.sdk import (  # type: ignore[import-not-found]
        INNO_FALCONIII_ITEM_TYPE_SPHERE_POINTCLOUD,
        INNO_HB_ITEM_TYPE_COMPACT_POINTCLOUD,
        INNO_HB_ITEM_TYPE_SPHERE_POINTCLOUD,
        INNO_HB_ITEM_TYPE_XYZ_POINTCLOUD,
        INNO_ITEM_TYPE_SPHERE_POINTCLOUD,
        INNO_ITEM_TYPE_XYZ_POINTCLOUD,
        INNO_ROBINE2X_ITEM_TYPE_COMPACT_POINTCLOUD,
        INNO_ROBINE2X_ITEM_TYPE_SPHERE_POINTCLOUD,
        INNO_ROBINE2X_ITEM_TYPE_XYZ_POINTCLOUD,
        INNO_ROBINE2_ITEM_TYPE_COMPACT_POINTCLOUD,
        INNO_ROBINE2_ITEM_TYPE_SPHERE_POINTCLOUD,
        INNO_ROBINE2_ITEM_TYPE_XYZ_POINTCLOUD,
        INNO_ROBINELITE_ITEM_TYPE_COMPACT_POINTCLOUD,
        INNO_ROBINELITE_ITEM_TYPE_SPHERE_POINTCLOUD,
        INNO_ROBINELITE_ITEM_TYPE_XYZ_POINTCLOUD,
        INNO_ROBINW_ITEM_TYPE_COMPACT_POINTCLOUD,
        INNO_ROBINW_ITEM_TYPE_SPHERE_POINTCLOUD,
        INNO_ROBINW_ITEM_TYPE_XYZ_POINTCLOUD,
    )

    _INNO_ITEM_TYPE_XYZ_POINTCLOUD = INNO_ITEM_TYPE_XYZ_POINTCLOUD
    _EN_XYZ_TYPES = (
        INNO_ROBINW_ITEM_TYPE_XYZ_POINTCLOUD,
        INNO_ROBINELITE_ITEM_TYPE_XYZ_POINTCLOUD,
        INNO_HB_ITEM_TYPE_XYZ_POINTCLOUD,
        INNO_ROBINE2_ITEM_TYPE_XYZ_POINTCLOUD,
        INNO_ROBINE2X_ITEM_TYPE_XYZ_POINTCLOUD,
    )
    _SPHERE_TYPES = (
        INNO_ITEM_TYPE_SPHERE_POINTCLOUD,
        INNO_ROBINW_ITEM_TYPE_SPHERE_POINTCLOUD,
        INNO_ROBINELITE_ITEM_TYPE_SPHERE_POINTCLOUD,
        INNO_HB_ITEM_TYPE_SPHERE_POINTCLOUD,
        INNO_ROBINE2X_ITEM_TYPE_SPHERE_POINTCLOUD,
        INNO_ROBINE2_ITEM_TYPE_SPHERE_POINTCLOUD,
        INNO_FALCONIII_ITEM_TYPE_SPHERE_POINTCLOUD,
    )
    _COMPACT_TYPES = (
        INNO_ROBINW_ITEM_TYPE_COMPACT_POINTCLOUD,
        INNO_ROBINELITE_ITEM_TYPE_COMPACT_POINTCLOUD,
        INNO_HB_ITEM_TYPE_COMPACT_POINTCLOUD,
        INNO_ROBINE2X_ITEM_TYPE_COMPACT_POINTCLOUD,
        INNO_ROBINE2_ITEM_TYPE_COMPACT_POINTCLOUD,
    )
    _KNOWN_TYPES = {
        _INNO_ITEM_TYPE_XYZ_POINTCLOUD,
        *_EN_XYZ_TYPES,
        *_SPHERE_TYPES,
        *_COMPACT_TYPES,
    }


def is_known_packet_type(data_type: int) -> bool:
    """判断 packet 类型是否已被提取逻辑覆盖。"""
    load_sdk_types()
    assert _KNOWN_TYPES is not None
    return data_type in _KNOWN_TYPES


def build_setup_config(lidar_cfg: Dict[str, object]) -> object:
    """根据 view 内 lidar 配置构造 SDK 启动参数。"""
    from innovusion.lidar import LidarSetupConfig  # type: ignore[import-not-found]
    from innovusion.lidar.sdk import (  # type: ignore[import-not-found]
        INNO_LIDAR_PROTOCOL_PCS_FILE,
        INNO_LIDAR_PROTOCOL_PCS_UDP,
    )

    protocol = str(lidar_cfg.get("protocol", "pcs_udp")).lower()
    attrs = {"force_xyz_pointcloud": "1"} if bool(lidar_cfg.get("force_xyz", True)) else {}
    configs = lidar_cfg.get("configs")
    if not isinstance(configs, dict):
        configs = {"LidarClient_StageClientRead/misorder_correct_enable": "1"}
    logs_config = lidar_cfg.get("logs_config")
    if not isinstance(logs_config, dict):
        logs_config = {
            "out_fd": False,
            "error_fd": True,
            "is_async": True,
        }

    client_name = str(lidar_cfg.get("name", "client"))

    if protocol in {"pcs_udp", "udp"}:
        return LidarSetupConfig(
            protocol=INNO_LIDAR_PROTOCOL_PCS_UDP,
            name=client_name,
            lidar_ip=str(lidar_cfg["ip"]),
            lidar_udp_port=int(lidar_cfg.get("udp_port", 8010)),
            attrs=attrs,
            configs=configs,
            logs_config=logs_config,
        )
    if protocol in {"pcs_file", "file"}:
        return LidarSetupConfig(
            protocol=INNO_LIDAR_PROTOCOL_PCS_FILE,
            name=client_name,
            filename=str(lidar_cfg["filename"]),
            play_rate=int(lidar_cfg.get("play_rate", 0)),
            rewind=int(lidar_cfg.get("rewind", 0)),
            attrs=attrs,
            configs=configs,
            logs_config=logs_config,
        )
    raise ValueError(f"不支持的 lidar.protocol: {protocol}")


def _append_xyz_points_from_packet(data: object, points: List[Tuple[float, float, float]]) -> None:
    """从已是 xyz 类型的 packet 追加坐标。"""
    load_sdk_types()
    item_number = int(data.item_number)  # type: ignore[attr-defined]
    data_type = int(data.type)  # type: ignore[attr-defined]

    if data_type == _INNO_ITEM_TYPE_XYZ_POINTCLOUD:
        for index in range(item_number):
            point = data.xyz_points[index]  # type: ignore[attr-defined]
            points.append((float(point.x), float(point.y), float(point.z)))
    elif _EN_XYZ_TYPES is not None and data_type in _EN_XYZ_TYPES:
        for index in range(item_number):
            point = data.en_xyz_points[index]  # type: ignore[attr-defined]
            points.append((float(point.x), float(point.y), float(point.z)))


def _convert_packet_to_xyz(
    data: object,
    hvangle_table: Optional[object],
) -> np.ndarray:
    """将 SPHERE/COMPACT packet 转为 xyz 点云。"""
    from innovusion.lidar.sdk.py_api import (  # type: ignore[import-not-found]
        py_inno_lidar_convert_to_xyz_pointcloud2,
        py_inno_lidar_get_max_points_count,
    )

    max_points = int(py_inno_lidar_get_max_points_count(data))
    dest_size = max(_CONVERT_DEST_SIZE, max_points * 128)
    dest, _buffer, converted = py_inno_lidar_convert_to_xyz_pointcloud2(
        data,
        dest_size,
        1,
        hvangle_table,
    )
    if not converted:
        return _EMPTY_XYZ
    return extract_xyz_points_from_packet(dest, hvangle_table=hvangle_table)


def extract_xyz_points_from_packet(
    data: object,
    *,
    hvangle_table: Optional[object] = None,
) -> np.ndarray:
    """从单个 InnoDataPacket 提取 xyz 坐标。"""
    load_sdk_types()
    item_number = int(data.item_number)  # type: ignore[attr-defined]
    data_type = int(data.type)  # type: ignore[attr-defined]
    if item_number <= 0:
        return _EMPTY_XYZ

    points: List[Tuple[float, float, float]] = []
    if data_type == _INNO_ITEM_TYPE_XYZ_POINTCLOUD or (
        _EN_XYZ_TYPES is not None and data_type in _EN_XYZ_TYPES
    ):
        _append_xyz_points_from_packet(data, points)
    elif _SPHERE_TYPES is not None and data_type in _SPHERE_TYPES:
        return _convert_packet_to_xyz(data, hvangle_table)
    elif _COMPACT_TYPES is not None and data_type in _COMPACT_TYPES:
        return _convert_packet_to_xyz(data, hvangle_table)
    else:
        return _EMPTY_XYZ

    if not points:
        return _EMPTY_XYZ
    return np.asarray(points, dtype=np.float32)


def fetch_hvangle_table(handle: int) -> Optional[object]:
    """读取雷达 hvangle table，供 COMPACT 转换使用。"""
    if handle <= 0:
        return None
    try:
        from innovusion.lidar.sdk.py_api import py_inno_lidar_get_anglehv_table  # type: ignore[import-not-found]

        anglehv_table, _buffer, ret = py_inno_lidar_get_anglehv_table(handle)
        if ret == 0:
            return anglehv_table
    except Exception:
        return None
    return None


def enqueue_frame(frame_queue: queue.Queue[np.ndarray], frame: np.ndarray) -> None:
    """将一帧点云写入队列，队列满时丢弃旧帧。"""
    try:
        frame_queue.put_nowait(frame)
    except queue.Full:
        try:
            frame_queue.get_nowait()
        except queue.Empty:
            pass
        frame_queue.put_nowait(frame)


class PacketDebugStats:
    """LiDAR packet 调试统计。"""

    def __init__(self) -> None:
        self.type_counts: Dict[int, int] = defaultdict(int)
        self.type_items: Dict[int, int] = defaultdict(int)
        self.unknown_types: Set[int] = set()
        self.frame_point_counts: List[int] = []
        self.packet_total = 0

    def record_packet(self, data_type: int, item_number: int, is_known: bool) -> None:
        self.packet_total += 1
        self.type_counts[data_type] += 1
        self.type_items[data_type] += item_number
        if not is_known:
            self.unknown_types.add(data_type)

    def record_frame(self, point_count: int) -> None:
        self.frame_point_counts.append(point_count)

    def summary(self, view_name: str) -> str:
        lines = [
            f"[lidar-debug][{view_name}] packets={self.packet_total}",
            f"  frame point counts (last 5): {self.frame_point_counts[-5:]}",
            f"  unknown types: {sorted(self.unknown_types)}",
        ]
        for data_type, count in sorted(self.type_counts.items()):
            lines.append(
                f"  type={data_type}: packets={count}, items={self.type_items[data_type]}"
            )
        return "\n".join(lines)


class InnovusionLidarSessionBase:
    """Innovusion session 共享读队列逻辑。"""

    def __init__(self, view_name: str, lidar_config: Dict[str, object]) -> None:
        self.view_name = view_name
        self._lidar_config = lidar_config
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=1)
        self._latest: Optional[np.ndarray] = None
        self._worker: Optional[object] = None

    @property
    def failed(self) -> bool:
        return bool(self._worker is not None and getattr(self._worker, "failed", False))

    def read_latest(self) -> np.ndarray:
        """非阻塞读取最新一帧；若无新帧则返回上次结果。"""
        frame = self._drain_queue(timeout=None)
        if frame is None:
            if self._latest is None:
                return _EMPTY_XYZ.copy()
            return self._latest
        self._latest = frame
        return frame

    def read_frame(
        self,
        timeout_sec: float = 1.0,
        *,
        allow_stale: bool = True,
    ) -> np.ndarray:
        """阻塞读取一帧；超时后返回最近一次有效帧或空数组。"""
        frame = self._drain_queue(timeout=timeout_sec)
        if frame is None:
            if not allow_stale or self._latest is None:
                return _EMPTY_XYZ.copy()
            return self._latest
        self._latest = frame
        return frame

    def _drain_queue(self, timeout: Optional[float]) -> Optional[np.ndarray]:
        if timeout is None:
            try:
                frame = self._queue.get_nowait()
            except queue.Empty:
                return None
        else:
            try:
                frame = self._queue.get(timeout=timeout)
            except queue.Empty:
                return None

        while True:
            try:
                frame = self._queue.get_nowait()
            except queue.Empty:
                break
        return frame
