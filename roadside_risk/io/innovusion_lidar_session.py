"""Innovusion SDK 单雷达会话。"""

from __future__ import annotations

import queue
from typing import Dict, List, Optional, Tuple

import numpy as np

_EMPTY_XYZ = np.empty((0, 3), dtype=np.float32)
_INNO_ITEM_TYPE_XYZ_POINTCLOUD: Optional[int] = None
_EN_XYZ_TYPES: Optional[Tuple[int, ...]] = None


def _load_sdk() -> None:
    """延迟导入 SDK，避免 offline 环境硬依赖。"""
    global _INNO_ITEM_TYPE_XYZ_POINTCLOUD, _EN_XYZ_TYPES
    if _EN_XYZ_TYPES is not None:
        return
    from innovusion.lidar.sdk import (  # type: ignore[import-not-found]
        INNO_HB_ITEM_TYPE_XYZ_POINTCLOUD,
        INNO_ITEM_TYPE_XYZ_POINTCLOUD,
        INNO_ROBINE2X_ITEM_TYPE_XYZ_POINTCLOUD,
        INNO_ROBINE2_ITEM_TYPE_XYZ_POINTCLOUD,
        INNO_ROBINELITE_ITEM_TYPE_XYZ_POINTCLOUD,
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


def _build_setup_config(lidar_cfg: Dict[str, object]) -> object:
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

    if protocol in {"pcs_udp", "udp"}:
        return LidarSetupConfig(
            protocol=INNO_LIDAR_PROTOCOL_PCS_UDP,
            lidar_ip=str(lidar_cfg["ip"]),
            lidar_udp_port=int(lidar_cfg.get("udp_port", 8010)),
            attrs=attrs,
            configs=configs,
            logs_config=logs_config,
        )
    if protocol in {"pcs_file", "file"}:
        return LidarSetupConfig(
            protocol=INNO_LIDAR_PROTOCOL_PCS_FILE,
            filename=str(lidar_cfg["filename"]),
            play_rate=int(lidar_cfg.get("play_rate", 0)),
            rewind=int(lidar_cfg.get("rewind", 0)),
            attrs=attrs,
            configs=configs,
            logs_config=logs_config,
        )
    raise ValueError(f"不支持的 lidar.protocol: {protocol}")


class _SessionLidar:
    """SDK 回调实现，按帧写入队列。"""

    def __init__(self, setup_config: object, frame_queue: queue.Queue[np.ndarray]) -> None:
        from innovusion.lidar import BaseLidar  # type: ignore[import-not-found]

        _load_sdk()

        class _LidarImpl(BaseLidar):
            def __init__(self, outer: "_SessionLidar") -> None:
                super().__init__(setup_config)
                self._outer = outer

            def data_callback(self, data: object) -> None:
                self._outer._on_data_packet(data)

            def message_callback(self, from_remote: int, level: int, code: int, msg: str) -> None:
                self._outer._on_message(level, code)

            def status_callback(self, status: object) -> None:
                return None

            def log_callback(self, level: int, header1: str, header2: str, msg: str) -> None:
                return None

        self._impl = _LidarImpl(self)
        self._frame_queue = frame_queue
        self._frame_idx = -1
        self._buf: List[Tuple[float, float, float]] = []
        self._failed = False

    def start(self) -> None:
        self._impl.base_lidar_start()

    def stop(self) -> None:
        self._impl.base_lidar_stop()

    @property
    def failed(self) -> bool:
        return self._failed

    def _on_data_packet(self, data: object) -> None:
        if self._failed:
            return

        frame_idx = int(data.idx)  # type: ignore[attr-defined]
        if frame_idx != self._frame_idx:
            if self._frame_idx != -1:
                self._enqueue_frame()
            self._frame_idx = frame_idx
            self._buf = []

        item_number = int(data.item_number)  # type: ignore[attr-defined]
        data_type = int(data.type)  # type: ignore[attr-defined]
        if data_type == _INNO_ITEM_TYPE_XYZ_POINTCLOUD:
            for index in range(item_number):
                point = data.xyz_points[index]  # type: ignore[attr-defined]
                self._buf.append((float(point.x), float(point.y), float(point.z)))
        elif _EN_XYZ_TYPES is not None and data_type in _EN_XYZ_TYPES:
            for index in range(item_number):
                point = data.en_xyz_points[index]  # type: ignore[attr-defined]
                self._buf.append((float(point.x), float(point.y), float(point.z)))

    def _on_message(self, level: int, code: int) -> None:
        from innovusion.lidar.sdk import (  # type: ignore[import-not-found]
            INNO_MESSAGE_CODE_CANNOT_READ,
            INNO_MESSAGE_CODE_READ_FILE_END,
            INNO_MESSAGE_LEVEL_CRITICAL,
            INNO_MESSAGE_LEVEL_INFO,
        )

        if level == INNO_MESSAGE_LEVEL_INFO and code == INNO_MESSAGE_CODE_READ_FILE_END:
            self._enqueue_frame()
            self._failed = True
        elif level == INNO_MESSAGE_LEVEL_CRITICAL and code == INNO_MESSAGE_CODE_CANNOT_READ:
            self._failed = True

    def _enqueue_frame(self) -> None:
        if not self._buf:
            frame = _EMPTY_XYZ
        else:
            frame = np.asarray(self._buf, dtype=np.float32)
        try:
            self._frame_queue.put_nowait(frame)
        except queue.Full:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
            self._frame_queue.put_nowait(frame)


class InnovusionLidarSession:
    """单个 view 的 Innovusion LiDAR 读取会话。"""

    def __init__(self, view_name: str, lidar_config: Dict[str, object]) -> None:
        self.view_name = view_name
        self._lidar_config = lidar_config
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=1)
        self._session: Optional[_SessionLidar] = None
        self._latest: Optional[np.ndarray] = None

    def start(self) -> None:
        _load_sdk()
        self._session = _SessionLidar(_build_setup_config(self._lidar_config), self._queue)
        self._session.start()

    def stop(self) -> None:
        if self._session is not None:
            self._session.stop()
            self._session = None

    @property
    def failed(self) -> bool:
        return bool(self._session and self._session.failed)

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
