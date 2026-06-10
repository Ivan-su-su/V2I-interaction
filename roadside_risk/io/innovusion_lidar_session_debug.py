"""Innovusion LiDAR — packet 组装 + packet 类型调试统计。"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from roadside_risk.io.innovusion_lidar_common import (
    _EMPTY_XYZ,
    InnovusionLidarSessionBase,
    PacketDebugStats,
    build_setup_config,
    enqueue_frame,
    extract_xyz_points_from_packet,
    fetch_hvangle_table,
    is_known_packet_type,
    load_sdk_types,
)


class _SessionLidar:
    """带 packet 统计的 SDK worker。"""

    def __init__(self, setup_config: object, session: InnovusionLidarSessionBase) -> None:
        from innovusion.lidar import BaseLidar  # type: ignore[import-not-found]

        load_sdk_types()
        outer = self
        self._session = session
        self._stats = PacketDebugStats()
        self._log_every_n_packets = int(session._lidar_config.get("debug_log_every_n_packets", 50))
        self._log_every_n_frames = int(session._lidar_config.get("debug_log_every_n_frames", 10))
        self._frame_count = 0

        class _LidarImpl(BaseLidar):
            def data_callback(self, data: object) -> None:
                outer._on_data_packet(data)

            def message_callback(self, from_remote: int, level: int, code: int, msg: str) -> None:
                outer._on_message(level, code)

        self._impl = _LidarImpl(setup_config)
        self._frame_idx = -1
        self._buf: List[Tuple[float, float, float]] = []
        self._failed = False
        self._hvangle_table: Optional[object] = None

    def start(self) -> None:
        self._impl.base_lidar_start()
        self._hvangle_table = fetch_hvangle_table(self._impl._handle)
        print(f"[lidar-debug][{self._session.view_name}] session started")

    def stop(self) -> None:
        self._flush_frame()
        print(self._stats.summary(self._session.view_name))
        self._impl.base_lidar_stop()

    @property
    def failed(self) -> bool:
        return self._failed

    def _on_data_packet(self, data: object) -> None:
        if self._failed:
            return

        data_type = int(data.type)  # type: ignore[attr-defined]
        item_number = int(data.item_number)  # type: ignore[attr-defined]
        known = is_known_packet_type(data_type)
        self._stats.record_packet(data_type, item_number, known)
        if not known:
            print(
                f"[lidar-debug][{self._session.view_name}] unknown type={data_type}, "
                f"items={item_number}, idx={int(data.idx)}"  # type: ignore[attr-defined]
            )
        if self._stats.packet_total % self._log_every_n_packets == 0:
            print(self._stats.summary(self._session.view_name))

        frame_idx = int(data.idx)  # type: ignore[attr-defined]
        if frame_idx != self._frame_idx:
            if self._frame_idx != -1:
                self._enqueue_frame()
            self._frame_idx = frame_idx
            self._buf = []

        chunk = extract_xyz_points_from_packet(data, hvangle_table=self._hvangle_table)
        if chunk.size > 0:
            self._buf.extend(map(tuple, chunk.tolist()))

    def _flush_frame(self) -> None:
        if self._frame_idx != -1:
            self._enqueue_frame()
            self._frame_idx = -1
            self._buf = []

    def _enqueue_frame(self) -> None:
        point_count = len(self._buf)
        self._stats.record_frame(point_count)
        self._frame_count += 1
        if self._frame_count % self._log_every_n_frames == 0:
            print(
                f"[lidar-debug][{self._session.view_name}] frame={self._frame_count} "
                f"idx={self._frame_idx} points={point_count}"
            )

        if not self._buf:
            frame = _EMPTY_XYZ
        else:
            frame = np.asarray(self._buf, dtype=np.float32)
        enqueue_frame(self._session._queue, frame)

    def _on_message(self, level: int, code: int) -> None:
        from innovusion.lidar.sdk import (  # type: ignore[import-not-found]
            INNO_MESSAGE_CODE_CANNOT_READ,
            INNO_MESSAGE_CODE_READ_FILE_END,
            INNO_MESSAGE_LEVEL_CRITICAL,
            INNO_MESSAGE_LEVEL_INFO,
        )

        if level == INNO_MESSAGE_LEVEL_INFO and code == INNO_MESSAGE_CODE_READ_FILE_END:
            self._flush_frame()
            self._failed = True
        elif level == INNO_MESSAGE_LEVEL_CRITICAL and code == INNO_MESSAGE_CODE_CANNOT_READ:
            self._failed = True


class InnovusionLidarSession(InnovusionLidarSessionBase):
    """单个 view 的 debug LiDAR 会话。"""

    def start(self) -> None:
        load_sdk_types()
        self._worker = _SessionLidar(build_setup_config(self._lidar_config), self)
        self._worker.start()

    def stop(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
