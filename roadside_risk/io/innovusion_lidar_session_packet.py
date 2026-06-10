"""Innovusion LiDAR — 手动 packet 组装 + 全类型 xyz 提取。"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from roadside_risk.io.innovusion_lidar_common import (
    _EMPTY_XYZ,
    InnovusionLidarSessionBase,
    build_setup_config,
    enqueue_frame,
    extract_xyz_points_from_packet,
    fetch_hvangle_table,
    load_sdk_types,
)


class _SessionLidar:
    """按 SDK sub-frame 边界（is_last_sub_frame）组装完整帧。"""

    def __init__(self, setup_config: object, session: InnovusionLidarSessionBase) -> None:
        from innovusion.lidar import BaseLidar  # type: ignore[import-not-found]

        load_sdk_types()
        outer = self
        self._session = session

        class _LidarImpl(BaseLidar):
            def data_callback(self, data: object) -> None:
                outer._on_data_packet(data)

            def message_callback(self, from_remote: int, level: int, code: int, msg: str) -> None:
                outer._on_message(level, code)

        self._impl = _LidarImpl(setup_config)
        self._buf_chunks: List[np.ndarray] = []
        self._failed = False
        self._hvangle_table: Optional[object] = None

    def start(self) -> None:
        self._impl.base_lidar_start()
        self._hvangle_table = fetch_hvangle_table(self._impl._handle)

    def stop(self) -> None:
        self._flush_frame()
        self._impl.base_lidar_stop()

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def handle(self) -> int:
        return int(self._impl._handle)

    @property
    def hvangle_table(self) -> Optional[object]:
        return self._hvangle_table

    def _on_data_packet(self, data: object) -> None:
        if self._failed:
            return

        if int(data.is_first_sub_frame) == 1 and self._buf_chunks:  # type: ignore[attr-defined]
            self._buf_chunks.clear()

        chunk = extract_xyz_points_from_packet(data, hvangle_table=self._hvangle_table)
        if chunk.size > 0:
            self._buf_chunks.append(chunk)

        if int(data.is_last_sub_frame) == 1:  # type: ignore[attr-defined]
            self._enqueue_frame()
            self._buf_chunks.clear()

    def _flush_frame(self) -> None:
        if not self._buf_chunks:
            return
        self._enqueue_frame()
        self._buf_chunks.clear()

    def _enqueue_frame(self) -> None:
        if not self._buf_chunks:
            frame = _EMPTY_XYZ
        else:
            frame = np.concatenate(self._buf_chunks, axis=0).astype(np.float32, copy=False)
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
    """单个 view 的 packet 组装 LiDAR 会话。"""

    def start(self) -> None:
        load_sdk_types()
        lidar_cfg = dict(self._lidar_config)
        lidar_cfg.setdefault("name", f"client_{self.view_name}")
        self._worker = _SessionLidar(build_setup_config(lidar_cfg), self)
        self._worker.start()

    def stop(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
