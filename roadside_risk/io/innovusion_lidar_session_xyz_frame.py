"""Innovusion LiDAR — SDK 帧级 XYZ 回调模式。"""

from __future__ import annotations

from roadside_risk.io.innovusion_lidar_common import (
    InnovusionLidarSessionBase,
    build_setup_config,
    enqueue_frame,
    extract_xyz_points_from_packet,
    load_sdk_types,
)


class _SessionLidar:
    """SDK 帧级 XYZ 回调 worker。"""

    def __init__(self, setup_config: object, session: InnovusionLidarSessionBase) -> None:
        from innovusion.lidar import BaseLidar  # type: ignore[import-not-found]

        load_sdk_types()
        outer = self
        self._session = session

        class _LidarImpl(BaseLidar):
            def data_callback(self, data: object) -> None:
                outer._on_frame(data)

            def message_callback(self, from_remote: int, level: int, code: int, msg: str) -> None:
                outer._on_message(level, code)

        self._impl = _LidarImpl(setup_config)
        self._failed = False

    def start(self) -> None:
        from innovusion.lidar.sdk import (  # type: ignore[import-not-found]
            INNO_CALLBACK_XYZ_FRAME,
            inno_lidar_set_callbacks_data_type,
            inno_lidar_start,
        )

        self._impl._setup()
        ret = inno_lidar_set_callbacks_data_type(self._impl._handle, INNO_CALLBACK_XYZ_FRAME)
        if ret != 0:
            raise RuntimeError(f"set_callbacks_data_type(XYZ_FRAME) failed: ret={ret}")
        ret = inno_lidar_start(self._impl._handle)
        if ret != 0:
            raise RuntimeError(f"inno_lidar_start failed: ret={ret}")
        self._impl._is_done = False
        self._impl._is_start = True

    def stop(self) -> None:
        self._impl.base_lidar_stop()

    @property
    def failed(self) -> bool:
        return self._failed

    def _on_frame(self, data: object) -> None:
        if self._failed:
            return
        frame = extract_xyz_points_from_packet(data)
        if frame.size == 0:
            return
        enqueue_frame(self._session._queue, frame)

    def _on_message(self, level: int, code: int) -> None:
        from innovusion.lidar.sdk import (  # type: ignore[import-not-found]
            INNO_MESSAGE_CODE_CANNOT_READ,
            INNO_MESSAGE_CODE_READ_FILE_END,
            INNO_MESSAGE_LEVEL_CRITICAL,
            INNO_MESSAGE_LEVEL_INFO,
        )

        if level == INNO_MESSAGE_LEVEL_INFO and code == INNO_MESSAGE_CODE_READ_FILE_END:
            self._failed = True
        elif level == INNO_MESSAGE_LEVEL_CRITICAL and code == INNO_MESSAGE_CODE_CANNOT_READ:
            self._failed = True


class InnovusionLidarSession(InnovusionLidarSessionBase):
    """单个 view 的帧级 XYZ LiDAR 会话。"""

    def start(self) -> None:
        load_sdk_types()
        self._worker = _SessionLidar(build_setup_config(self._lidar_config), self)
        self._worker.start()

    def stop(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
