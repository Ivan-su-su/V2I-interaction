"""Innovusion LiDAR — MLBaseLidar 非阻塞最新帧模式。"""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from roadside_risk.io.innovusion_lidar_common import (
    _EMPTY_XYZ,
    InnovusionLidarSessionBase,
    build_setup_config,
    extract_xyz_points_from_packet,
    load_sdk_types,
)


class _IdxFrameAssembler:
    """按 ml_demo 的 data.idx 边界组装 xyz 帧。"""

    def __init__(self) -> None:
        self.frame_idx = -1
        self._buf_chunks: List[np.ndarray] = []
        self._pending_send = False

    def process_packet(self, data: object) -> Optional[np.ndarray]:
        """处理单个 InnoDataPacket；idx 变化时返回上一段完整帧。"""
        if self._pending_send:
            self._pending_send = False
            self._buf_chunks.clear()

        frame_idx = int(data.idx)  # type: ignore[attr-defined]
        completed: Optional[np.ndarray] = None
        if frame_idx != self.frame_idx:
            if self.frame_idx != -1:
                completed = self._concat_chunks()
                self._pending_send = True
            self.frame_idx = frame_idx
            if completed is not None:
                return completed

        chunk = extract_xyz_points_from_packet(data)
        if chunk.size > 0:
            self._buf_chunks.append(chunk)
        return None

    def flush(self) -> Optional[np.ndarray]:
        if not self._buf_chunks:
            return None
        return self._concat_chunks()

    def _concat_chunks(self) -> np.ndarray:
        if not self._buf_chunks:
            return _EMPTY_XYZ.copy()
        frame = np.concatenate(self._buf_chunks, axis=0).astype(np.float32, copy=False)
        self._buf_chunks.clear()
        return frame


class _LatestFrameStore:
    """双缓冲共享内存，只保留最新完整帧。"""

    def __init__(self, max_points: int) -> None:
        if max_points <= 0:
            raise ValueError("shared_max_points 必须为正整数。")
        self._max_points = int(max_points)
        self._slot_value_count = self._max_points * 3
        self._buffer = mp.RawArray(ctypes.c_float, self._slot_value_count * 2)
        self._point_counts = mp.Array(ctypes.c_int, [0, 0])
        self._active_slot = mp.Value(ctypes.c_int, 0)
        self._seq = mp.Value(ctypes.c_ulonglong, 0)

    def publish(self, frame: np.ndarray) -> None:
        """覆盖写入最新完整帧，不做阻塞排队。"""
        target_slot = 1 - int(self._active_slot.value)
        count = min(int(frame.shape[0]), self._max_points)
        slot_view = self._slot_view(target_slot)
        if count > 0:
            np.copyto(
                slot_view[:count],
                np.ascontiguousarray(frame[:count, :3], dtype=np.float32),
            )
        self._point_counts[target_slot] = count
        self._active_slot.value = target_slot
        self._seq.value += 1

    def read_if_new(self, last_seq: int) -> Tuple[int, Optional[np.ndarray]]:
        """若有新帧则返回复制后的 ndarray，否则返回 None。"""
        while True:
            seq_before = int(self._seq.value)
            if seq_before == last_seq:
                return last_seq, None

            slot = int(self._active_slot.value)
            point_count = int(self._point_counts[slot])
            if point_count <= 0:
                frame = _EMPTY_XYZ.copy()
            else:
                frame = np.array(self._slot_view(slot)[:point_count], dtype=np.float32, copy=True)

            seq_after = int(self._seq.value)
            if (
                seq_before == seq_after
                and slot == int(self._active_slot.value)
                and point_count == int(self._point_counts[slot])
            ):
                return seq_after, frame

    def _slot_view(self, slot: int) -> np.ndarray:
        buffer_view = np.frombuffer(self._buffer, dtype=np.float32)
        start = slot * self._slot_value_count
        end = start + self._slot_value_count
        return buffer_view[start:end].reshape(self._max_points, 3)


def _handle_raw_packet(assembler: _IdxFrameAssembler, packet: object) -> object:
    """additional_process_1：解析 raw packet，按 idx 输出完整帧。"""
    from innovusion.lidar import DataType  # type: ignore[import-not-found]
    from innovusion.lidar.sdk import ffi  # type: ignore[import-not-found]

    if packet == 0:
        flushed = assembler.flush()
        if flushed is not None:
            return [DataType.POINT, flushed]
        return 0

    if not isinstance(packet, list) or len(packet) < 2:
        return None

    if packet[0] != DataType.POINT:
        return packet

    raw_bytes = packet[1]
    if not isinstance(raw_bytes, (bytes, bytearray)):
        return None

    data = ffi.from_buffer("InnoDataPacket*", raw_bytes)
    frame = assembler.process_packet(data)
    if frame is None:
        return None
    return [DataType.POINT, frame]


def _publish_frame(latest_store: _LatestFrameStore, data: object) -> object:
    """additional_process_2：将完整帧发布到共享最新帧缓冲区。"""
    from innovusion.lidar import DataType  # type: ignore[import-not-found]

    if data == 0:
        return 0
    if not isinstance(data, list) or len(data) < 2:
        return None
    if data[0] == DataType.POINT:
        frame = data[1]
        if not isinstance(frame, np.ndarray):
            return None
        latest_store.publish(frame)
        return 1
    if data[0] in {DataType.STATUS, DataType.MESSAGE, DataType.LOG}:
        return data
    return None


class _CollectMlLidar:
    """封装 MLBaseLidar，逻辑对齐 ml_demo。"""

    def __init__(
        self,
        setup_config: object,
        latest_store: _LatestFrameStore,
        queue_size: int,
    ) -> None:
        from innovusion.lidar import MLBaseLidar, TransType  # type: ignore[import-not-found]

        load_sdk_types()
        outer = self
        self._latest_store = latest_store
        self._queue_size = max(queue_size, 1024)
        self._assembler: Optional[_IdxFrameAssembler] = None

        class _LidarImpl(MLBaseLidar):
            def __init__(self, config: object) -> None:
                super().__init__(config, TransType.QUEUE)
                self.set_queue_size(outer._queue_size)
                self.set_record_frame_count(2_000_000_000)
                self.set_status_callback_per(10)

            def additional_process_1_handle(self, packet: object) -> object:
                if outer._assembler is None:
                    outer._assembler = _IdxFrameAssembler()
                return _handle_raw_packet(outer._assembler, packet)

            def additional_process_2_frame(self, data: object) -> object:
                return _publish_frame(outer._latest_store, data)

        self._impl = _LidarImpl(setup_config)

    def start(self) -> None:
        self._impl.start()


def _ml_worker_entry(
    lidar_cfg: Dict[str, object],
    latest_store: _LatestFrameStore,
    queue_size: int,
) -> None:
    """每个 view 独立进程，内部跑 MLBaseLidar.start()（阻塞）。"""
    setup_config = build_setup_config(lidar_cfg)
    worker = _CollectMlLidar(setup_config, latest_store, queue_size)
    worker.start()


def _terminate_worker(process: mp.Process) -> None:
    """终止 MLBaseLidar worker 及其子进程。"""
    if not process.is_alive():
        return
    process.terminate()
    process.join(timeout=3.0)
    if process.is_alive():
        process.kill()
        process.join(timeout=2.0)


class InnovusionLidarSession(InnovusionLidarSessionBase):
    """单个 view 的 ml_queue 非阻塞最新帧 LiDAR 会话。"""

    def __init__(self, view_name: str, lidar_config: Dict[str, object]) -> None:
        super().__init__(view_name, lidar_config)
        self._worker_process: Optional[mp.Process] = None
        self._stop_requested = False
        self._failed = False
        queue_size = int(lidar_config.get("ml_queue_size", 100_000))
        self._queue_size = max(queue_size, 1_024)
        self._shared_max_points = int(lidar_config.get("shared_max_points", 300_000))
        self._latest_seq = 0
        self._latest_store: Optional[_LatestFrameStore] = None

    @property
    def failed(self) -> bool:
        self._refresh_worker_state()
        return self._failed

    def start(self) -> None:
        load_sdk_types()
        lidar_cfg = dict(self._lidar_config)
        lidar_cfg.setdefault("name", f"client_{self.view_name}")

        self._stop_requested = False
        self._failed = False
        self._latest_seq = 0
        self._latest = None
        self._latest_store = _LatestFrameStore(self._shared_max_points)
        self._worker_process = mp.Process(
            target=_ml_worker_entry,
            args=(lidar_cfg, self._latest_store, self._queue_size),
            name=f"lidar-ml-queue-nonblocking-{self.view_name}",
            daemon=False,
        )
        self._worker_process.start()

    def stop(self) -> None:
        self._stop_requested = True
        if self._worker_process is not None:
            _terminate_worker(self._worker_process)
            self._worker_process = None
        self._latest_store = None

    def read_latest(self) -> np.ndarray:
        """非阻塞读取最新完整帧；若无新帧则返回上次结果。"""
        frame = self._read_new_frame_once()
        if frame is not None:
            return frame
        if self._latest is None:
            return _EMPTY_XYZ.copy()
        return self._latest

    def read_frame(
        self,
        timeout_sec: float = 1.0,
        *,
        allow_stale: bool = True,
    ) -> np.ndarray:
        """等待新完整帧；超时后返回最近一次有效帧或空数组。"""
        frame = self._read_new_frame_once()
        if frame is not None:
            return frame

        deadline = time.monotonic() + max(timeout_sec, 0.0)
        while time.monotonic() < deadline:
            time.sleep(0.005)
            frame = self._read_new_frame_once()
            if frame is not None:
                return frame

        if allow_stale and self._latest is not None:
            return self._latest
        return _EMPTY_XYZ.copy()

    def _read_new_frame_once(self) -> Optional[np.ndarray]:
        self._refresh_worker_state()
        if self._latest_store is None:
            return None
        seq, frame = self._latest_store.read_if_new(self._latest_seq)
        if frame is None:
            return None
        self._latest_seq = seq
        self._latest = frame
        return frame

    def _refresh_worker_state(self) -> None:
        if self._worker_process is None:
            return
        if self._worker_process.is_alive():
            return
        exit_code = self._worker_process.exitcode
        if not self._stop_requested and exit_code not in (0, None):
            self._failed = True
