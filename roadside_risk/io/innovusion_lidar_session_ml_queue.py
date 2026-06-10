"""Innovusion LiDAR — MLBaseLidar 多进程队列模式（对齐 ml_demo，config 名 ml_queue）。"""

from __future__ import annotations

import multiprocessing as mp
import threading
from queue import Empty
from typing import Dict, List, Optional

import numpy as np

from roadside_risk.io.innovusion_lidar_common import (
    _EMPTY_XYZ,
    InnovusionLidarSessionBase,
    build_setup_config,
    enqueue_frame,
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


def _handle_raw_packet(assembler: _IdxFrameAssembler, packet: object) -> object:
    """additional_process_1：解析 raw packet，按 idx 输出完整帧。"""
    from innovusion.lidar import DataType  # type: ignore[import-not-found]
    from innovusion.lidar.sdk import ffi  # type: ignore[import-not-found]

    if packet == 0:
        flushed = assembler.flush()
        if flushed is not None and flushed.size > 0:
            return [DataType.POINT, flushed]
        return 0

    if not isinstance(packet, list) or len(packet) < 2:
        return None

    packet_type = packet[0]
    if packet_type == DataType.POINT:
        raw_bytes = packet[1]
        if not isinstance(raw_bytes, (bytes, bytearray)):
            return None
        data = ffi.from_buffer("InnoDataPacket*", raw_bytes)
        frame = assembler.process_packet(data)
        if frame is None:
            return None
        return [DataType.POINT, frame]

    if packet_type in {DataType.STATUS, DataType.MESSAGE, DataType.LOG}:
        return packet
    return None


def _emit_frame(frame_output_queue: "mp.Queue[np.ndarray]", data: object) -> object:
    """additional_process_2：将完整帧写入跨进程队列。"""
    from innovusion.lidar import DataType  # type: ignore[import-not-found]

    if data == 0:
        return 0

    if not isinstance(data, list) or len(data) < 2:
        return None

    if data[0] == DataType.POINT:
        frame = data[1]
        if not isinstance(frame, np.ndarray):
            return None
        try:
            frame_output_queue.put(frame, timeout=5.0)
        except Exception:
            return None
        # MLBaseLidar 会对返回值做 `if result == 0`；不能返回 ndarray。
        return 1

    if data[0] in {DataType.STATUS, DataType.MESSAGE, DataType.LOG}:
        return data
    return None


class _CollectMlLidar:
    """封装 MLBaseLidar，逻辑对齐 ml_demo。"""

    def __init__(
        self,
        setup_config: object,
        frame_output_queue: "mp.Queue[np.ndarray]",
        queue_size: int,
    ) -> None:
        from innovusion.lidar import MLBaseLidar, TransType  # type: ignore[import-not-found]

        load_sdk_types()
        outer = self
        self._frame_output_queue = frame_output_queue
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
                return _emit_frame(outer._frame_output_queue, data)

        self._impl = _LidarImpl(setup_config)

    def start(self) -> None:
        self._impl.start()


def _ml_worker_entry(
    lidar_cfg: Dict[str, object],
    frame_output_queue: "mp.Queue[np.ndarray]",
    queue_size: int,
) -> None:
    """每个 view 独立进程，内部跑 MLBaseLidar.start()（阻塞）。"""
    setup_config = build_setup_config(lidar_cfg)
    worker = _CollectMlLidar(setup_config, frame_output_queue, queue_size)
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
    """单个 view 的 ml_queue（ml_demo 同构）LiDAR 会话。"""

    def __init__(self, view_name: str, lidar_config: Dict[str, object]) -> None:
        super().__init__(view_name, lidar_config)
        self._frame_output_queue: "mp.Queue[np.ndarray]" = mp.Queue(maxsize=4)
        self._worker_process: Optional[mp.Process] = None
        self._bridge_thread: Optional[threading.Thread] = None
        self._stop_requested = False
        self._failed = False
        queue_size = int(lidar_config.get("ml_queue_size", 100_000))
        self._queue_size = max(queue_size, 1_024)

    @property
    def failed(self) -> bool:
        return self._failed

    def read_frame(
        self,
        timeout_sec: float = 1.0,
        *,
        allow_stale: bool = True,
    ) -> np.ndarray:
        """阻塞读取一帧；超时后返回空数组或最近一次有效帧。"""
        frame = self._drain_queue(timeout=timeout_sec)
        if frame is None:
            if not allow_stale or self._latest is None:
                return _EMPTY_XYZ.copy()
            return self._latest
        self._latest = frame
        return frame

    def start(self) -> None:
        load_sdk_types()
        lidar_cfg = dict(self._lidar_config)
        lidar_cfg.setdefault("name", f"client_{self.view_name}")

        self._stop_requested = False
        self._failed = False
        self._worker_process = mp.Process(
            target=_ml_worker_entry,
            args=(lidar_cfg, self._frame_output_queue, self._queue_size),
            name=f"lidar-ml-queue-{self.view_name}",
            daemon=False,
        )
        self._worker_process.start()
        self._bridge_thread = threading.Thread(
            target=self._bridge_output_loop,
            name=f"lidar-ml-queue-bridge-{self.view_name}",
            daemon=True,
        )
        self._bridge_thread.start()

    def stop(self) -> None:
        self._stop_requested = True
        if self._worker_process is not None:
            _terminate_worker(self._worker_process)
            self._worker_process = None
        if self._bridge_thread is not None:
            self._bridge_thread.join(timeout=2.0)
            self._bridge_thread = None
        self._drain_frame_output_queue()

    def _bridge_output_loop(self) -> None:
        """将 worker 拼好的整帧转发到 session 读队列，供 read_frame 阻塞读取。"""
        while not self._stop_requested:
            if self._worker_process is not None and not self._worker_process.is_alive():
                exit_code = self._worker_process.exitcode
                if exit_code not in (0, None):
                    self._failed = True
                break
            try:
                frame = self._frame_output_queue.get(timeout=0.2)
            except Empty:
                continue
            enqueue_frame(self._queue, frame)

        self._drain_frame_output_queue()

    def _drain_frame_output_queue(self) -> None:
        while True:
            try:
                frame = self._frame_output_queue.get_nowait()
            except Empty:
                break
            enqueue_frame(self._queue, frame)
