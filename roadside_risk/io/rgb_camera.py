"""低延迟 RTSP 相机读取。"""

from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import numpy as np


class RGBCamera:
    """后台线程持续刷新，只保留最新一帧。"""

    def __init__(
        self,
        camera_rtsp: str,
        frame_interval: float = 0.05,
        grab_skip: int = 1,
        use_gstreamer: bool = False,
        use_jetson_decoder: bool = False,
        gst_latency: int = 0,
    ) -> None:
        """初始化 RTSP 相机。

        Args:
            camera_rtsp: RTSP 地址。
            frame_interval: 解码并更新最新帧的时间间隔，默认 0.05 约 20 FPS。
            grab_skip: 每次 retrieve 前先 grab 的次数，用于丢弃旧帧。
            use_gstreamer: 是否使用 GStreamer 管线读取 RTSP。
            use_jetson_decoder: GStreamer 模式下是否使用 Jetson 硬件解码。
            gst_latency: GStreamer RTSP 缓冲延迟，单位 ms。低延迟可设为 0。
        """
        import cv2  # type: ignore[import-not-found]

        self.camera_rtsp = camera_rtsp
        self.frame_interval = float(frame_interval)
        self.grab_skip = max(1, int(grab_skip))
        self.use_gstreamer = bool(use_gstreamer)
        self.use_jetson_decoder = bool(use_jetson_decoder)
        self.gst_latency = int(gst_latency)

        self.status = False
        self.frame: Optional[np.ndarray] = None
        self.timestamp: Optional[float] = None

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self.cap = self._open_capture(cv2)

        if not self.cap.isOpened():
            raise RuntimeError(f"无法连接到 RTSP 流: {self.camera_rtsp}")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 10.0)

    def _open_capture(self, cv2):
        """根据配置打开 RTSP 流。"""

        if not self.use_gstreamer:
            cap = cv2.VideoCapture(self.camera_rtsp, cv2.CAP_FFMPEG)

            # 对普通 RTSP 模式尽量减少 OpenCV 内部缓存。
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            return cap

        pipeline = self._build_gstreamer_pipeline()

        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)

        return cap

    def _build_gstreamer_pipeline(self) -> str:
        """构造 GStreamer RTSP 管线。"""

        if self.use_jetson_decoder:
            pipeline = (
                f"rtspsrc location={self.camera_rtsp} latency={self.gst_latency} ! "
                "rtph264depay ! "
                "h264parse ! "
                "nvv4l2decoder ! "
                "nvvidconv ! "
                "video/x-raw, format=BGRx ! "
                "videoconvert ! "
                "video/x-raw, format=BGR ! "
                "appsink drop=true sync=false max-buffers=1"
            )
        else:
            pipeline = (
                f"rtspsrc location={self.camera_rtsp} latency={self.gst_latency} ! "
                "rtph264depay ! "
                "h264parse ! "
                "avdec_h264 ! "
                "videoconvert ! "
                "video/x-raw, format=BGR ! "
                "appsink drop=true sync=false max-buffers=1"
            )

        return pipeline

    def start(self) -> None:
        """启动后台读取线程。"""

        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()

    def _update(self) -> None:
        """后台持续刷新最新帧。"""

        while self._running:
            start_time = time.time()

            grabbed = False

            for _ in range(self.grab_skip):
                if self.cap.grab():
                    grabbed = True
                else:
                    with self._lock:
                        self.status = False
                    time.sleep(0.02)
                    break

            if not grabbed:
                continue

            ret, frame = self.cap.retrieve()

            if not ret:
                with self._lock:
                    self.status = False
                time.sleep(0.05)
                continue

            current_time = time.time()

            with self._lock:
                self.status = True
                self.frame = frame
                self.timestamp = current_time

            elapsed = time.time() - start_time
            sleep_time = self.frame_interval - elapsed

            if sleep_time > 0:
                time.sleep(sleep_time)

    def get_one_frame(self) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """返回当前缓存中的最新帧，不 copy，调用方勿原地修改。"""

        with self._lock:
            if not self.status or self.frame is None:
                return None, None

            return self.frame, self.timestamp

    def stop(self) -> None:
        """停止线程并释放相机。"""

        self._running = False

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

        self.cap.release()