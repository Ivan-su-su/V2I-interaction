"""在线设备实时数据源。"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from roadside_risk.domain.models import FrameInput
from roadside_risk.domain.models import ViewInput
from roadside_risk.io.calib_loader import CalibrationLoader
from roadside_risk.io.innovusion_lidar_reader_factory import InnovusionLidarReader
from roadside_risk.io.rgb_camera import RGBCamera
from roadside_risk.sources.base_source import BaseFrameSource
from roadside_risk.utils.logging import LoggerFactory


class OnlineDeviceSource(BaseFrameSource):
    """从 RTSP 相机和 Innovusion LiDAR SDK 读取实时帧输入。"""

    def __init__(self, config: Dict[str, object]) -> None:
        views = config.get("views")
        if not isinstance(views, list) or not views:
            raise ValueError("online source 需要非空 views 列表。")

        self.config = config
        self._views = views
        self._view_names = [str(view["name"]) for view in views]
        self._calibs: Dict[str, Dict[str, object]] = {}
        self._cameras: Dict[str, RGBCamera] = {}
        self._enable_lidar = bool(config.get("enable_lidar", True))
        session_mode = str(config.get("lidar_session_mode", "xyz_frame"))
        self._lidar_reader: Optional[InnovusionLidarReader] = None
        if self._enable_lidar:
            self._lidar_reader = InnovusionLidarReader.from_views_config(
                views,
                session_mode=session_mode,
            )
        self._calib_loader = CalibrationLoader()
        self._frame_count = 0

        camera_cfg = config.get("camera")
        if isinstance(camera_cfg, dict):
            self._camera_frame_interval = float(camera_cfg.get("frame_interval", 0.05))
            self._camera_grab_skip = int(camera_cfg.get("grab_skip", 1))
        else:
            camera_cfg = {}
            self._camera_frame_interval = 0.05
            self._camera_grab_skip = 1
        self._camera_cfg = camera_cfg

        self._lidar_timeout_sec = float(config.get("lidar_timeout_sec", 0.5))
        self._use_latest_lidar = bool(config.get("lidar_use_latest", True))
        self._allow_stale_lidar = bool(config.get("lidar_allow_stale", False))
        self._camera_warmup_timeout_sec = float(config.get("camera_warmup_timeout_sec", 15.0))
        self._camera_warmup_poll_interval_sec = float(
            config.get("camera_warmup_poll_interval_sec", 0.2)
        )
        self._logger = LoggerFactory().get_logger("roadside_risk.online_source")

    @property
    def view_names(self) -> List[str]:
        return list(self._view_names)

    def start(self) -> None:
        """启动相机与 LiDAR。"""
        root = Path(str(self.config.get("root", ".")))
        for view in self._views:
            view_name = str(view["name"])
            calib_path = view.get("calib_path", view.get("calib"))
            if calib_path is None:
                raise ValueError(f"view {view_name} 缺少 calib_path。")
            calib_file = Path(str(calib_path))
            if not calib_file.is_absolute():
                calib_file = root / calib_file
            self._calibs[view_name] = self._calib_loader.load(str(calib_file))

            camera_rtsp = view.get("camera_rtsp")
            if camera_rtsp is None:
                raise ValueError(f"view {view_name} 缺少 camera_rtsp。")

            frame_interval = float(view.get("frame_interval", self._camera_frame_interval))
            grab_skip = int(view.get("grab_skip", self._camera_grab_skip))
            use_gstreamer = bool(
                view.get("use_gstreamer", self._camera_cfg.get("use_gstreamer", False))
            )
            use_jetson_decoder = bool(
                view.get("use_jetson_decoder", self._camera_cfg.get("use_jetson_decoder", False))
            )
            gst_latency = int(view.get("gst_latency", self._camera_cfg.get("gst_latency", 0)))
            camera = RGBCamera(
                camera_rtsp=str(camera_rtsp),
                frame_interval=frame_interval,
                grab_skip=grab_skip,
                use_gstreamer=use_gstreamer,
                use_jetson_decoder=use_jetson_decoder,
                gst_latency=gst_latency,
            )
            camera.start()
            self._cameras[view_name] = camera

        if self._lidar_reader is not None:
            self._lidar_reader.start()
        else:
            self._wait_for_cameras_ready()

    def read(self) -> Optional[FrameInput]:
        """读取一帧多视角输入；图像与 LiDAR 分别取最新值，不做硬同步。"""
        if self._lidar_reader is not None and self._lidar_reader.failed:
            return None

        lidar_map = self.read_all_lidar_xyz()
        view_inputs: List[ViewInput] = []
        frame_timestamp: Optional[float] = None

        for view_name in self._view_names:
            image, image_ts = self._cameras[view_name].get_one_frame()
            if image is None:
                self._logger.debug("view %s 暂无可用图像帧", view_name)
                return None
            if frame_timestamp is None or (image_ts is not None and image_ts > frame_timestamp):
                frame_timestamp = image_ts

            view_inputs.append(
                ViewInput(
                    view_name=view_name,
                    image=image,
                    lidar_xyz=lidar_map.get(view_name, np.empty((0, 3), dtype=np.float32)),
                    calib=self._calibs[view_name],
                )
            )

        self._frame_count += 1
        return FrameInput(
            frame_id=str(self._frame_count),
            timestamp=frame_timestamp if frame_timestamp is not None else time.time(),
            views=view_inputs,
        )

    def stop(self) -> None:
        """释放相机和 LiDAR 资源。"""
        if self._lidar_reader is not None:
            self._lidar_reader.stop()
        for camera in self._cameras.values():
            camera.stop()
        self._cameras.clear()

    def _wait_for_cameras_ready(self) -> bool:
        """等待所有 RTSP 相机解码出首帧；纯图像模式下替代 LiDAR 启动带来的预热时间。"""
        deadline = time.time() + self._camera_warmup_timeout_sec
        self._logger.info(
            "等待相机首帧，timeout=%.1fs views=%s",
            self._camera_warmup_timeout_sec,
            ",".join(self._view_names),
        )
        while time.time() < deadline:
            pending_views = [
                view_name
                for view_name in self._view_names
                if self._cameras[view_name].get_one_frame()[0] is None
            ]
            if not pending_views:
                self._logger.info("相机首帧已就绪")
                return True
            time.sleep(self._camera_warmup_poll_interval_sec)

        pending_views = [
            view_name
            for view_name in self._view_names
            if self._cameras[view_name].get_one_frame()[0] is None
        ]
        self._logger.warning(
            "相机首帧预热超时，仍未就绪: %s",
            ",".join(pending_views),
        )
        return False

    def read_all_lidar_xyz(self) -> Dict[str, np.ndarray]:
        """分别读取各 view 点云，返回 {view_name: [N, 3]}，不做 merge。"""
        if self._lidar_reader is None:
            return {name: np.empty((0, 3), dtype=np.float32) for name in self._view_names}

        if self._lidar_reader.failed:
            return {name: np.empty((0, 3), dtype=np.float32) for name in self._view_names}

        if self._use_latest_lidar:
            return self._lidar_reader.read_all_views_latest()
        return self._lidar_reader.read_all_views_xyz(
            timeout_sec=self._lidar_timeout_sec,
            parallel=True,
            allow_stale=self._allow_stale_lidar,
        )

    def read_lidar_from_sdk(self, view_name: str) -> np.ndarray:
        """读取单个 view 的 xyz 点云。"""
        if self._lidar_reader is None:
            return np.empty((0, 3), dtype=np.float32)
        if self._use_latest_lidar:
            return self._lidar_reader.read_all_views_latest().get(
                view_name,
                np.empty((0, 3), dtype=np.float32),
            )
        return self._lidar_reader.read_view_xyz(
            view_name,
            timeout_sec=self._lidar_timeout_sec,
            allow_stale=self._allow_stale_lidar,
        )
