"""Innovusion SDK 多 view LiDAR 读取器。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List

import numpy as np

from roadside_risk.io.innovusion_lidar_session import InnovusionLidarSession


class InnovusionLidarReader:
    """管理多个 view 的 LiDAR 会话，分别返回 xyz 点云。"""

    def __init__(self, sessions: Dict[str, InnovusionLidarSession]) -> None:
        if not sessions:
            raise ValueError("至少需要配置一个 LiDAR view。")
        self._sessions = sessions
        self._view_names = list(sessions.keys())

    @classmethod
    def from_views_config(cls, views: List[Dict[str, object]]) -> "InnovusionLidarReader":
        """从 source.views 配置构建多 view 读取器。"""
        sessions: Dict[str, InnovusionLidarSession] = {}
        for view in views:
            if not isinstance(view, dict):
                raise ValueError("source.views 每一项必须是 dict。")
            view_name = str(view.get("name", "")).strip()
            if not view_name:
                raise ValueError("view 配置缺少 name。")
            lidar_cfg = view.get("lidar")
            if not isinstance(lidar_cfg, dict):
                raise ValueError(f"view {view_name} 缺少 lidar 配置。")
            sessions[view_name] = InnovusionLidarSession(view_name, lidar_cfg)
        return cls(sessions)

    @property
    def view_names(self) -> List[str]:
        return list(self._view_names)

    def start(self) -> None:
        for session in self._sessions.values():
            session.start()

    def stop(self) -> None:
        for session in self._sessions.values():
            session.stop()

    @property
    def failed(self) -> bool:
        return any(session.failed for session in self._sessions.values())

    def read_view_xyz(self, view_name: str, timeout_sec: float = 1.0) -> np.ndarray:
        """读取指定 view 的最新 xyz 点云。"""
        session = self._sessions.get(view_name)
        if session is None:
            raise KeyError(f"未知 view: {view_name}")
        return session.read_frame(timeout_sec=timeout_sec)

    def read_all_views_xyz(
        self,
        timeout_sec: float = 1.0,
        *,
        parallel: bool = True,
    ) -> Dict[str, np.ndarray]:
        """分别读取各 view 点云，不做 merge。"""
        if len(self._view_names) == 1:
            name = self._view_names[0]
            return {name: self._sessions[name].read_frame(timeout_sec=timeout_sec)}

        if not parallel:
            return {
                name: self._sessions[name].read_frame(timeout_sec=timeout_sec)
                for name in self._view_names
            }

        results: Dict[str, np.ndarray] = {}
        with ThreadPoolExecutor(max_workers=len(self._view_names)) as executor:
            futures = {
                executor.submit(self._sessions[name].read_frame, timeout_sec): name
                for name in self._view_names
            }
            for future in as_completed(futures):
                view_name = futures[future]
                results[view_name] = future.result()
        return results

    def read_all_views_latest(self) -> Dict[str, np.ndarray]:
        """非阻塞读取各 view 最新点云，优先低时延。"""
        return {name: self._sessions[name].read_latest() for name in self._view_names}
