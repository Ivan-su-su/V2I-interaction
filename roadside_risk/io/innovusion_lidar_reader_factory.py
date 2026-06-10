"""按 config 选择 Innovusion LiDAR session 实现。"""

from __future__ import annotations

import importlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Type

import numpy as np

SESSION_REGISTRY: Dict[str, str] = {
    "xyz_frame": "roadside_risk.io.innovusion_lidar_session_xyz_frame",
    "packet_assemble": "roadside_risk.io.innovusion_lidar_session_packet",
    "ml_queue": "roadside_risk.io.innovusion_lidar_session_ml_queue",
    "ml_queue_nonblocking": "roadside_risk.io.innovusion_lidar_session_ml_queue_nonblocking",
    "debug": "roadside_risk.io.innovusion_lidar_session_debug",
    "legacy": "roadside_risk.io.innovusion_lidar_session",
}


def _import_session_class(session_mode: str) -> Type[object]:
    module_path = SESSION_REGISTRY.get(session_mode)
    if module_path is None:
        raise ValueError(
            f"未知 lidar_session_mode={session_mode!r}，可选: {list(SESSION_REGISTRY)}"
        )
    module = importlib.import_module(module_path)
    session_cls = getattr(module, "InnovusionLidarSession", None)
    if session_cls is None:
        raise AttributeError(f"{module_path} 缺少 InnovusionLidarSession")
    return session_cls


def _read_session_frame(
    session: object,
    timeout_sec: float,
    *,
    allow_stale: bool,
) -> np.ndarray:
    """调用 session.read_frame，兼容未升级 allow_stale 的旧实现。"""
    read_frame = session.read_frame  # type: ignore[attr-defined]
    try:
        return read_frame(timeout_sec=timeout_sec, allow_stale=allow_stale)
    except TypeError:
        return read_frame(timeout_sec=timeout_sec)


class InnovusionLidarReader:
    """管理多个 view 的 LiDAR 会话，分别返回 xyz 点云。"""

    def __init__(self, sessions: Dict[str, object]) -> None:
        if not sessions:
            raise ValueError("至少需要配置一个 LiDAR view。")
        self._sessions = sessions
        self._view_names = list(sessions.keys())

    @classmethod
    def from_views_config(
        cls,
        views: List[Dict[str, object]],
        session_mode: str = "xyz_frame",
    ) -> "InnovusionLidarReader":
        """从 source.views 配置构建多 view 读取器。"""
        sessions: Dict[str, object] = {}
        for view in views:
            if not isinstance(view, dict):
                raise ValueError("source.views 每一项必须是 dict。")
            view_name = str(view.get("name", "")).strip()
            if not view_name:
                raise ValueError("view 配置缺少 name。")
            lidar_cfg = view.get("lidar")
            if not isinstance(lidar_cfg, dict):
                raise ValueError(f"view {view_name} 缺少 lidar 配置。")

            view_session_mode = str(lidar_cfg.get("session_mode", session_mode))
            session_cls = _import_session_class(view_session_mode)
            sessions[view_name] = session_cls(view_name, dict(lidar_cfg))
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

    def read_view_xyz(
        self,
        view_name: str,
        timeout_sec: float = 1.0,
        *,
        allow_stale: bool = True,
    ) -> np.ndarray:
        """读取指定 view 的最新 xyz 点云。"""
        session = self._sessions.get(view_name)
        if session is None:
            raise KeyError(f"未知 view: {view_name}")
        return _read_session_frame(session, timeout_sec, allow_stale=allow_stale)

    def read_all_views_xyz(
        self,
        timeout_sec: float = 1.0,
        *,
        parallel: bool = True,
        allow_stale: bool = True,
    ) -> Dict[str, np.ndarray]:
        """分别读取各 view 点云，不做 merge。"""
        if len(self._view_names) == 1:
            name = self._view_names[0]
            return {name: _read_session_frame(self._sessions[name], timeout_sec, allow_stale=allow_stale)}

        if not parallel:
            return {
                name: _read_session_frame(self._sessions[name], timeout_sec, allow_stale=allow_stale)
                for name in self._view_names
            }

        results: Dict[str, np.ndarray] = {}
        with ThreadPoolExecutor(max_workers=len(self._view_names)) as executor:
            futures = {
                executor.submit(
                    _read_session_frame,
                    self._sessions[name],
                    timeout_sec,
                    allow_stale=allow_stale,
                ): name
                for name in self._view_names
            }
            for future in as_completed(futures):
                view_name = futures[future]
                results[view_name] = future.result()
        return results

    def read_all_views_latest(self) -> Dict[str, np.ndarray]:
        """非阻塞读取各 view 最新点云，优先低时延。"""
        return {name: self._sessions[name].read_latest() for name in self._view_names}
