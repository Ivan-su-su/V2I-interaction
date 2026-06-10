"""统一帧数据源接口。"""

from abc import ABC, abstractmethod
from typing import Optional

from roadside_risk.domain.models import FrameInput


class BaseFrameSource(ABC):
    """在线设备流和离线数据集回放共用的数据源基类。"""

    def start(self) -> None:
        """启动数据源。"""
        raise NotImplementedError

    @abstractmethod
    def read(self) -> Optional[FrameInput]:
        """读取一帧统一格式输入。"""
        raise NotImplementedError

    def stop(self) -> None:
        """停止并释放数据源。"""
        raise NotImplementedError

