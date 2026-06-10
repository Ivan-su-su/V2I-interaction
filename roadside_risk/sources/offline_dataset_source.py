"""离线数据集回放数据源。"""

from typing import Dict, Optional

from roadside_risk.datasets.custom_folder_dataset import CustomFolderDataset
from roadside_risk.domain.models import FrameInput
from roadside_risk.sources.base_source import BaseFrameSource


class OfflineDatasetSource(BaseFrameSource):
    """从已有数据集或录制文件夹逐帧读取图像、点云和标定。"""

    def __init__(self, config: Dict[str, object]) -> None:
        """保存离线数据源配置。

        Args:
            config: `source` 配置字典。
        """
        self.config = config
        self.dataset: Optional[object] = None
        self.index = 0

    def start(self) -> None:
        """初始化数据集索引与读取状态。"""
        source_type = str(self.config.get("type", "custom_folder"))
        root = str(self.config["root"])
        if source_type != "custom_folder":
            raise ValueError("当前版本仅支持 custom_folder 离线数据源。")

        views = self.config.get("views")
        if not isinstance(views, list):
            raise ValueError("custom_folder source 需要配置 views 列表。")
        self.dataset = CustomFolderDataset(root=root, views=views)

        self.index = 0

    def read(self) -> Optional[FrameInput]:
        """读取下一帧数据集输入。"""
        if self.dataset is None:
            raise RuntimeError("OfflineDatasetSource 尚未 start。")

        dataset = self.dataset
        if self.index >= len(dataset):  # type: ignore[arg-type]
            return None

        frame = dataset.get_frame(self.index)  # type: ignore[attr-defined]
        self.index += 1
        return frame

    def stop(self) -> None:
        """结束离线回放。"""
        self.dataset = None
        self.index = 0

