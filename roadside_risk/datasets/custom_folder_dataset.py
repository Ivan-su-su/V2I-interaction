"""自定义录制文件夹数据集适配器。"""

from pathlib import Path
from typing import Dict, List, Set

from roadside_risk.domain.models import FrameInput
from roadside_risk.domain.models import ViewInput
from roadside_risk.io.calib_loader import CalibrationLoader
from roadside_risk.io.image_loader import ImageLoader
from roadside_risk.io.lidar_loader import LidarLoader


class CustomFolderDataset:
    """读取用户自定义目录结构中的多视角图像、点云和标定。"""

    def __init__(self, root: str, views: List[Dict[str, object]]) -> None:
        """保存数据根目录和视角配置。

        Args:
            root: 数据集根目录。
            views: 多视角配置，每个视角包含 `name`、`image_dir`、`lidar_dir`、
                `calib_path`。

        Raises:
            FileNotFoundError: 数据根目录或必要子目录不存在。
            ValueError: 配置字段缺失或多视角帧数不一致。
        """
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"数据集根目录不存在: {self.root}")

        self.views = views
        self.image_loader = ImageLoader()
        self.lidar_loader = LidarLoader()
        self.calib_loader = CalibrationLoader()
        self._view_items = [self._build_view_items(view) for view in views]
        self._length = self._validate_lengths()

    def __len__(self) -> int:
        """返回可回放的帧数。"""
        return self._length

    def get_frame(self, index: int) -> FrameInput:
        """读取指定索引的一帧多视角数据。

        Args:
            index: 帧索引。

        Returns:
            统一格式的多视角帧输入。

        Raises:
            IndexError: 帧索引越界。
        """
        if index < 0 or index >= self._length:
            raise IndexError(f"帧索引越界: {index}")

        view_inputs: List[ViewInput] = []
        frame_id = self._view_items[0]["frame_ids"][index]
        for item in self._view_items:
            image = self.image_loader.load(str(item["images"][index]))
            lidar_xyz = self.lidar_loader.load(str(item["lidars"][index]))
            calib = self.calib_loader.load(str(item["calib"]))
            view_inputs.append(
                ViewInput(
                    view_name=str(item["name"]),
                    image=image,
                    lidar_xyz=lidar_xyz,
                    calib=calib,
                )
            )

        return FrameInput(frame_id=frame_id, timestamp=None, views=view_inputs)

    def _build_view_items(self, view: Dict[str, object]) -> Dict[str, object]:
        """构建单个视角的文件列表。"""
        required = ("name", "image_dir", "lidar_dir", "calib_path")
        missing = [key for key in required if key not in view]
        if missing:
            raise ValueError(f"视角配置缺少字段: {missing}")

        image_dir = self.root / str(view["image_dir"])
        lidar_dir = self.root / str(view["lidar_dir"])
        calib_path = self.root / str(view["calib_path"])
        if not image_dir.is_dir():
            raise FileNotFoundError(f"图像目录不存在: {image_dir}")
        if not lidar_dir.is_dir():
            raise FileNotFoundError(f"点云目录不存在: {lidar_dir}")
        if not calib_path.is_file():
            raise FileNotFoundError(f"标定文件不存在: {calib_path}")

        images = self._sorted_files(image_dir, {".jpg", ".jpeg", ".png", ".bmp"})
        lidars = self._sorted_files(lidar_dir, {".npy", ".bin", ".pcd"})
        if not images:
            raise ValueError(f"图像目录为空: {image_dir}")
        if not lidars:
            raise ValueError(f"点云目录为空: {lidar_dir}")

        image_stems = [path.stem for path in images]
        lidar_stems = [path.stem for path in lidars]
        common_stems = sorted(set(image_stems) & set(lidar_stems), key=self._natural_key)
        if not common_stems:
            raise ValueError(f"图像与点云没有同名帧: {image_dir}, {lidar_dir}")

        image_map = {path.stem: path for path in images}
        lidar_map = {path.stem: path for path in lidars}
        return {
            "name": str(view["name"]),
            "images": [image_map[stem] for stem in common_stems],
            "lidars": [lidar_map[stem] for stem in common_stems],
            "calib": calib_path,
            "frame_ids": common_stems,
        }

    def _validate_lengths(self) -> int:
        """校验多视角帧 ID 是否一致。"""
        if not self._view_items:
            raise ValueError("至少需要配置一个视角。")

        reference_ids = self._view_items[0]["frame_ids"]
        for item in self._view_items[1:]:
            if item["frame_ids"] != reference_ids:
                raise ValueError("多视角图像/点云帧 ID 不一致，暂不做时间同步。")
        return len(reference_ids)

    def _sorted_files(self, directory: Path, suffixes: Set[str]) -> List[Path]:
        """按自然顺序列出指定后缀文件。"""
        return sorted(
            [path for path in directory.iterdir() if path.suffix.lower() in suffixes],
            key=lambda path: self._natural_key(path.stem),
        )

    def _natural_key(self, value: str) -> List[object]:
        """生成自然排序 key，使 2 排在 10 之前。"""
        parts: List[object] = []
        current = ""
        is_digit = value[:1].isdigit()
        for char in value:
            if char.isdigit() == is_digit:
                current += char
            else:
                parts.append(int(current) if is_digit else current)
                current = char
                is_digit = char.isdigit()
        if current:
            parts.append(int(current) if is_digit else current)
        return parts

