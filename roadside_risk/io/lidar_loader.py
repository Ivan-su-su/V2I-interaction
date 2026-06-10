"""LiDAR 点云读取器。"""

from pathlib import Path
from typing import Dict, List

import numpy as np


class LidarLoader:
    """从磁盘读取 LiDAR xyz 点云。"""

    def load(self, path: str) -> np.ndarray:
        """读取指定路径的点云，并返回 xyz 数组。

        Args:
            path: 点云文件路径，支持 `.npy`、`.bin`、`.pcd`。

        Returns:
            shape 为 `[N, 3]` 的 xyz 点云。

        Raises:
            FileNotFoundError: 点云文件不存在。
            ValueError: 点云内容或格式不支持。
        """
        lidar_path = Path(path)
        if not lidar_path.is_file():
            raise FileNotFoundError(f"点云文件不存在: {lidar_path}")

        suffix = lidar_path.suffix.lower()
        if suffix == ".npy":
            points = np.load(lidar_path)
        elif suffix == ".bin":
            points = np.fromfile(lidar_path, dtype=np.float32)
            if points.size % 4 == 0:
                points = points.reshape(-1, 4)
            elif points.size % 3 == 0:
                points = points.reshape(-1, 3)
            else:
                raise ValueError(f"bin 点云无法按 xyz 或 xyzi 解析: {lidar_path}")
        elif suffix == ".pcd":
            points = self._load_pcd(lidar_path)
        else:
            raise ValueError(f"不支持的点云格式: {lidar_path.suffix}")

        return self._ensure_xyz(points, lidar_path)

    def _load_pcd(self, path: Path) -> np.ndarray:
        """读取 ASCII 或 binary PCD 点云。"""
        with path.open("rb") as file:
            header_lines: List[str] = []
            while True:
                raw_line = file.readline()
                if raw_line == b"":
                    raise ValueError(f"PCD 文件缺少 DATA 行: {path}")
                line = raw_line.decode("ascii", errors="ignore").strip()
                header_lines.append(line)
                if line.startswith("DATA"):
                    data_type = line.split(maxsplit=1)[1].lower()
                    break

            header = self._parse_pcd_header(header_lines)
            fields = header.get("FIELDS", [])
            if not {"x", "y", "z"}.issubset(set(fields)):
                raise ValueError(f"PCD 文件必须包含 x/y/z 字段: {path}")

            point_count = int(header.get("POINTS", [header.get("WIDTH", ["0"])[0]])[0])
            field_count = len(fields)

            if data_type == "ascii":
                data = np.loadtxt(file, dtype=np.float32)
                if data.ndim == 1:
                    data = data.reshape(1, -1)
            elif data_type == "binary":
                dtype = self._pcd_dtype(header)
                raw = np.fromfile(file, dtype=dtype, count=point_count)
                data = np.column_stack([raw[field] for field in fields])
            else:
                raise ValueError(f"暂不支持的 PCD DATA 类型: {data_type}")

        if data.shape[1] != field_count:
            raise ValueError(f"PCD 字段数量与数据列数不一致: {path}")

        xyz_indices = [fields.index(axis) for axis in ("x", "y", "z")]
        return data[:, xyz_indices].astype(np.float32, copy=False)

    def _parse_pcd_header(self, header_lines: List[str]) -> Dict[str, List[str]]:
        """把 PCD 头部解析为字典。"""
        header: Dict[str, List[str]] = {}
        for line in header_lines:
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            header[parts[0]] = parts[1:]
        return header

    def _pcd_dtype(self, header: Dict[str, List[str]]) -> np.dtype:
        """根据 PCD 头部构造 numpy 结构化 dtype。"""
        fields = header["FIELDS"]
        sizes = [int(value) for value in header["SIZE"]]
        types = header["TYPE"]
        counts = [int(value) for value in header.get("COUNT", ["1"] * len(fields))]

        dtype_fields = []
        for field, size, type_code, count in zip(fields, sizes, types, counts):
            dtype = self._pcd_scalar_dtype(size, type_code)
            dtype_fields.append((field, dtype, (count,)) if count > 1 else (field, dtype))
        return np.dtype(dtype_fields)

    def _pcd_scalar_dtype(self, size: int, type_code: str) -> np.dtype:
        """把 PCD 标量类型转换为 numpy dtype。"""
        mapping = {
            ("F", 4): np.float32,
            ("F", 8): np.float64,
            ("I", 1): np.int8,
            ("I", 2): np.int16,
            ("I", 4): np.int32,
            ("U", 1): np.uint8,
            ("U", 2): np.uint16,
            ("U", 4): np.uint32,
        }
        key = (type_code.upper(), size)
        if key not in mapping:
            raise ValueError(f"不支持的 PCD 字段类型: TYPE={type_code}, SIZE={size}")
        return np.dtype(mapping[key])

    def _ensure_xyz(self, points: np.ndarray, path: Path) -> np.ndarray:
        """校验点云数组并截取前三列 xyz。"""
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError(f"点云必须是 shape [N, >=3] 的数组: {path}")
        return points[:, :3].astype(np.float32, copy=False)

