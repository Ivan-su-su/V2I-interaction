"""配置读取工具。"""

from pathlib import Path
from typing import Dict


class ConfigLoader:
    """读取并管理在线/离线运行配置。"""

    def load(self, path: str) -> Dict[str, object]:
        """读取 YAML 配置文件。

        Args:
            path: YAML 配置文件路径。

        Returns:
            配置字典。

        Raises:
            FileNotFoundError: 配置文件不存在。
            ImportError: 未安装 PyYAML。
            ValueError: 配置文件内容不是字典。
        """
        config_path = Path(path)
        if not config_path.is_file():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")

        try:
            import yaml
        except ImportError as exc:
            raise ImportError("需要安装 PyYAML 才能读取 YAML 配置。") from exc

        with config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError(f"配置文件必须解析为字典: {config_path}")

        return config

