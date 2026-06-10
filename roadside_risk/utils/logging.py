"""日志工具。"""

import logging


class LoggerFactory:
    """创建项目统一风格的 logger。"""

    def get_logger(self, name: str) -> logging.Logger:
        """获取指定名称的 logger。

        Args:
            name: logger 名称。

        Returns:
            标准库 logger。
        """
        logger = logging.getLogger(name)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        return logger

