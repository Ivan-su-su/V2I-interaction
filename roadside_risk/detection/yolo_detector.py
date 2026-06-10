"""YOLOv8 检测器封装。"""

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from roadside_risk.domain.models import Detection2D


class YOLODetector:
    """调用 YOLOv8 从图像中生成 2D 检测框。"""

    def __init__(
        self,
        checkpoint: str,
        conf_threshold: float,
        iou_threshold: float,
        class_groups: Dict[str, List[str]],
        device: str = "cpu",
        imgsz: int = 640,
        half: bool = False,
        agnostic_nms: bool = False,
    ) -> None:
        """保存 YOLO 模型路径、阈值、类别分组和推理配置。

        Args:
            checkpoint: YOLO 权重路径，可以是 .pt、.onnx 或 .engine。
            conf_threshold: 置信度阈值。
            iou_threshold: NMS IoU 阈值。
            class_groups: 需要保留的类别分组。
            device: 推理设备，如 `cpu`、`cuda`、`0`。
            imgsz: YOLO 推理输入尺寸，例如 640。1080p 原图会被 letterbox 到该尺寸。
            half: 是否使用 FP16 推理。Jetson CUDA/TensorRT 部署时建议开启。
            agnostic_nms: 是否使用类别无关 NMS。

        Raises:
            FileNotFoundError: 权重文件不存在。
            ImportError: 未安装 ultralytics。
            ValueError: 阈值参数非法。
        """
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"YOLO 权重文件不存在: {checkpoint_path}")
        try:
            from ultralytics import YOLO  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("需要安装 ultralytics 才能使用 YOLODetector。") from exc

        self.model = YOLO(str(checkpoint_path), task="detect")
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.class_groups = class_groups
        self.device = device
        self.imgsz = int(imgsz)
        self.half = bool(half)
        self.agnostic_nms = bool(agnostic_nms)

        self.allowed_class_names = {
            class_name
            for group_names in class_groups.values()
            for class_name in group_names
        }

    def detect(self, image: np.ndarray, view_name: str) -> List[Detection2D]:
        """对单张图像执行 2D 检测。"""
        return self.detect_batch([image], [view_name])[0]

    def detect_batch(
        self,
        images: Sequence[np.ndarray],
        view_names: Sequence[str],
    ) -> List[List[Detection2D]]:
        """对多张图像执行 batch 2D 检测。

        Args:
            images: 输入图像数组列表，shape 应为 [H, W, 3] 或 [H, W, 4]。
            view_names: 与图像一一对应的视角名称列表。

        Returns:
            与输入图像等长的检测结果列表。

        Raises:
            ValueError: 输入图像或视角信息非法。
        """
        if len(images) != len(view_names):
            raise ValueError("images 和 view_names 的长度必须一致。")
        if not images:
            return []
        clean_images: List[np.ndarray] = []
        for image in images:
            if image.ndim != 3 or image.shape[2] not in (3, 4):
                raise ValueError("YOLODetector 需要 shape [H, W, 3/4] 的图像输入。")

            # 如果输入是 RGBA/BGRA，YOLO 只需要前三个通道。
            # 这里不做 BGR/RGB 转换，因为 ultralytics 可以直接接收 OpenCV 风格 ndarray。
            if image.shape[2] == 4:
                image = image[:, :, :3]

            # 确保内存连续，避免推理前隐式复制造成额外开销。
            clean_images.append(np.ascontiguousarray(image))

        results = self.model.predict(
            source=clean_images,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            half=self.half,
            agnostic_nms=self.agnostic_nms,
            verbose=False,
            show=False,
            save=False,
        )
        batch_detections: List[List[Detection2D]] = []
        for result, view_name in zip(results, view_names):
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                batch_detections.append([])
                continue

            class_name_map = result.names

            # Ultralytics 的 boxes.xyxy 通常已经恢复到原始输入图像坐标。
            # 如果原图是 1920x1080，这里的 xyxy 一般也是 1920x1080 坐标系。
            xyxy = boxes.xyxy.cpu().numpy()
            scores = boxes.conf.cpu().numpy()
            class_ids = boxes.cls.cpu().numpy().astype(np.int32)

            detections: List[Detection2D] = []
            for bbox_xyxy, score, class_id in zip(xyxy, scores, class_ids):
                class_name = str(class_name_map[int(class_id)])
                if class_name not in self.allowed_class_names:
                    continue

                detections.append(
                    Detection2D(
                        det_id=len(detections),
                        view_name=view_name,
                        class_name=class_name,
                        class_id=int(class_id),
                        score=float(score),
                        bbox_xyxy=np.asarray(bbox_xyxy, dtype=np.float32),
                    )
                )

            batch_detections.append(detections)

        return batch_detections