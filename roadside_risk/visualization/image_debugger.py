"""图像调试可视化器。"""

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from roadside_risk.domain.models import Detection2D


class ImageDebugger:
    """在图像上绘制 2D 框、检测 ID 和投影前景体素。"""

    def draw_detections_only(
        self,
        image: np.ndarray,
        detections: List[Detection2D],
        output_path: str,
    ) -> None:
        """仅绘制 2D 检测框与标签，不绘制投影点。

        Args:
            image: 原始图像。
            detections: 2D 检测结果。
            output_path: 图像保存路径。
        """
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("ImageDebugger 需要安装 opencv-python。") from exc

        canvas = image.copy()
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox_xyxy.astype(np.int32).tolist()
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{detection.det_id}:{detection.class_name} {detection.score:.2f}"
            cv2.putText(
                canvas,
                label,
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output), canvas)

    def draw(
        self,
        image: np.ndarray,
        detections: List[Detection2D],
        uv: np.ndarray,
        det_ids_for_uv: Optional[np.ndarray],
        output_path: str,
        header_lines: Optional[List[str]] = None,
        point_radius: int = 1,
        bsm_markers: Optional[List[Tuple[int, int, str]]] = None,
    ) -> None:
        """保存单视角图像调试结果。

        Args:
            image: 原始图像。
            detections: 2D 检测结果。
            uv: 投影体素像素坐标。
            det_ids_for_uv: 每个投影点对应的 det_id，可为 None。
            output_path: 图像保存路径。
            header_lines: 可选，在图像左上角叠加多行说明文字。
            point_radius: 投影点或锚点的绘制半径。
            bsm_markers: 可选 BSM GPS 投影点列表，每项为 `(u, v, label)`。

        Raises:
            ImportError: 未安装 OpenCV。
        """
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("ImageDebugger 需要安装 opencv-python。") from exc

        canvas = image.copy()
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox_xyxy.astype(np.int32).tolist()
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{detection.det_id}:{detection.class_name} {detection.score:.2f}"
            cv2.putText(
                canvas,
                label,
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        if uv.size > 0:
            uv_int = uv.astype(np.int32, copy=False)
            for index, (u_coord, v_coord) in enumerate(uv_int):
                color = (0, 0, 255)
                if det_ids_for_uv is not None and index < det_ids_for_uv.shape[0] and det_ids_for_uv[index] >= 0:
                    det_id = int(det_ids_for_uv[index])
                    color = (
                        int((37 * det_id) % 255),
                        int((67 * det_id) % 255),
                        int((97 * det_id) % 255),
                    )
                cv2.circle(canvas, (int(u_coord), int(v_coord)), int(point_radius), color, -1)

        if bsm_markers:
            for u_coord, v_coord, label in bsm_markers:
                cv2.drawMarker(
                    canvas,
                    (int(u_coord), int(v_coord)),
                    (255, 0, 255),
                    markerType=cv2.MARKER_STAR,
                    markerSize=14,
                    thickness=2,
                    line_type=cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    label,
                    (int(u_coord) + 8, max(0, int(v_coord) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

        if header_lines:
            y_text = 18
            for line in header_lines:
                cv2.putText(
                    canvas,
                    line,
                    (8, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                y_text += 22

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output), canvas)

