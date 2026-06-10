"""BEV 调试可视化器。"""

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from roadside_risk.domain.models import Object3D


class BEVDebugger:
    """在 BEV 平面绘制前景体素和聚合后的 3D 目标位置。"""

    def __init__(
        self,
        bev_xy_limits: Optional[Tuple[float, float, float, float]] = None,
        zone_polygons: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        """初始化 BEV 调试器。

        Args:
            bev_xy_limits: 固定显示范围 `(xmin, xmax, ymin, ymax)`；None 时按数据自动缩放。
            zone_polygons: 场景分区多边形，键为 zone 名称，值为 `[N, 2]` 顶点。
        """
        self.bev_xy_limits = bev_xy_limits
        self.zone_polygons = zone_polygons or {}

    WARNING_ZONE_COLORS = {
        1: ("red", "darkred"),
        2: ("orange", "darkorange"),
        3: ("gold", "goldenrod"),
    }

    @staticmethod
    def _is_unified_view(view_name: Optional[str]) -> bool:
        """判断是否为统一 BEV 视图（不按单视角过滤）。"""
        return view_name is None or view_name == "unified"

    @staticmethod
    def _matches_view(item_view_name: object, filter_view_name: Optional[str]) -> bool:
        """判断条目是否应绘制在当前视图下。"""
        if BEVDebugger._is_unified_view(filter_view_name):
            return True
        return str(item_view_name) == str(filter_view_name)

    @staticmethod
    def _frontier_det_ids(frontier_summaries: Optional[List[Dict[str, object]]]) -> Set[int]:
        """提取 frontier 对应的 det_id 集合。"""
        if not frontier_summaries:
            return set()
        return {int(item["det_id"]) for item in frontier_summaries}

    @staticmethod
    def _risk_det_ids(
        risk_results: Optional[List[Dict[str, object]]],
        view_name: Optional[str],
    ) -> Set[int]:
        """提取当前视图下应高亮的 risk det_id。"""
        if not risk_results:
            return set()
        return {
            int(item["det_id"])
            for item in risk_results
            if BEVDebugger._matches_view(item.get("view_name"), view_name)
        }

    def draw(
        self,
        foreground_voxels_xyz: np.ndarray,
        objects: List[Object3D],
        output_path: str,
        view_name: Optional[str] = None,
        warning_zones: Optional[List[Dict[str, object]]] = None,
        frontier_summaries: Optional[List[Dict[str, object]]] = None,
        risk_results: Optional[List[Dict[str, object]]] = None,
        foreground_voxel_count: Optional[int] = None,
        bsm_matches: Optional[Dict[str, Dict[str, object]]] = None,
    ) -> None:
        """保存 BEV 调试结果。

        Args:
            foreground_voxels_xyz: 前景体素中心。
            objects: 聚合后的 3D 目标。
            output_path: 图像保存路径。
            view_name: 当前视角名称；`unified` 或 `None` 时绘制全部
                `warning_zones` / `frontier_summaries` / `risk_results`。
            warning_zones: 矩形危险区列表，每项含 `polygon_xy`、`view_name` 等。
            frontier_summaries: 外圈行人摘要列表。
            risk_results: 车辆风险结果列表。
            foreground_voxel_count: 前景过滤后体素个数（用于标题展示）。
            bsm_matches: BSM GPS 匹配结果，用于叠加 GPS 点与匹配连线。

        Raises:
            ImportError: 未安装 matplotlib。
        """
        try:
            import matplotlib.pyplot as plt  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("BEVDebugger 需要安装 matplotlib。") from exc

        figure, axis = plt.subplots(figsize=self._figure_size())
        self._draw_reference_overlay(axis)
        self._draw_foreground_voxels(axis, foreground_voxels_xyz)

        risk_ids = self._risk_det_ids(risk_results, view_name)
        for object_3d in objects:
            if not self._matches_view(object_3d.view_name, view_name):
                continue
            self._draw_object_marker(
                axis,
                object_3d,
                is_risk=object_3d.det_id in risk_ids,
            )

        self._draw_warning_zones(axis, warning_zones, view_name)
        self._draw_frontier_markers(axis, frontier_summaries, view_name)
        self._draw_bsm_matches(axis, bsm_matches, objects)

        title = "BEV Debug"
        if view_name:
            title = f"BEV Debug — {view_name}"
        if foreground_voxel_count is not None:
            title = f"{title} | N_fg={foreground_voxel_count}"
        self._finalize_figure(
            figure,
            axis,
            title=title,
            output_path=output_path,
        )

    def draw_frontier_warning(
        self,
        foreground_voxels_xyz: np.ndarray,
        objects: List[Object3D],
        output_path: str,
        frontier_summaries: Optional[List[Dict[str, object]]] = None,
        warning_zones: Optional[List[Dict[str, object]]] = None,
        risk_results: Optional[List[Dict[str, object]]] = None,
        foreground_voxel_count: Optional[int] = None,
        bsm_matches: Optional[Dict[str, Dict[str, object]]] = None,
    ) -> None:
        """保存 frontier 提取与风险区专用 BEV 可视化。

        非 frontier 行人以灰色显示，frontier 行人以星标高亮，
        并叠加多级 warning zone 与 risk 车辆。

        Args:
            foreground_voxels_xyz: 前景体素中心。
            objects: 聚合后的 3D 目标。
            output_path: 图像保存路径。
            frontier_summaries: 外圈行人摘要列表。
            warning_zones: 矩形危险区列表。
            risk_results: 车辆风险结果列表。
            foreground_voxel_count: 前景过滤后体素个数（用于标题展示）。
            bsm_matches: BSM GPS 匹配结果，用于叠加 GPS 点与匹配连线。

        Raises:
            ImportError: 未安装 matplotlib。
        """
        try:
            import matplotlib.pyplot as plt  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("BEVDebugger 需要安装 matplotlib。") from exc

        figure, axis = plt.subplots(figsize=self._figure_size(base_width=10.0))
        self._draw_reference_overlay(axis)
        self._draw_foreground_voxels(
            axis,
            foreground_voxels_xyz,
            size=1,
            alpha=0.4,
        )

        frontier_ids = self._frontier_det_ids(frontier_summaries)
        risk_ids = self._risk_det_ids(risk_results, view_name="unified")

        for object_3d in objects:
            if object_3d.class_name == "person":
                is_frontier = object_3d.det_id in frontier_ids
                axis.scatter(
                    object_3d.xyz[0],
                    object_3d.xyz[1],
                    s=60 if is_frontier else 30,
                    c="coral" if is_frontier else "silver",
                    marker="o",
                    alpha=0.85,
                    label="person(frontier)" if is_frontier else "person(other)",
                )
                axis.text(
                    float(object_3d.xyz[0]),
                    float(object_3d.xyz[1]),
                    f"{object_3d.det_id}:p",
                    fontsize=7,
                    color="dimgray" if not is_frontier else "darkred",
                )
                continue

            is_risk = object_3d.det_id in risk_ids
            axis.scatter(
                object_3d.xyz[0],
                object_3d.xyz[1],
                s=80 if is_risk else 25,
                c="darkorange" if is_risk else "gray",
                marker="s",
                edgecolors="black" if is_risk else None,
                linewidths=1.5 if is_risk else 0,
                label="vehicle(risk)" if is_risk else "vehicle",
            )
            suffix = " RISK" if is_risk else ""
            axis.text(
                float(object_3d.xyz[0]),
                float(object_3d.xyz[1]),
                f"{object_3d.det_id}:{object_3d.class_name[:1]}{suffix}",
                fontsize=7,
            )

        self._draw_warning_zones(axis, warning_zones, view_name="unified")
        self._draw_frontier_markers(
            axis,
            frontier_summaries,
            view_name="unified",
            show_bin_indices=True,
        )
        self._draw_bsm_matches(axis, bsm_matches, objects)

        frontier_count = len(frontier_summaries or [])
        warning_count = len(warning_zones or [])
        risk_count = len(risk_ids)
        title = (
            f"BEV Frontier & Warning | frontier={frontier_count} "
            f"warning_zones={warning_count} risk_vehicles={risk_count}"
        )
        if foreground_voxel_count is not None:
            title = f"{title} | N_fg={foreground_voxel_count}"
        self._finalize_figure(
            figure,
            axis,
            title=title,
            output_path=output_path,
        )

    def _draw_foreground_voxels(
        self,
        axis: object,
        foreground_voxels_xyz: np.ndarray,
        size: float = 2,
        alpha: float = 1.0,
    ) -> None:
        """绘制前景体素散点。"""
        if foreground_voxels_xyz.size == 0:
            return
        axis.scatter(
            foreground_voxels_xyz[:, 0],
            foreground_voxels_xyz[:, 1],
            s=size,
            c="lightgray",
            alpha=alpha,
            label="foreground_voxels",
        )

    def _draw_object_marker(
        self,
        axis: object,
        object_3d: Object3D,
        is_risk: bool,
    ) -> None:
        """绘制单个 3D 目标。"""
        color = "darkorange" if is_risk else "red"
        size = 80 if is_risk else 30
        edge = "black" if is_risk else None
        axis.scatter(
            object_3d.xyz[0],
            object_3d.xyz[1],
            s=size,
            c=color,
            edgecolors=edge,
            linewidths=1.5 if is_risk else 0,
        )
        suffix = " RISK" if is_risk else ""
        axis.text(
            float(object_3d.xyz[0]),
            float(object_3d.xyz[1]),
            f"{object_3d.det_id}:{object_3d.class_name}{suffix}",
            fontsize=8,
        )

    def _draw_warning_zones(
        self,
        axis: object,
        warning_zones: Optional[List[Dict[str, object]]],
        view_name: Optional[str],
    ) -> None:
        """绘制多级 warning zone 多边形与锚点。"""
        if not warning_zones:
            return

        from matplotlib.patches import Polygon  # type: ignore[import-not-found]

        zones_this_view = [
            zone
            for zone in warning_zones
            if self._matches_view(zone.get("view_name"), view_name)
        ]
        zones_this_view.sort(
            key=lambda item: float(item.get("level_distance_m", item.get("h", 0.0))),
            reverse=True,
        )

        zones_drawn = False
        zone_labels_drawn: set = set()
        for zone in zones_this_view:
            polygon_xy = np.asarray(zone["polygon_xy"], dtype=np.float32)
            if polygon_xy.shape[0] < 3:
                continue
            level_index = int(zone.get("level_index", 1))
            level_distance = float(zone.get("level_distance_m", zone.get("h", 0.0)))
            facecolor, edgecolor = self.WARNING_ZONE_COLORS.get(
                level_index,
                ("lightsalmon", "orangered"),
            )
            patch = Polygon(
                polygon_xy,
                closed=True,
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=2.0,
                alpha=0.18,
                label=(
                    f"warning_zone_{int(level_distance)}m"
                    if int(level_distance) not in zone_labels_drawn
                    else "_nolegend_"
                ),
            )
            axis.add_patch(patch)
            zone_labels_drawn.add(int(level_distance))
            anchor = np.asarray(zone["anchor_xy"], dtype=np.float32)
            axis.scatter(
                float(anchor[0]),
                float(anchor[1]),
                s=40,
                c=edgecolor,
                marker="s",
                zorder=5,
                label="zone_anchor" if not zones_drawn else "_nolegend_",
            )
            zones_drawn = True

    def _draw_frontier_markers(
        self,
        axis: object,
        frontier_summaries: Optional[List[Dict[str, object]]],
        view_name: Optional[str],
        show_bin_indices: bool = False,
    ) -> None:
        """绘制 frontier 行人星标。"""
        if not frontier_summaries:
            return

        frontier_drawn = False
        for summary in frontier_summaries:
            if not self._matches_view(summary.get("view_name"), view_name):
                continue
            xyz = summary.get("xyz", [0.0, 0.0, 0.0])
            axis.scatter(
                float(xyz[0]),
                float(xyz[1]),
                s=120,
                c="deepskyblue",
                marker="*",
                zorder=6,
                edgecolors="navy",
                linewidths=0.8,
                label="frontier_person" if not frontier_drawn else "_nolegend_",
            )
            if show_bin_indices:
                lon_bin = int(summary.get("bin_index", 0))
                lat_bin = int(summary.get("lateral_bin_index", 0))
                label = f" F{summary.get('det_id', '')}\n({lon_bin},{lat_bin})"
            else:
                label = f" F{summary.get('det_id', '')}"
            axis.text(
                float(xyz[0]),
                float(xyz[1]),
                label,
                fontsize=9,
                color="navy",
                ha="left" if show_bin_indices else "center",
                va="bottom" if show_bin_indices else "center",
            )
            frontier_drawn = True

    def _draw_bsm_matches(
        self,
        axis: object,
        bsm_matches: Optional[Dict[str, Dict[str, object]]],
        objects: List[Object3D],
    ) -> None:
        """绘制 BSM GPS 投影点及与感知车辆的匹配连线。"""
        if not bsm_matches:
            return

        object_by_det_id = {object_3d.det_id: object_3d for object_3d in objects}
        marker_drawn = False
        for vehicle_id, match in bsm_matches.items():
            bsm_bev_xyz = match.get("bsm_bev_xyz")
            if not isinstance(bsm_bev_xyz, list) or len(bsm_bev_xyz) < 2:
                continue

            bx = float(bsm_bev_xyz[0])
            by = float(bsm_bev_xyz[1])
            axis.scatter(
                bx,
                by,
                s=140,
                c="magenta",
                marker="*",
                zorder=8,
                edgecolors="black",
                linewidths=0.8,
                label="bsm_gps" if not marker_drawn else "_nolegend_",
            )
            marker_drawn = True

            matched_det_id = match.get("matched_det_id")
            match_distance_m = match.get("match_distance_m")
            label = f"BSM:{vehicle_id}"
            if match_distance_m is not None:
                label += f" d={float(match_distance_m):.1f}m"

            matched_object = None
            if matched_det_id is not None:
                matched_object = object_by_det_id.get(int(matched_det_id))
            if matched_object is not None:
                ox = float(matched_object.xyz[0])
                oy = float(matched_object.xyz[1])
                axis.plot([bx, ox], [by, oy], "m--", linewidth=1.5, alpha=0.85, zorder=7)
                label += f" ->{matched_object.det_id}"

            axis.text(
                bx,
                by,
                label,
                fontsize=8,
                color="magenta",
                ha="left",
                va="bottom",
            )

    def _figure_size(self, base_width: float = 8.0) -> Tuple[float, float]:
        """按 ROI 纵横比生成画布尺寸，避免固定范围被拉伸。"""
        if self.bev_xy_limits is None:
            return (base_width, base_width)
        xmin, xmax, ymin, ymax = self.bev_xy_limits
        x_span = max(float(xmax - xmin), 1e-3)
        y_span = max(float(ymax - ymin), 1e-3)
        height = max(base_width, base_width * y_span / x_span)
        return (base_width, height)

    def _draw_reference_overlay(self, axis: object) -> None:
        """绘制原点、ROI 边框和场景分区，便于理解统一 BEV 坐标。"""
        from matplotlib.patches import Polygon, Rectangle  # type: ignore[import-not-found]

        if self.bev_xy_limits is not None:
            xmin, xmax, ymin, ymax = self.bev_xy_limits
            axis.add_patch(
                Rectangle(
                    (xmin, ymin),
                    xmax - xmin,
                    ymax - ymin,
                    fill=False,
                    edgecolor="dimgray",
                    linewidth=1.2,
                    linestyle="--",
                    label="roi",
                )
            )

        for zone_name, polygon_xy in self.zone_polygons.items():
            if polygon_xy.shape[0] < 3:
                continue
            axis.add_patch(
                Polygon(
                    polygon_xy,
                    closed=True,
                    fill=False,
                    edgecolor="teal",
                    linewidth=1.0,
                    linestyle="-.",
                    alpha=0.8,
                    label=f"zone:{zone_name}",
                )
            )

        axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.35)
        axis.axvline(0.0, color="black", linewidth=0.8, alpha=0.35)
        axis.scatter(
            [0.0],
            [0.0],
            s=80,
            c="black",
            marker="+",
            linewidths=2.0,
            zorder=8,
            label="origin",
        )
        axis.text(
            0.4,
            0.4,
            "O\nview1 flat\nFy=0,Fz=0",
            fontsize=8,
            color="black",
            ha="left",
            va="bottom",
            zorder=8,
        )

    def _finalize_figure(
        self,
        figure: object,
        axis: object,
        title: str,
        output_path: str,
    ) -> None:
        """设置坐标轴、图例并保存图像。"""
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]

        axis.set_xlabel("x = lateral Fy (m)")
        axis.set_ylabel("y = forward Fz (m)")
        axis.set_title(title)
        axis.grid(True, alpha=0.35)
        if self.bev_xy_limits is not None:
            xmin, xmax, ymin, ymax = self.bev_xy_limits
            axis.set_xlim(xmin, xmax)
            axis.set_ylim(ymin, ymax)
            axis.set_aspect("equal", adjustable="box")
        else:
            axis.axis("equal")
        handles, labels = axis.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        if unique:
            axis.legend(unique.values(), unique.keys(), loc="upper right", fontsize=8)

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.tight_layout()
        figure.savefig(output, dpi=150)
        plt.close(figure)
