# plan.md — Camera + LiDAR ID-Map Fusion Pipeline  
## Online Device Mode + Offline Dataset Mode

## 0. Important Definition

In this project, **online** and **offline** mean two different data input modes.

### Online mode

Online mode means the system runs on the real roadside device.

It reads live data from real sensors or SDK interfaces, such as:

- camera stream by `cv2.VideoCapture` or device SDK
- LiDAR stream by device SDK
- real-time frame loop
- output warning signals for live control

### Offline mode

Offline mode means the system runs on prepared datasets for testing and debugging, such as:

- DAIR-V2X
- AirV2X
- custom recorded folders
- saved image / point cloud / calibration files

Offline mode is **not** static map building.  
Offline mode is **dataset replay / dataset testing**.

Do not confuse offline mode with background-map construction.

Static background map construction can be a separate utility later, but it is not what “offline mode” means here.

---

# 1. Project Goal

Build a new Python project under:

```bash
/mnt/home/suyi/Code
```

The project implements a fixed-roadside low-latency risk-control pipeline.

The key design is:

```text
Camera detector gives 2D boxes
↓
Build image id_map from 2D boxes
↓
Foreground LiDAR voxels are projected into image
↓
Each projected voxel queries id_map[v, u]
↓
Voxel xyz are grouped by detection id
↓
Mean xyz becomes object 3D / BEV position
↓
Scene rules generate per-vehicle warning signal
```

This version uses:

```text
Camera + LiDAR only
```

Do not use Radar.

---

# 2. Final Pipeline

The same core algorithm is used in both online and offline modes.

```text
1. Read image and LiDAR frame
2. Run YOLOv8 or detector to obtain 2D detections
3. Build id_map from 2D boxes
4. Load / receive LiDAR xyz points
5. LiDAR downsampling / voxelization
6. LiDAR foreground/background separation using scene prior / static background
7. Project foreground voxel centers into image
8. Each projected voxel queries id_map[v, u]
9. Aggregate voxel xyz by detection id
10. Obtain each detection's 3D / BEV position
11. Assign object to BEV scene region
12. Extract outer/frontier pedestrians
13. Build warning zones
14. Check vehicle positions against warning zones
15. Output warning signal
```

Important:

- Do **not** use bbox bottom-point projection as the main localization method.
- Do **not** do box × voxel nested loops.
- Do **not** do per-box point search.
- Do **not** use Radar.
- Do **not** use dense fusion.
- Main localization is `id_map`-based projected LiDAR voxel aggregation.

---

# 3. Project Structure

Create this structure directly under `/mnt/home/suyi/Code`:

```text
Code/
  configs/
    sample_offline_dair.yaml
    sample_online_device.yaml

  roadside_risk/
    __init__.py
    main.py

    domain/
      __init__.py
      models.py

    sources/
      __init__.py
      base_source.py
      offline_dataset_source.py
      online_device_source.py

    datasets/
      __init__.py
      dair_v2x_dataset.py
      custom_folder_dataset.py

    io/
      __init__.py
      image_loader.py
      lidar_loader.py
      calib_loader.py

    detection/
      __init__.py
      yolo_detector.py
      mock_detector.py

    calibration/
      __init__.py
      projector.py

    lidar/
      __init__.py
      voxelizer.py
      foreground_separator.py

    fusion/
      __init__.py
      id_map_builder.py
      projected_voxel_aggregator.py

    scene/
      __init__.py
      zone_manager.py

    frontier/
      __init__.py
      pedestrian_frontier_extractor.py

    warning/
      __init__.py
      warning_zone_builder.py

    risk/
      __init__.py
      risk_evaluator.py

    output/
      __init__.py
      warning_sender.py
      json_writer.py

    visualization/
      __init__.py
      image_debugger.py
      bev_debugger.py

    utils/
      __init__.py
      config.py
      geometry.py
      logging.py
```

---

# 4. Core Runtime Abstraction

The most important design is to separate:

```text
data source
```

from

```text
perception / fusion / risk pipeline
```

The pipeline should not care whether frames come from a dataset or a real device.

Therefore create:

```text
sources/base_source.py
sources/offline_dataset_source.py
sources/online_device_source.py
```

---

## 4.1 `sources/base_source.py`

Define a common interface.

```python
class BaseFrameSource:
    def start(self) -> None:
        pass

    def read(self) -> "FrameInput | None":
        """
        Return one synchronized frame.
        Return None if no more frame is available.
        """
        raise NotImplementedError

    def stop(self) -> None:
        pass
```

---

## 4.2 `FrameInput`

Add to `domain/models.py`:

```python
@dataclass
class ViewInput:
    view_name: str
    image: np.ndarray
    lidar_xyz: np.ndarray
    calib: dict

@dataclass
class FrameInput:
    frame_id: str
    timestamp: float | None
    views: list[ViewInput]
```

This is the unified input for both online and offline mode.

---

# 5. Offline Dataset Mode

Offline dataset mode is used for DAIR-V2X / custom recorded data testing.

It reads files from disk and replays them frame by frame.

## 5.1 Offline Dataset Source

File:

```text
sources/offline_dataset_source.py
```

Class:

```python
class OfflineDatasetSource(BaseFrameSource):
    def __init__(self, config: dict):
        ...

    def start(self) -> None:
        ...

    def read(self) -> FrameInput | None:
        ...

    def stop(self) -> None:
        ...
```

Purpose:

- load frame list
- read images
- read LiDAR `.npy` / `.pcd` / `.bin` depending on dataset adapter
- read calibration
- return unified `FrameInput`

---

## 5.2 Dataset Adapters

Dataset-specific logic should be placed under:

```text
datasets/
```

### `datasets/dair_v2x_dataset.py`

Interface:

```python
class DAIRV2XDataset:
    def __init__(self, root: str, split: str | None = None):
        ...

    def __len__(self) -> int:
        ...

    def get_frame(self, index: int) -> FrameInput:
        ...
```

This adapter can later handle:

- DAIR-V2X image path
- DAIR-V2X point cloud path
- DAIR-V2X calibration path
- DAIR-V2X label path if needed for mock detector

First version can keep DAIR parsing simple and leave TODOs where exact file naming is not confirmed.

### `datasets/custom_folder_dataset.py`

Interface:

```python
class CustomFolderDataset:
    def __init__(self, root: str, views: list[dict]):
        ...

    def __len__(self) -> int:
        ...

    def get_frame(self, index: int) -> FrameInput:
        ...
```

This adapter supports folders like:

```text
root/
  frame/
    view1/
    view2/
  pointcloud/
    view1/
    view2/
  view1_calib.json
  view2_calib.json
```

---

# 6. Online Device Mode

Online mode reads live data from real device interfaces.

It is used for deployment on MEC / roadside device.

## 6.1 Online Device Source

File:

```text
sources/online_device_source.py
```

Class:

```python
class OnlineDeviceSource(BaseFrameSource):
    def __init__(self, config: dict):
        ...

    def start(self) -> None:
        ...

    def read(self) -> FrameInput | None:
        ...

    def stop(self) -> None:
        ...
```

Purpose:

- open camera stream by `cv2.VideoCapture` or SDK
- read LiDAR xyz from SDK callback or placeholder function
- read calibration from config / json
- synchronize image and LiDAR approximately
- return unified `FrameInput`

---

## 6.2 Online Camera Interface

First version can use OpenCV:

```python
cap = cv2.VideoCapture(camera_uri)
ret, image = cap.read()
```

Config example:

```yaml
online:
  views:
    - name: "view1"
      camera_uri: 0
      lidar_source: "sdk_placeholder_view1"
      calib_path: "calib/view1_calib.json"
    - name: "view2"
      camera_uri: 1
      lidar_source: "sdk_placeholder_view2"
      calib_path: "calib/view2_calib.json"
```

If the real SDK is unavailable, implement placeholder methods:

```python
def read_lidar_from_sdk(self, view_name: str) -> np.ndarray:
    raise NotImplementedError("LiDAR SDK is not connected yet.")
```

---

## 6.3 Online LiDAR Interface

For now, LiDAR online input is assumed to be:

```python
np.ndarray, shape [N, 3]
```

where columns are:

```text
x, y, z
```

The actual SDK can be connected later by replacing only:

```text
OnlineDeviceSource.read_lidar_from_sdk()
```

The downstream pipeline must not change.

---

# 7. Runtime Modes

`main.py` must support:

```bash
python -m roadside_risk.main --mode offline --config configs/sample_offline_dair.yaml
```

and:

```bash
python -m roadside_risk.main --mode online --config configs/sample_online_device.yaml
```

Optional visualization and output args:

```bash
python -m roadside_risk.main   --mode offline   --config configs/sample_offline_dair.yaml   --output-dir outputs/debug   --max-frames 100
```

```bash
python -m roadside_risk.main   --mode online   --config configs/sample_online_device.yaml   --output-dir outputs/live
```

---

# 8. Config Files

## 8.1 Offline Config Example

`configs/sample_offline_dair.yaml`

```yaml
runtime:
  mode: "offline"
  device: "cuda"
  output_dir: "outputs/debug"
  save_visualization: true
  max_frames: 100

source:
  type: "custom_folder"   # options: custom_folder, dair_v2x
  root: "/path/to/wuhanPOC-sample"
  split: null
  views:
    - name: "view1"
      image_dir: "frame/view1"
      lidar_dir: "pointcloud/view1"
      calib_path: "view1_calib.json"
    - name: "view2"
      image_dir: "frame/view2"
      lidar_dir: "pointcloud/view2"
      calib_path: "view2_calib.json"

detector:
  type: "yolov8"
  checkpoint: "/path/to/yolo.pt"
  conf_threshold: 0.25
  iou_threshold: 0.45
  coco_person_names: ["person"]
  coco_vehicle_names: ["car", "truck", "bus", "motorcycle", "bicycle"]

calibration:
  transform_direction: "camera_to_lidar"

lidar:
  voxel_size_xyz: [0.2, 0.2, 0.2]
  roi_xyz: [-50.0, 50.0, -10.0, 80.0, -3.0, 5.0]

foreground:
  mode: "static_background_diff"
  static_background_path: "/path/to/static_background.npy"
  background_distance_threshold: 0.25

fusion:
  id_map_fill_mode: "full_bbox"
  overlap_policy: "high_confidence_overwrites"
  aggregation: "mean"
  min_voxel_count:
    person: 1
    vehicle: 1
    default: 1

scene:
  config_path: null

risk:
  enabled: false
```

---

## 8.2 Online Config Example

`configs/sample_online_device.yaml`

```yaml
runtime:
  mode: "online"
  device: "cuda"
  output_dir: "outputs/live"
  save_visualization: true

source:
  type: "online_device"
  views:
    - name: "view1"
      camera_uri: 0
      lidar_source: "sdk_placeholder_view1"
      calib_path: "calib/view1_calib.json"
    - name: "view2"
      camera_uri: 1
      lidar_source: "sdk_placeholder_view2"
      calib_path: "calib/view2_calib.json"

detector:
  type: "yolov8"
  checkpoint: "/path/to/yolo.pt"
  conf_threshold: 0.25
  iou_threshold: 0.45
  coco_person_names: ["person"]
  coco_vehicle_names: ["car", "truck", "bus", "motorcycle", "bicycle"]

calibration:
  transform_direction: "camera_to_lidar"

lidar:
  voxel_size_xyz: [0.2, 0.2, 0.2]
  roi_xyz: [-50.0, 50.0, -10.0, 80.0, -3.0, 5.0]

foreground:
  mode: "static_background_diff"
  static_background_path: "/path/to/static_background.npy"
  background_distance_threshold: 0.25

fusion:
  id_map_fill_mode: "full_bbox"
  overlap_policy: "high_confidence_overwrites"
  aggregation: "mean"
  min_voxel_count:
    person: 1
    vehicle: 1
    default: 1

scene:
  config_path: null

risk:
  enabled: false
```

---

# 9. Core Data Classes

Create `roadside_risk/domain/models.py`.

```python
@dataclass
class Detection2D:
    det_id: int
    view_name: str
    class_name: str
    class_id: int
    score: float
    bbox_xyxy: np.ndarray
```

```python
@dataclass
class Object3D:
    det_id: int
    view_name: str
    class_name: str
    score: float
    xyz: np.ndarray
    voxel_count: int
    has_lidar_support: bool
    zone_name: str | None = None
```

```python
@dataclass
class ViewInput:
    view_name: str
    image: np.ndarray
    lidar_xyz: np.ndarray
    calib: dict
```

```python
@dataclass
class FrameInput:
    frame_id: str
    timestamp: float | None
    views: list[ViewInput]
```

```python
@dataclass
class FrameResult:
    frame_id: str
    objects_3d: list[Object3D]
    risk_results: list[dict]
```

---

# 10. Core Processing Modules

## 10.1 YOLO Detector

```python
class YOLODetector:
    def detect(self, image: np.ndarray, view_name: str) -> list[Detection2D]:
        ...
```

## 10.2 ID Map Builder

```python
class IDMapBuilder:
    def build(self, detections: list[Detection2D]) -> np.ndarray:
        ...
```

Rules:

- full bbox fill
- background value `-1`
- higher confidence overwrites lower confidence
- no bottom ROI in first version

## 10.3 Voxelizer

```python
class LidarVoxelizer:
    def voxelize(self, points_xyz: np.ndarray) -> np.ndarray:
        ...
```

## 10.4 Foreground Separator

```python
class ForegroundSeparator:
    def separate(self, voxel_centers_xyz: np.ndarray) -> np.ndarray:
        ...
```

Uses static background map.

## 10.5 Projector

```python
class Projector:
    def project_lidar_to_image(
        self,
        points_xyz: np.ndarray,
        image_shape: tuple[int, int]
    ) -> tuple[np.ndarray, np.ndarray]:
        ...
```

Assume calibration JSON is `camera_to_lidar`; invert it for projection.

## 10.6 Projected Voxel Aggregator

```python
class ProjectedVoxelAggregator:
    def aggregate(
        self,
        detections: list[Detection2D],
        id_map: np.ndarray,
        uv: np.ndarray,
        xyz: np.ndarray
    ) -> list[Object3D]:
        ...
```

Core logic:

```python
u = uv[:, 0]
v = uv[:, 1]
det_ids = id_map[v, u]
valid = det_ids >= 0

valid_ids = det_ids[valid]
valid_xyz = xyz[valid]

counts = np.bincount(valid_ids)
x_sum = np.bincount(valid_ids, weights=valid_xyz[:, 0])
y_sum = np.bincount(valid_ids, weights=valid_xyz[:, 1])
z_sum = np.bincount(valid_ids, weights=valid_xyz[:, 2])
```

Then create `Object3D` for detection IDs with enough voxel support.

---

# 11. Scene / Risk Placeholders

For the first version, these modules can be placeholders with stable interfaces:

```python
class ZoneManager:
    def assign_zone(self, objects: list[Object3D]) -> list[Object3D]:
        ...
```

```python
class PedestrianFrontierExtractor:
    def extract(self, objects: list[Object3D], zone_manager: ZoneManager) -> list[dict]:
        ...
```

```python
class WarningZoneBuilder:
    def build(self, frontier_summaries: list[dict]) -> list[dict]:
        ...
```

```python
class RiskEvaluator:
    def evaluate(self, objects: list[Object3D], warning_zones: list[dict]) -> list[dict]:
        ...
```

If no scene config is available:

```text
zone_name = "unknown"
frontier_summaries = []
warning_zones = []
risk_results = []
```

---

# 12. Output

For each frame, save JSON:

```json
{
  "frame_id": "000001",
  "views": {
    "view1": {
      "detections_2d": [],
      "objects_3d": []
    },
    "view2": {
      "detections_2d": [],
      "objects_3d": []
    }
  },
  "risk_results": []
}
```

Also save visualization:

- image with detection boxes and projected foreground voxels
- BEV image with foreground voxels and aggregated 3D object points

---

# 13. Performance Requirements

Allowed:

- loop over frames
- loop over views
- small loop over detections to fill id_map rectangles
- small loop over detections to create output Object3D

Not allowed:

- loop over detections and scan all voxels
- loop over voxels and scan all detections
- box × voxel matching
- per-target point cloud search
- Radar logic
- dense fusion

Core aggregation must use:

```python
det_ids = id_map[v, u]
np.bincount(...)
```

---

# 14. Development Order for Cursor

Implement in this order:

1. Project structure.
2. Dataclasses in `domain/models.py`.
3. Config loader.
4. `BaseFrameSource`.
5. `OfflineDatasetSource`.
6. `OnlineDeviceSource` with OpenCV camera reading and LiDAR SDK placeholder.
7. Image / LiDAR / calibration loaders.
8. YOLO detector and mock detector.
9. Voxelizer.
10. Foreground separator.
11. Projector.
12. IDMapBuilder.
13. ProjectedVoxelAggregator.
14. Visualization modules.
15. Scene / frontier / warning / risk placeholders.
16. `main.py` with `--mode offline` and `--mode online`.
17. Test offline mode with sample folders.
18. Test online mode with camera stream placeholder.

---

# 15. Most Important Reminder

The core method is:

```text
2D bbox → id_map
foreground LiDAR voxel → projection → id_map lookup
voxel xyz → group by detection id → mean xyz
```

Do not revert to:

```text
bbox bottom point → LUT / ground projection
```

Do not add Radar.
