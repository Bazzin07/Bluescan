# BlueScan AI — UML Diagrams

> Generated from source code analysis of `src/`, `dashboard/`, and `configs/`

---

## 1. Use Case Diagram

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontSize': '14px'}}}%%
flowchart TD
    subgraph Actors
        OP["👤 Operator\n(Cleanup Crew)"]
        DS["🔬 Data Scientist"]
        SA["⚙️ System Admin"]
        SAT["🛰️ Sentinel-2\nSatellite"]
        DRONE["🚁 Drone UAV"]
        OCN["🌊 CMEMS / NOAA\n(Ocean Data)"]
    end

    subgraph BlueScanSystem["🌊 BlueScan AI System"]

        subgraph Phase1["📡 Phase 1 — Perception"]
            UC1["Download Sentinel-2 Tiles"]
            UC2["Preprocess Satellite Bands\n(cloud mask · normalize · FDI)"]
            UC3["Ingest Drone UAV Images"]
            UC4["Ingest Ocean Current & Wind Data"]
        end

        subgraph Phase2["🔍 Phase 2 — Understanding"]
            UC5["Run Satellite Segmentation\n(DeepLabV3+ / U-Net)"]
            UC6["Run Drone Object Detection\n(YOLOv8)"]
            UC7["Compute Floating Debris Index"]
            UC8["Georeference Detections\n(pixel → lat/lon)"]
        end

        subgraph Phase3["📊 Phase 3 — Prediction"]
            UC9["Cluster Debris Hotspots\n(DBSCAN + Haversine)"]
            UC10["Generate KDE Density Map"]
            UC11["Run Drift Prediction\n(ConvLSTM 24h/72h/7d)"]
            UC12["Build Accumulation Maps\n(temporal decay)"]
            UC13["Export Hotspot GeoJSON"]
        end

        subgraph Phase4["🚢 Phase 4 — Action"]
            UC14["Optimize Cleanup Route\n(Genetic Algorithm)"]
            UC15["Fallback Quick Route\n(A* Greedy)"]
            UC16["Export Route GeoJSON"]
            UC17["Update Operational Dashboard"]
        end

        subgraph Training["🏋️ Model Training"]
            UC18["Train Satellite Segmentation Model"]
            UC19["Train YOLOv8 Drone Detector"]
            UC20["Train ConvLSTM Drift Model"]
            UC21["Export Models to ONNX"]
        end

    end

    SAT -->|"Tile imagery"| UC1
    DRONE -->|"UAV frames"| UC3
    OCN -->|"u/v fields"| UC4

    SA --> UC1
    SA --> UC18
    SA --> UC19
    SA --> UC20

    DS --> UC18
    DS --> UC19
    DS --> UC20
    DS --> UC21

    OP --> UC14
    OP --> UC15
    OP --> UC17

    UC1 --> UC2
    UC2 --> UC5
    UC2 --> UC7
    UC3 --> UC6
    UC4 --> UC11
    UC5 --> UC8
    UC6 --> UC8
    UC7 --> UC9
    UC8 --> UC9
    UC9 --> UC10
    UC9 --> UC11
    UC9 --> UC12
    UC9 --> UC13
    UC11 --> UC17
    UC13 --> UC14
    UC14 --> UC16
    UC14 --> UC17
    UC15 -.->|"fallback"| UC14
    UC16 --> UC17

    style BlueScanSystem fill:#0a1628,color:#e0f0ff,stroke:#1e5080
    style Phase1 fill:#0d2240,color:#7ecfff,stroke:#1e5080
    style Phase2 fill:#0d2240,color:#7ecfff,stroke:#1e5080
    style Phase3 fill:#0d2240,color:#7ecfff,stroke:#1e5080
    style Phase4 fill:#0d2240,color:#7ecfff,stroke:#1e5080
    style Training fill:#1a1a2e,color:#b0c4de,stroke:#334
    style Actors fill:#0f2030,color:#cce8ff,stroke:#1e5080
```

---

## 2. Class Diagram

```mermaid
classDiagram
    direction TB

    %% ── ORCHESTRATOR ────────────────────────────
    class BlueScanPipeline {
        +run(mode) Dict
        +run_satellite_detection()
        +run_drone_detection()
        +run_hotspot_mapping()
        +run_drift_prediction()
        +run_route_optimization()
    }

    %% ── PHASE 1 · PERCEPTION ────────────────────
    class SentinelPreprocessor {
        -int patch_size
        -List bands
        +process_scene(scene_dir) SatelliteScene
        +compute_fdi(scene) SatelliteScene
        +tile_into_patches(scene) List
    }

    class SatelliteScene {
        +str scene_id
        +Dict bands
        +ndarray fdi_map
        +ndarray debris_probability
    }

    %% ── PHASE 2 · UNDERSTANDING ─────────────────
    class SegmentationModel {
        <<DeepLabV3+ / U-Net>>
        +forward(x) Tensor
    }

    class DroneDetectionTrainer {
        <<YOLOv8>>
        +train(dataset_yaml)
        +predict(image_path) List~Detection~
        +evaluate(dataset_yaml) Dict
    }

    class Detection {
        +str class_name
        +float confidence
        +float lat
        +float lon
    }

    %% ── PHASE 3 · PREDICTION ────────────────────
    class HotspotMapper {
        -float eps_km
        -int min_samples
        +cluster_dbscan(points) List~DebrisHotspot~
        +compute_kde(points, bbox)
        +save_geojson(hotspots, path)
    }

    class DebrisHotspot {
        +float center_lat
        +float center_lon
        +float density_score
        +str priority
        +int point_count
    }

    class ConvLSTMDriftModel {
        <<ConvLSTM Encoder-Decoder>>
        +forward(x) Dict
    }

    class LagrangianTracker {
        <<Physics Fallback>>
        +simulate(lats, lons, forcing) List
    }

    %% ── PHASE 4 · ACTION ────────────────────────
    class GeneticRouteOptimizer {
        <<Genetic Algorithm>>
        +optimize(hotspots, vessel) RouteResult
    }

    class AStarRouteOptimizer {
        <<Greedy Heuristic>>
        +optimize(hotspots, vessel) RouteResult
    }

    class RouteResult {
        +float total_distance_km
        +float total_time_h
        +float coverage_score
        +float debris_collected_kg
        +List~RouteWaypoint~ waypoints
    }

    class Vessel {
        +float speed_kmh
        +float fuel_capacity_l
        +float collection_cap_kg
    }

    %% ── RELATIONSHIPS ───────────────────────────

    BlueScanPipeline *-- SentinelPreprocessor
    BlueScanPipeline *-- SegmentationModel
    BlueScanPipeline *-- DroneDetectionTrainer
    BlueScanPipeline *-- HotspotMapper
    BlueScanPipeline *-- ConvLSTMDriftModel
    BlueScanPipeline *-- GeneticRouteOptimizer

    SentinelPreprocessor ..> SatelliteScene : produces
    DroneDetectionTrainer ..> Detection : produces

    SatelliteScene ..> HotspotMapper : debris map
    Detection ..> HotspotMapper : lat/lon
    HotspotMapper ..> DebrisHotspot : clusters

    DebrisHotspot ..> GeneticRouteOptimizer : input
    DebrisHotspot ..> AStarRouteOptimizer : input
    GeneticRouteOptimizer ..> RouteResult : produces
    AStarRouteOptimizer ..> RouteResult : produces
    GeneticRouteOptimizer ..> Vessel : uses
    RouteResult *-- RouteWaypoint

    LagrangianTracker ..> ConvLSTMDriftModel : fallback
```

---

## 3. Key Relationships Summary

| Relationship | Type | Description |
|---|---|---|
| `BlueScanPipeline` → all components | **Composition** | Master orchestrator owns and lazily initialises all subsystem objects |
| `SentinelPreprocessor` → `SatelliteScene` | **Creates** | Each scene dir is fully processed into a structured dataclass |
| `DroneDetectionTrainer` → `Detection` | **Creates** | YOLOv8 inference returns typed `Detection` value objects |
| `HotspotMapper` → `DebrisHotspot` | **Creates** | DBSCAN clusters `DebrisPoint` list into prioritised hotspots |
| `DebrisHotspot` → `DebrisPoint` | **Aggregation** | Hotspot contains its constituent detection points |
| `ConvLSTMDriftModel` → `ConvLSTMCell` | **Composition** | Stacks 3 LSTM cells with BatchNorm |
| `GeneticRouteOptimizer` → `RouteResult` | **Creates** | GA evolves population and returns best permutation as route |
| `RouteResult` → `RouteWaypoint` | **Aggregation** | Route is an ordered sequence of georeferenced waypoints |
| `SatelliteScene.debris_probability` → `HotspotMapper` | **Data Flow** | FDI-thresholded mask converted to `DebrisPoint` cloud |
| `LagrangianTracker` ↔ `ConvLSTMDriftModel` | **Fallback** | Physics-based tracker used when learned model is unavailable |

---

*BlueScan AI — Built for a cleaner ocean 🌊*
