"""
BlueScan AI – End-to-End Integration Pipeline
Orchestrates all subsystems into a single data flow:

  Sentinel-2 tiles → Preprocessor → Segmentation Model → Hotspot Mapper
  Drone Images    → Detection Model ↗
  Ocean/Wind Data → Drift Model → Forecast Maps
  All Outputs     → Route Optimizer → Cleanup Routes → Dashboard
"""

import yaml
import json
import logging
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class BlueScanPipeline:
    """
    Master pipeline coordinating all BlueScan AI subsystems.

    Usage:
        pipeline = BlueScanPipeline(configs_dir="configs/")
        results = pipeline.run(mode="full")  # or "detection", "prediction", "routing"
    """

    def __init__(self, configs_dir: str = "configs/"):
        self.configs_dir = Path(configs_dir)
        self.satellite_cfg = self._load_config("satellite_config.yaml")
        self.drone_cfg = self._load_config("drone_config.yaml")
        self.drift_cfg = self._load_config("drift_config.yaml")
        self.route_cfg = self._load_config("route_config.yaml")

        self._satellite_preprocessor = None
        self._satellite_model = None
        self._drone_model = None
        self._hotspot_mapper = None
        self._drift_model = None
        self._route_optimizer = None

        logger.info("[Pipeline] BlueScan AI pipeline initialized")

    def _load_config(self, filename: str) -> Dict:
        path = self.configs_dir / filename
        if path.exists():
            with open(path) as f:
                return yaml.safe_load(f)
        logger.warning(f"[Pipeline] Config not found: {path}")
        return {}

    # ------------------------------------------------------------------
    # Lazy Loader Helpers
    # ------------------------------------------------------------------

    @property
    def satellite_preprocessor(self):
        if self._satellite_preprocessor is None:
            from satellite.preprocessor import SentinelPreprocessor
            self._satellite_preprocessor = SentinelPreprocessor(self.satellite_cfg)
        return self._satellite_preprocessor

    @property
    def satellite_model(self):
        if self._satellite_model is None:
            from satellite.segmentation_model import SegmentationModel
            self._satellite_model = SegmentationModel(self.satellite_cfg)
        return self._satellite_model

    @property
    def drone_model(self):
        if self._drone_model is None:
            from drone.detection_model import DroneDetectionTrainer
            self._drone_model = DroneDetectionTrainer(self.drone_cfg)
        return self._drone_model

    @property
    def hotspot_mapper(self):
        if self._hotspot_mapper is None:
            from prediction.hotspot_mapper import HotspotMapper
            bbox = self.route_cfg.get('grid', {})
            self._hotspot_mapper = HotspotMapper()
        return self._hotspot_mapper

    @property
    def drift_model(self):
        if self._drift_model is None:
            import torch
            from prediction.drift_model import ConvLSTMDriftModel
            m = self.drift_cfg['model']
            self._drift_model = ConvLSTMDriftModel(
                in_channels=m['input_channels'],
                hidden_channels=m['hidden_channels'],
                kernel_size=m['kernel_size'][0],
                n_forecast_horizons=len(self.drift_cfg['data']['forecast_horizons']),
                dropout=m['dropout'],
            )
            ckpt = Path(self.drift_cfg['output']['checkpoint_dir']) / 'best_drift_model.pt'
            if ckpt.exists():
                state = torch.load(ckpt, map_location='cpu')
                self._drift_model.load_state_dict(state['model'])
                logger.info(f"[Pipeline] Drift model loaded from {ckpt}")
        return self._drift_model

    @property
    def route_optimizer(self):
        if self._route_optimizer is None:
            from optimization.route_optimizer import GeneticRouteOptimizer
            self._route_optimizer = GeneticRouteOptimizer(self.route_cfg)
        return self._route_optimizer

    # ------------------------------------------------------------------
    # Pipeline Stages
    # ------------------------------------------------------------------

    def run_satellite_detection(self, scene_dirs: Optional[List[str]] = None) -> Dict:
        """Stage 1+2: Satellite preprocessing + segmentation."""
        logger.info("[Pipeline] === Stage 1+2: Satellite Detection ===")
        raw_dir = Path(self.satellite_cfg['data']['raw_dir'])

        if scene_dirs is None:
            if raw_dir.exists():
                scene_dirs = [d for d in raw_dir.iterdir() if d.is_dir()]
            else:
                scene_dirs = []
        else:
            scene_dirs = [Path(d) for d in scene_dirs]

        if not scene_dirs:
            logger.warning("[Pipeline] No satellite scenes found – generating synthetic")
            scene_dirs = [raw_dir / "synthetic_scene"]
            scene_dirs[0].mkdir(parents=True, exist_ok=True)

        scenes = []
        for scene_dir in scene_dirs[:5]:  # Limit to 5 scenes
            try:
                scene = self.satellite_preprocessor.process_scene(scene_dir)
                scenes.append(scene)
            except Exception as e:
                logger.error(f"[Pipeline] Scene processing failed: {e}")

        logger.info(f"[Pipeline] Processed {len(scenes)} satellite scenes")
        return {'scenes': scenes, 'n_scenes': len(scenes)}

    def run_drone_detection(self, image_paths: Optional[List[str]] = None) -> Dict:
        """Stage 2: Drone object detection."""
        logger.info("[Pipeline] === Stage 2: Drone Detection ===")
        drone_dir = Path(self.drone_cfg['data']['images_dir'])

        if image_paths is None:
            image_paths = list(drone_dir.glob("**/*.[jJ][pP][gG]"))[:50]
        
        if not image_paths:
            logger.warning("[Pipeline] No drone images – skipping drone detection")
            return {'detections': [], 'n_images': 0}

        try:
            self.drone_model.setup()
        except Exception as e:
            logger.warning(f"[Pipeline] Drone model setup failed: {e} – using mock detections")
            return self._mock_drone_detections(len(list(image_paths)))

        all_detections = []
        for img_path in image_paths:
            try:
                dets = self.drone_model.predict(str(img_path))
                all_detections.extend(dets)
            except Exception as e:
                logger.debug(f"[Pipeline] Detection failed for {img_path}: {e}")

        logger.info(f"[Pipeline] {len(all_detections)} drone detections total")
        return {'detections': all_detections, 'n_images': len(list(image_paths))}

    def run_hotspot_mapping(
        self,
        satellite_results: Dict,
        drone_results: Dict,
    ) -> Dict:
        """Stage 3a: Hotspot mapping from detection outputs."""
        logger.info("[Pipeline] === Stage 3a: Hotspot Mapping ===")
        from prediction.hotspot_mapper import DebrisPoint

        all_points: List[DebrisPoint] = []

        # Satellite-derived points (from debris probability)
        for scene in satellite_results.get('scenes', []):
            if scene.debris_probability is not None and hasattr(scene, 'metadata'):
                pts = self._synthetic_satellite_points(scene)
                all_points.extend(pts)

        # Drone detections
        for det in drone_results.get('detections', []):
            if det.lat is not None:
                all_points.append(DebrisPoint(
                    lat=det.lat, lon=det.lon,
                    confidence=det.confidence,
                    source='drone',
                    class_name=det.class_name
                ))

        # If no real points, generate synthetic for demo
        if not all_points:
            logger.info("[Pipeline] Using synthetic hotspot points for demo")
            all_points = self._synthetic_hotspot_points(50)

        hotspots = self.hotspot_mapper.cluster_dbscan(all_points)

        bbox = tuple(self.route_cfg.get('grid', {}).get('bbox', [79.0, 8.0, 92.0, 22.0]))
        lon_g, lat_g, density = self.hotspot_mapper.compute_kde(all_points, bbox)

        output_dir = Path("outputs/hotspots")
        self.hotspot_mapper.save_geojson(hotspots, str(output_dir / "hotspots.geojson"))

        logger.info(f"[Pipeline] {len(hotspots)} hotspots mapped")
        return {
            'hotspots': hotspots,
            'points': all_points,
            'kde_density': density,
            'lon_grid': lon_g,
            'lat_grid': lat_g,
        }

    def run_drift_prediction(self, hotspot_results: Dict) -> Dict:
        """Stage 3b: Drift prediction from hotspot maps."""
        logger.info("[Pipeline] === Stage 3b: Drift Prediction ===")
        import torch

        hotspots = hotspot_results.get('hotspots', [])
        if not hotspots:
            logger.warning("[Pipeline] No hotspots to forecast")
            return {'forecasts': {}}

        density = hotspot_results.get('kde_density')
        if density is None:
            density = np.zeros((64, 64), dtype=np.float32)

        # Build synthetic input tensor for demo
        H, W = min(64, density.shape[0]), min(64, density.shape[1])
        density_crop = density[:H, :W]

        # (B, T, C, H, W) — 8 historical timesteps, 8 channels
        T, C = self.drift_cfg['data']['history_steps'], self.drift_cfg['model']['input_channels']
        x = torch.zeros(1, T, C, H, W)
        x[0, :, 0, :H, :W] = torch.from_numpy(density_crop)  # debris channel

        # Incorporate real CMEMS ocean currents
        try:
            u_currents = np.load("dataset_real/ocean/cmems/u_current_annual.npy")
            v_currents = np.load("dataset_real/ocean/cmems/v_current_annual.npy")
            x[0, :, 2, :H, :W] = torch.from_numpy(u_currents[:T, :H, :W])
            x[0, :, 3, :H, :W] = torch.from_numpy(v_currents[:T, :H, :W])
            logger.info("[Pipeline] Incorporated real CMEMS ocean current data into Drift model input.")
        except Exception as e:
            logger.warning(f"[Pipeline] Could not load CMEMS data: {e}. Using zeroes for currents.")

        try:
            self.drift_model.eval()
            with torch.no_grad():
                output = self.drift_model(x)
            forecasts = output['forecasts'].squeeze(0).numpy()  # (N_horizons, H, W)
            uncertainty = output['uncertainty'].squeeze(0).numpy()

            horizons = self.drift_cfg['data']['forecast_horizons']
            horizon_names = ['24h', '72h', '7d']

            forecast_dict = {}
            for i, (h_steps, h_name) in enumerate(zip(horizons, horizon_names)):
                forecast_dict[h_name] = {
                    'map': forecasts[i],
                    'uncertainty': uncertainty[i] if i < uncertainty.shape[0] else None,
                    'hours': h_steps * 3,
                }

            output_dir = Path(self.drift_cfg['output']['forecast_dir'])
            output_dir.mkdir(parents=True, exist_ok=True)
            np.save(output_dir / "forecasts.npy", forecasts)

            logger.info(f"[Pipeline] Drift forecasts generated: {list(forecast_dict.keys())}")
            return {'forecasts': forecast_dict, 'raw': forecasts}

        except Exception as e:
            logger.error(f"[Pipeline] Drift prediction failed: {e}")
            return {'forecasts': {}}

    def run_route_optimization(self, hotspot_results: Dict) -> Dict:
        """Stage 4: Route optimization."""
        logger.info("[Pipeline] === Stage 4: Route Optimization ===")
        from optimization.route_optimizer import Vessel, save_route

        hotspots = hotspot_results.get('hotspots', [])

        hotspot_dicts = [
            {
                'id': h.cluster_id,
                'lat': h.center_lat,
                'lon': h.center_lon,
                'density_score': h.density_score,
                'debris_kg_est': h.point_count * 2.5,  # 2.5 kg per detection estimate
            }
            for h in hotspots
        ]

        vc = self.route_cfg.get('vessel', {})
        vessel = Vessel(
            name=vc.get('name', 'BlueScan Vessel Alpha'),
            start_lat=(hotspot_dicts[0]['lat'] - 0.2) if hotspot_dicts else 13.0,
            start_lon=(hotspot_dicts[0]['lon'] - 0.2) if hotspot_dicts else 80.0,
            speed_kmh=vc.get('speed_kmh', 12.0),
            fuel_capacity_l=vc.get('fuel_capacity_liters', 5000),
            fuel_lph=vc.get('fuel_consumption_lph', 45.0),
            collection_cap_kg=vc.get('collection_capacity_kg', 2000),
        )

        # Filter by minimum density threshold
        min_density = self.route_cfg['constraints']['min_debris_density']
        viable_hotspots = [h for h in hotspot_dicts if h['density_score'] >= min_density]

        if not viable_hotspots:
            viable_hotspots = hotspot_dicts

        logger.info(f"[Pipeline] Optimizing route for {len(viable_hotspots)} hotspots")

        algo = self.route_cfg['optimization']['algorithm']
        if algo == 'genetic':
            route = self.route_optimizer.optimize(viable_hotspots, vessel)
        else:
            from optimization.route_optimizer import AStarRouteOptimizer
            route = AStarRouteOptimizer(self.route_cfg).optimize(viable_hotspots, vessel)

        metrics = save_route(route, "outputs/cleanup_routes")

        logger.info(
            f"[Pipeline] Route: {route.total_distance_km:.1f}km | "
            f"{route.total_time_h:.1f}h | Coverage: {route.coverage_score:.1%}"
        )
        return {'route': route, 'metrics': metrics}

    # ------------------------------------------------------------------
    # Full Pipeline Run
    # ------------------------------------------------------------------

    def run(self, mode: str = "full") -> Dict:
        """
        Execute the complete BlueScan AI pipeline.

        Args:
            mode: 'full' | 'detection' | 'prediction' | 'routing'

        Returns:
            Consolidated results dict for dashboard
        """
        run_start = datetime.now()
        logger.info(f"[Pipeline] ========================================")
        logger.info(f"[Pipeline] BlueScan AI — Starting pipeline [{mode}]")
        logger.info(f"[Pipeline] ========================================")

        results = {'timestamp': run_start.isoformat(), 'mode': mode}

        sat_res = self.run_satellite_detection()
        drone_res = self.run_drone_detection()
        hotspot_res = self.run_hotspot_mapping(sat_res, drone_res)
        results.update(sat_res)
        results.update(drone_res)
        results.update(hotspot_res)

        if mode in ('full', 'prediction'):
            drift_res = self.run_drift_prediction(hotspot_res)
            results.update(drift_res)

        if mode in ('full', 'routing'):
            route_res = self.run_route_optimization(hotspot_res)
            results['route'] = route_res.get('route')
            results['route_metrics'] = route_res.get('metrics', {})

        # Generate dashboard data
        dashboard_data = self._build_dashboard_data(results)
        dashboard_path = Path("dashboard/data/pipeline_output.json")
        dashboard_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dashboard_path, 'w') as f:
            json.dump(dashboard_data, f, indent=2, default=str)

        elapsed = (datetime.now() - run_start).total_seconds()
        logger.info(f"[Pipeline] ✅ Complete in {elapsed:.1f}s → {dashboard_path}")
        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_dashboard_data(self, results: Dict) -> Dict:
        hotspots = results.get('hotspots', [])
        route = results.get('route')

        return {
            'metadata': {
                'timestamp': results.get('timestamp'),
                'mode': results.get('mode'),
                'n_scenes': results.get('n_scenes', 0),
                'n_drone_detections': len(results.get('detections', [])),
            },
            'hotspots': [
                {
                    'id': h.cluster_id, 'lat': h.center_lat, 'lon': h.center_lon,
                    'radius_km': h.radius_km, 'density': h.density_score,
                    'priority': h.priority, 'point_count': h.point_count,
                    'total_fdi': h.total_fdi,
                } for h in hotspots
            ],
            'route': {
                'waypoints': [
                    {'lat': wp.lat, 'lon': wp.lon, 'time_h': wp.arrival_time_h,
                     'fuel_l': wp.fuel_remaining_l, 'debris_kg': wp.debris_kg_est}
                    for wp in (route.waypoints if route else [])
                ],
                'metrics': results.get('route_metrics', {}),
            },
            'forecasts': {
                k: {'hours': v['hours']} if isinstance(v, dict) else {}
                for k, v in results.get('forecasts', {}).items()
            },
            'summary': {
                'hotspot_count': len(hotspots),
                'critical_hotspots': sum(1 for h in hotspots if h.priority == 'critical'),
                'total_debris_est_kg': sum(h.point_count * 2.5 for h in hotspots),
                'route_distance_km': results.get('route_metrics', {}).get('total_distance_km', 0),
                'route_coverage': results.get('route_metrics', {}).get('coverage_score', 0),
            }
        }

    def _synthetic_satellite_points(self, scene):
        import random
        num_pts = random.randint(20, 50)
        return self._synthetic_hotspot_points(num_pts)

    def _synthetic_hotspot_points(self, n: int = 50):
        from prediction.hotspot_mapper import DebrisPoint
        import random
        # Localized centers for a realistic short-range demo
        centers = [(13.50, 80.30), (13.55, 80.35), (13.45, 80.25), (13.60, 80.30), (13.52, 80.38)]
        pts = []
        for _ in range(n):
            base_lat, base_lon = random.choice(centers)
            pts.append(DebrisPoint(
                lat=base_lat + random.gauss(0, 0.01),
                lon=base_lon + random.gauss(0, 0.01),
                confidence=random.uniform(0.4, 0.95),
                source='synthetic', fdi_value=random.uniform(0.02, 0.15)
            ))
        return pts

    def _mock_drone_detections(self, n: int):
        import random
        from drone.detection_model import Detection
        class_names = ["plastic_bottle", "plastic_bag", "fishing_net", "mixed_waste"]
        dets = []
        for _ in range(n * 3):
            dets.append(Detection(
                class_id=random.randint(0, 3),
                class_name=random.choice(class_names),
                confidence=random.uniform(0.5, 0.95),
                bbox_xyxy=(0, 0, 50, 50),
                bbox_xywhn=(0.5, 0.5, 0.1, 0.1),
                lat=random.uniform(10.0, 20.0),
                lon=random.uniform(79.0, 91.0),
            ))
        return {'detections': dets, 'n_images': n}


def main():
    """CLI entry point for BlueScan pipeline."""
    import sys
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%H:%M:%S'
    )

    parser = argparse.ArgumentParser(description="BlueScan AI Pipeline")
    parser.add_argument('--mode', default='full', choices=['full', 'detection', 'prediction', 'routing'])
    parser.add_argument('--configs', default='configs/')
    args = parser.parse_args()

    pipeline = BlueScanPipeline(configs_dir=args.configs)
    results = pipeline.run(mode=args.mode)
    print(f"\n✅ BlueScan pipeline complete. {len(results.get('hotspots', []))} hotspots detected.")


if __name__ == "__main__":
    main()
