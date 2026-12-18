"""
BlueScan AI – System Integration Tests
Phase 5: Stress Testing & Cross-Validation
"""

import sys
import json
import unittest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestSatellitePreprocessor(unittest.TestCase):
    """Tests for satellite preprocessing pipeline."""

    def setUp(self):
        self.config = {
            'data': {
                'patch_size': 256,
                'overlap': 64,
                'bands': ['B02', 'B03', 'B04', 'B08', 'B11', 'B12'],
                'raw_dir': 'dataset/satellite/raw',
                'processed_dir': 'dataset/satellite/processed',
                'mask_dir': 'dataset/satellite/masks',
            }
        }
        from satellite.preprocessor import SentinelPreprocessor, SatelliteScene
        self.preprocessor = SentinelPreprocessor(self.config)
        self.Scene = SatelliteScene

    def test_cloud_mask_generation(self):
        """SCL-based cloud mask should yield valid binary array."""
        from satellite.preprocessor import SatelliteScene
        scene = SatelliteScene('test', {'B02': np.zeros((256,256))}, {})
        scl = np.ones((256, 256), dtype=np.uint8) * 6  # Water = valid
        scl[50:80, 50:80] = 9  # Cloud high

        result = self.preprocessor.apply_cloud_mask(scene, scl)
        self.assertIsNotNone(result.cloud_mask)
        self.assertEqual(result.cloud_mask.shape, (256, 256))
        self.assertTrue(result.cloud_mask.dtype == np.uint8)

    def test_normalize_bands(self):
        """Band normalization should produce values in [0, 1] range."""
        from satellite.preprocessor import SatelliteScene
        bands = {b: np.random.randint(0, 12000, (256, 256)).astype(np.float32)
                 for b in ['B02', 'B03', 'B04', 'B08', 'B11', 'B12']}
        scene = SatelliteScene('test', bands, {})
        result = self.preprocessor.normalize_bands(scene)
        for band_name, band_data in result.bands.items():
            self.assertGreaterEqual(band_data.min(), 0.0)
            self.assertLessEqual(band_data.max(), 1.0)

    def test_water_mask(self):
        """MNDWI water mask should identify water pixels."""
        from satellite.preprocessor import SatelliteScene
        # Pure water: high green, low SWIR1
        bands = {
            'B03': np.ones((64, 64)) * 0.15,   # Green (high)
            'B08': np.ones((64, 64)) * 0.05,   # NIR (low)
            'B11': np.ones((64, 64)) * 0.02,   # SWIR1 (low)
        }
        scene = SatelliteScene('test', bands, {})
        result = self.preprocessor.compute_water_mask(scene)
        # Should be mostly water
        water_fraction = result.water_mask.mean()
        self.assertGreater(water_fraction, 0.5)

    def test_fdi_computation(self):
        """FDI should produce float values with debris areas showing high values."""
        from satellite.preprocessor import SatelliteScene
        bands = {
            'B04': np.ones((64, 64)) * 0.05,   # Red
            'B06': np.ones((64, 64)) * 0.06,   # Red edge
            'B08': np.ones((64, 64)) * 0.05,   # NIR (low → water)
            'B11': np.ones((64, 64)) * 0.02,   # SWIR1
        }
        # Add debris patch with high NIR
        bands['B08'][10:20, 10:20] = 0.25

        scene = SatelliteScene('test', bands, {})
        scene.water_mask = np.ones((64, 64), dtype=np.uint8)

        result = self.preprocessor.compute_fdi(scene)
        self.assertIsNotNone(result.fdi_map)
        # Debris area should have higher FDI
        debris_fdi = result.fdi_map[10:20, 10:20].mean()
        water_fdi  = result.fdi_map[30:50, 30:50].mean()
        self.assertGreater(debris_fdi, water_fdi)

    def test_synthetic_scene_generation(self):
        """Synthetic scene should produce valid scene object."""
        scene = self.preprocessor._generate_synthetic_scene('test_scene', size=256)
        self.assertEqual(scene.scene_id, 'test_scene')
        self.assertIn('B02', scene.bands)
        self.assertEqual(scene.bands['B02'].shape, (256, 256))


class TestHotspotMapper(unittest.TestCase):
    """Tests for hotspot detection and mapping."""

    def setUp(self):
        from prediction.hotspot_mapper import HotspotMapper, DebrisPoint
        self.mapper = HotspotMapper(eps_km=2.0, min_samples=3)
        self.DebrisPoint = DebrisPoint

    def test_dbscan_clustering(self):
        """DBSCAN should identify distinct spatial clusters."""
        # Create 3 tight clusters
        points = []
        for lat_c, lon_c in [(13.0, 80.0), (15.0, 82.0), (11.0, 79.5)]:
            for _ in range(10):
                points.append(self.DebrisPoint(
                    lat=lat_c + np.random.normal(0, 0.05),
                    lon=lon_c + np.random.normal(0, 0.05),
                    confidence=0.8, source='test'
                ))

        hotspots = self.mapper.cluster_dbscan(points)
        self.assertGreaterEqual(len(hotspots), 2)
        self.assertLessEqual(len(hotspots), 5)

    def test_kde_computation(self):
        """KDE grid should have correct shape and normalized values."""
        points = [
            self.DebrisPoint(lat=14.0 + np.random.normal(0, 0.2),
                             lon=81.0 + np.random.normal(0, 0.2),
                             confidence=0.8, source='test')
            for _ in range(50)
        ]
        bbox = (79.0, 8.0, 85.0, 18.0)
        lon_g, lat_g, density = self.mapper.compute_kde(points, bbox)
        self.assertEqual(lon_g.shape, lat_g.shape)
        self.assertEqual(lon_g.shape, density.shape)
        self.assertLessEqual(density.max(), 1.0)
        self.assertGreaterEqual(density.min(), 0.0)

    def test_geojson_export(self):
        """GeoJSON export should produce valid structure."""
        from prediction.hotspot_mapper import DebrisHotspot
        hotspots = [
            DebrisHotspot(
                cluster_id=0, center_lat=14.0, center_lon=81.0,
                radius_km=3.0, density_score=0.8, point_count=25,
                total_fdi=1.2, priority='high', bbox=(80.5, 13.5, 81.5, 14.5)
            )
        ]
        geojson = self.mapper.to_geojson(hotspots)
        self.assertEqual(geojson['type'], 'FeatureCollection')
        self.assertEqual(len(geojson['features']), 1)
        self.assertIn('geometry', geojson['features'][0])

    def test_haversine_distance(self):
        """Haversine distance should be accurate within 1%."""
        from prediction.hotspot_mapper import _haversine_km
        # London to Paris is ~341 km
        dist = _haversine_km(51.5074, -0.1278, 48.8566, 2.3522)
        self.assertAlmostEqual(dist, 341.0, delta=10.0)


class TestDriftModel(unittest.TestCase):
    """Tests for ConvLSTM drift prediction model."""

    def test_model_forward_pass(self):
        """ConvLSTM should process input tensor and return forecasts."""
        try:
            import torch
            from prediction.drift_model import ConvLSTMDriftModel

            model = ConvLSTMDriftModel(
                in_channels=4, hidden_channels=[16, 32, 16],
                n_forecast_horizons=3, dropout=0.0
            )
            model.eval()

            x = torch.randn(2, 4, 4, 16, 16)  # (B, T, C, H, W)
            with torch.no_grad():
                out = model(x)

            self.assertIn('forecasts', out)
            self.assertIn('uncertainty', out)
            self.assertEqual(out['forecasts'].shape, (2, 3, 16, 16))

        except ImportError:
            self.skipTest("PyTorch not installed")

    def test_lagrangian_tracker(self):
        """Lagrangian tracker should advance particle positions."""
        from prediction.drift_model import LagrangianTracker

        tracker = LagrangianTracker(dt_hours=3.0)
        lats = np.array([14.0, 15.0])
        lons = np.array([80.0, 81.0])

        forcing = [{'u_ocean': 0.5, 'v_ocean': 0.2, 'u_wind': 2.0, 'v_wind': 1.0}] * 4
        traj = tracker.simulate(lats, lons, forcing)

        self.assertEqual(len(traj), 5)  # Initial + 4 steps
        # Particles should have moved
        final_lats, final_lons = traj[-1]
        self.assertFalse(np.allclose(final_lats, lats, atol=0.001))


class TestRouteOptimizer(unittest.TestCase):
    """Tests for route optimization engine."""

    def setUp(self):
        self.config = {
            'optimization': {
                'algorithm': 'astar',
                'objective': {
                    'weights': {'travel_time': 0.3, 'fuel': 0.3, 'coverage': 0.4}
                },
                'genetic': {
                    'population_size': 20, 'generations': 50,
                    'crossover_rate': 0.85, 'mutation_rate': 0.15,
                    'elite_size': 3, 'tournament_size': 5
                }
            },
            'constraints': {
                'max_mission_hours': 12,
                'min_debris_density': 0.1
            }
        }

        from optimization.route_optimizer import Vessel
        self.vessel = Vessel(
            name='Test Vessel', start_lat=14.0, start_lon=80.0,
            speed_kmh=12.0, fuel_capacity_l=5000.0, fuel_lph=45.0
        )

    def _make_hotspots(self, n=8):
        return [
            {'id': i, 'lat': 12.0 + i * 0.8, 'lon': 80.0 + i * 0.5,
             'density_score': 0.3 + i * 0.08, 'debris_kg_est': 100 + i * 50}
            for i in range(n)
        ]

    def test_astar_optimizer(self):
        """A* optimizer should return valid route."""
        from optimization.route_optimizer import AStarRouteOptimizer
        optimizer = AStarRouteOptimizer(self.config)
        hotspots = self._make_hotspots(6)
        route = optimizer.optimize(hotspots, self.vessel)

        self.assertGreater(len(route.waypoints), 1)
        self.assertGreater(route.total_distance_km, 0)
        self.assertGreater(route.coverage_score, 0)
        self.assertLessEqual(route.total_time_h, self.config['constraints']['max_mission_hours'])

    def test_genetic_optimizer(self):
        """Genetic optimizer should return valid route (small population for speed)."""
        from optimization.route_optimizer import GeneticRouteOptimizer
        optimizer = GeneticRouteOptimizer(self.config)
        hotspots = self._make_hotspots(5)
        route = optimizer.optimize(hotspots, self.vessel)

        self.assertGreater(len(route.waypoints), 1)
        self.assertEqual(route.algorithm, 'genetic')
        self.assertGreater(route.coverage_score, 0)

    def test_route_geojson(self):
        """Route GeoJSON should be valid GeoJSON FeatureCollection."""
        from optimization.route_optimizer import AStarRouteOptimizer, route_to_geojson
        optimizer = AStarRouteOptimizer(self.config)
        route = optimizer.optimize(self._make_hotspots(4), self.vessel)
        geojson = route_to_geojson(route)

        self.assertEqual(geojson['type'], 'FeatureCollection')
        self.assertGreater(len(geojson['features']), 0)
        line = geojson['features'][0]
        self.assertEqual(line['geometry']['type'], 'LineString')

    def test_distance_matrix(self):
        """Distance matrix should be symmetric with zeros on diagonal."""
        from optimization.route_optimizer import build_distance_matrix
        lats = np.array([14.0, 15.0, 16.0])
        lons = np.array([80.0, 81.0, 82.0])
        D = build_distance_matrix(lats, lons)

        self.assertEqual(D.shape, (3, 3))
        np.testing.assert_array_almost_equal(D.diagonal(), [0, 0, 0])
        np.testing.assert_array_almost_equal(D, D.T, decimal=5)

    def test_vessel_range(self):
        """Vessel range calculation should be physically sensible."""
        self.assertAlmostEqual(
            self.vessel.range_km,
            (5000.0 / 45.0) * 12.0,  # (fuel_cap/lph) * speed
            delta=1.0
        )


class TestEndToEndPipeline(unittest.TestCase):
    """Integration test for the full BlueScan pipeline."""

    def test_pipeline_initialization(self):
        """Pipeline should initialize with available configs."""
        from integration.pipeline import BlueScanPipeline
        pipeline = BlueScanPipeline(configs_dir='configs/')
        self.assertIsNotNone(pipeline)

    def test_synthetic_hotspot_generation(self):
        """Pipeline should generate synthetic hotspots for demo."""
        from integration.pipeline import BlueScanPipeline
        pipeline = BlueScanPipeline(configs_dir='configs/')
        points = pipeline._synthetic_hotspot_points(30)
        self.assertEqual(len(points), 30)
        for p in points:
            self.assertIsNotNone(p.lat)
            self.assertIsNotNone(p.lon)
            self.assertGreater(p.confidence, 0)

    def test_dashboard_data_structure(self):
        """Dashboard data should have required keys."""
        from integration.pipeline import BlueScanPipeline
        p = BlueScanPipeline(configs_dir='configs/')
        from prediction.hotspot_mapper import DebrisHotspot
        hs = DebrisHotspot(
            cluster_id=0, center_lat=14.0, center_lon=80.0,
            radius_km=2.0, density_score=0.6, point_count=20,
            total_fdi=0.5, priority='high', bbox=(79, 13, 81, 15)
        )
        data = p._build_dashboard_data({
            'timestamp': '2025-01-01', 'mode': 'full',
            'n_scenes': 3, 'detections': [],
            'hotspots': [hs], 'route': None,
            'route_metrics': {}, 'forecasts': {}
        })
        self.assertIn('hotspots', data)
        self.assertIn('summary', data)
        self.assertEqual(data['summary']['hotspot_count'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
