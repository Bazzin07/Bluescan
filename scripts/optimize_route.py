#!/usr/bin/env python3
"""
BlueScan AI – Route Optimization Script
Usage: python scripts/optimize_route.py --config configs/route_config.yaml
"""

import sys
import logging
import argparse
import yaml
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)-8s | %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Optimize cleanup vessel route")
    parser.add_argument('--config', default='configs/route_config.yaml')
    parser.add_argument('--hotspots', default='outputs/hotspots/hotspots.geojson',
                        help='Input hotspot GeoJSON')
    parser.add_argument('--algorithm', default=None, choices=['genetic', 'astar'])
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.algorithm:
        config['optimization']['algorithm'] = args.algorithm

    from optimization.route_optimizer import Vessel, GeneticRouteOptimizer, AStarRouteOptimizer, save_route

    vc = config['vessel']
    hotspot_path = Path(args.hotspots)

    if hotspot_path.exists():
        with open(hotspot_path) as f:
            geojson = json.load(f)
        hotspots = [
            {
                'id': f['properties']['cluster_id'],
                'lat': f['properties']['center_lat'],
                'lon': f['properties']['center_lon'],
                'density_score': f['properties']['density_score'],
                'debris_kg_est': f['properties']['point_count'] * 2.5,
            }
            for f in geojson['features']
        ]
    else:
        logger.warning(f"Hotspot file not found: {hotspot_path}. Using synthetic hotspots.")
        import random
        hotspots = [
            {'id': i, 'lat': random.uniform(10.0, 18.0), 'lon': random.uniform(80.0, 90.0),
             'density_score': random.uniform(0.3, 1.0), 'debris_kg_est': random.uniform(50, 500)}
            for i in range(15)
        ]

    if not hotspots:
        logger.error("No hotspots found. Run pipeline first.")
        sys.exit(1)

    start_hs = hotspots[0]
    vessel = Vessel(
        name=vc['name'],
        start_lat=start_hs['lat'],
        start_lon=start_hs['lon'],
        speed_kmh=vc['speed_kmh'],
        fuel_capacity_l=vc['fuel_capacity_liters'],
        fuel_lph=vc['fuel_consumption_lph'],
        collection_cap_kg=vc['collection_capacity_kg'],
    )

    algo = config['optimization']['algorithm']
    if algo == 'genetic':
        optimizer = GeneticRouteOptimizer(config)
    else:
        optimizer = AStarRouteOptimizer(config)

    logger.info(f"[Route] Running {algo} optimizer on {len(hotspots)} hotspots...")
    route = optimizer.optimize(hotspots, vessel)

    metrics = save_route(route, "outputs/cleanup_routes")

    print(f"\n{'='*50}")
    print(f"  BlueScan Route Optimization Results")
    print(f"{'='*50}")
    print(f"  Algorithm:       {route.algorithm}")
    print(f"  Waypoints:       {len(route.waypoints)}")
    print(f"  Distance:        {route.total_distance_km:.1f} km")
    print(f"  Duration:        {route.total_time_h:.1f} hours")
    print(f"  Fuel Used:       {route.fuel_used_l:.0f} L")
    print(f"  Debris Est.:     {route.debris_collected_kg:.0f} kg")
    print(f"  Coverage:        {route.coverage_score:.1%}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
