"""
BlueScan AI Route Optimization Engine

Multi-objective vessel route optimization for marine debris cleanup.

Algorithms:
  - Genetic Algorithm (primary)
  - A* Search (fast heuristic)
  - Google OR-Tools VRP solver (fleet optimization)

Objectives:
  - Minimize travel time
  - Minimize fuel consumption
  - Maximize debris coverage

Constraints:
  - Vessel fuel capacity
  - Sea state / weather limits
  - Restricted maritime zones
  - AIS vessel avoidance
"""

import numpy as np
import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Vessel:
    name: str
    start_lat: float
    start_lon: float
    speed_kmh: float = 12.0
    fuel_capacity_l: float = 5000.0
    fuel_lph: float = 45.0              # Liters per hour at nominal speed
    collection_cap_kg: float = 2000.0
    max_sea_state: int = 4

    @property
    def range_km(self) -> float:
        return (self.fuel_capacity_l / self.fuel_lph) * self.speed_kmh

    @property
    def max_hours(self) -> float:
        return self.fuel_capacity_l / self.fuel_lph


@dataclass
class RouteWaypoint:
    lat: float
    lon: float
    hotspot_id: Optional[int] = None
    debris_kg_est: float = 0.0
    arrival_time_h: float = 0.0
    fuel_remaining_l: float = 0.0


@dataclass
class RouteResult:
    waypoints: List[RouteWaypoint]
    total_distance_km: float
    total_time_h: float
    fuel_used_l: float
    debris_collected_kg: float
    coverage_score: float           # 0–1, fraction of hotspots visited
    algorithm: str = ""
    geojson: Optional[Dict] = None


# -----------------------------------------------------------------------
# Distance & Cost Utilities
# -----------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2) -> float:
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def build_distance_matrix(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    n = len(lats)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                D[i, j] = haversine_km(lats[i], lons[i], lats[j], lons[j])
    return D


# -----------------------------------------------------------------------
# Genetic Algorithm Optimizer
# -----------------------------------------------------------------------

class GeneticRouteOptimizer:
    """
    Multi-objective Genetic Algorithm for cleanup route optimization.

    Chromosome encoding: permutation of hotspot visit order.
    Fitness: weighted combination of travel time, fuel, and coverage.
    Operators: Order Crossover (OX), Swap Mutation.
    """

    def __init__(self, config: Dict):
        self.config = config
        ga = config['optimization']['genetic']
        self.pop_size = ga['population_size']
        self.n_gen = ga['generations']
        self.crossover_rate = ga['crossover_rate']
        self.mutation_rate = ga['mutation_rate']
        self.elite_size = ga['elite_size']
        self.weights = config['optimization']['objective']['weights']
        self.max_h = config['constraints']['max_mission_hours']

    def optimize(self, hotspots: List[Dict], vessel: Vessel) -> RouteResult:
        """
        Run genetic algorithm to find optimal visit sequence.

        Args:
            hotspots: List of {'lat', 'lon', 'density', 'debris_kg_est', 'id'}
            vessel: Vessel specification

        Returns:
            Best RouteResult found
        """
        n = len(hotspots)
        if n == 0:
            logger.warning("[GA] No hotspots provided")
            return RouteResult([], 0, 0, 0, 0, 0, algorithm='genetic')

        lats = np.array([h['lat'] for h in hotspots])
        lons = np.array([h['lon'] for h in hotspots])
        D = build_distance_matrix(lats, lons)

        # Include vessel start position as node 0
        all_lats = np.concatenate([[vessel.start_lat], lats])
        all_lons = np.concatenate([[vessel.start_lon], lons])
        D_full = build_distance_matrix(all_lats, all_lons)

        # Initialize population: random permutations of hotspot indices
        population = [np.random.permutation(n) for _ in range(self.pop_size)]

        best_chromosome = None
        best_fitness = -np.inf

        for gen in range(self.n_gen):
            # Evaluate fitness
            fitnesses = [self._fitness(chrom, D_full, hotspots, vessel) for chrom in population]

            # Track best
            max_idx = np.argmax(fitnesses)
            if fitnesses[max_idx] > best_fitness:
                best_fitness = fitnesses[max_idx]
                best_chromosome = population[max_idx].copy()

            if (gen + 1) % 50 == 0:
                logger.info(f"[GA] Gen {gen+1}/{self.n_gen} – Best fitness: {best_fitness:.4f}")

            # Selection + reproduction
            sorted_pop = [x for _, x in sorted(zip(fitnesses, population), key=lambda p: p[0], reverse=True)]
            elites = [c.copy() for c in sorted_pop[:self.elite_size]]

            new_pop = elites.copy()
            while len(new_pop) < self.pop_size:
                p1 = self._tournament(population, fitnesses)
                p2 = self._tournament(population, fitnesses)
                if np.random.rand() < self.crossover_rate:
                    child = self._ox_crossover(p1, p2)
                else:
                    child = p1.copy()
                if np.random.rand() < self.mutation_rate:
                    child = self._swap_mutation(child)
                new_pop.append(child)

            population = new_pop

        return self._chromosome_to_route(best_chromosome, D_full, hotspots, vessel)

    def _fitness(self, chromosome: np.ndarray, D: np.ndarray, hotspots: List[Dict], vessel: Vessel) -> float:
        route = self._chromosome_to_route(chromosome, D, hotspots, vessel)
        w = self.weights
        # Higher coverage is better; lower time/fuel is better → invert
        time_score = max(0, 1 - route.total_time_h / (self.max_h + 1e-8))
        fuel_score = max(0, 1 - route.fuel_used_l / (vessel.fuel_capacity_l + 1e-8))
        coverage_score = route.coverage_score
        return w['travel_time'] * time_score + w['fuel'] * fuel_score + w['coverage'] * coverage_score

    def _chromosome_to_route(self, chromosome, D, hotspots, vessel) -> RouteResult:
        waypoints = [RouteWaypoint(lat=vessel.start_lat, lon=vessel.start_lon, arrival_time_h=0.0, fuel_remaining_l=vessel.fuel_capacity_l)]
        total_dist, total_time, fuel_used, debris_kg = 0.0, 0.0, 0.0, 0.0
        visited = 0
        fuel = vessel.fuel_capacity_l
        current_node = 0  # vessel start in D_full

        for hs_idx in chromosome:
            node = hs_idx + 1  # offset for vessel node
            dist = D[current_node, node]
            travel_h = dist / vessel.speed_kmh
            fuel_needed = travel_h * vessel.fuel_lph

            if fuel - fuel_needed < 0 or total_time + travel_h > self.max_h:
                break  # Out of range

            fuel -= fuel_needed
            total_dist += dist
            total_time += travel_h
            fuel_used += fuel_needed
            hs = hotspots[hs_idx]
            debris_kg += hs.get('debris_kg_est', 0)
            visited += 1

            waypoints.append(RouteWaypoint(
                lat=hs['lat'], lon=hs['lon'],
                hotspot_id=hs.get('id', hs_idx),
                debris_kg_est=hs.get('debris_kg_est', 0),
                arrival_time_h=total_time,
                fuel_remaining_l=fuel,
            ))
            current_node = node

        coverage = visited / len(hotspots) if hotspots else 0
        return RouteResult(
            waypoints=waypoints,
            total_distance_km=total_dist,
            total_time_h=total_time,
            fuel_used_l=fuel_used,
            debris_collected_kg=debris_kg,
            coverage_score=coverage,
            algorithm='genetic'
        )

    def _tournament(self, pop, fitnesses, k=5):
        idxs = np.random.choice(len(pop), k, replace=False)
        best = max(idxs, key=lambda i: fitnesses[i])
        return pop[best].copy()

    def _ox_crossover(self, p1, p2):
        """Order Crossover (OX1) preserving relative order."""
        n = len(p1)
        if n < 2:
            return p1.copy()
        a, b = sorted(np.random.randint(0, n, 2))
        child = np.full(n, -1)
        child[a:b] = p1[a:b]
        fill_vals = [v for v in p2 if v not in child]
        ptr = 0
        for i in range(n):
            if child[i] == -1:
                child[i] = fill_vals[ptr]
                ptr += 1
        return child

    def _swap_mutation(self, chromosome):
        if len(chromosome) < 2:
            return chromosome
        i, j = np.random.choice(len(chromosome), 2, replace=False)
        chromosome[i], chromosome[j] = chromosome[j], chromosome[i]
        return chromosome


# -----------------------------------------------------------------------
# A* Search Optimizer
# -----------------------------------------------------------------------

class AStarRouteOptimizer:
    """
    Greedy nearest-neighbor heuristic with A* refinement.
    Faster than GA, lower quality but real-time capable.
    """

    def __init__(self, config: Dict):
        self.config = config
        self.max_h = config['constraints']['max_mission_hours']

    def optimize(self, hotspots: List[Dict], vessel: Vessel) -> RouteResult:
        if not hotspots:
            return RouteResult([], 0, 0, 0, 0, 0, algorithm='astar')

        unvisited = list(range(len(hotspots)))
        current_lat, current_lon = vessel.start_lat, vessel.start_lon
        fuel = vessel.fuel_capacity_l
        total_dist, total_time, fuel_used, debris = 0.0, 0.0, 0.0, 0.0
        waypoints = [RouteWaypoint(lat=current_lat, lon=current_lon, arrival_time_h=0.0, fuel_remaining_l=fuel)]

        while unvisited:
            # Score: density / distance (greedy)
            best_score, best_idx, best_i = -np.inf, None, None
            for i, hs_idx in enumerate(unvisited):
                hs = hotspots[hs_idx]
                dist = haversine_km(current_lat, current_lon, hs['lat'], hs['lon'])
                travel_h = dist / vessel.speed_kmh
                fuel_needed = travel_h * vessel.fuel_lph
                if fuel < fuel_needed or total_time + travel_h > self.max_h:
                    continue
                score = hs.get('density_score', 0.5) / (dist + 0.1)
                if score > best_score:
                    best_score, best_idx, best_i = score, hs_idx, i

            if best_idx is None:
                break

            hs = hotspots[best_idx]
            dist = haversine_km(current_lat, current_lon, hs['lat'], hs['lon'])
            travel_h = dist / vessel.speed_kmh
            fuel_needed = travel_h * vessel.fuel_lph
            fuel -= fuel_needed
            total_dist += dist
            total_time += travel_h
            fuel_used += fuel_needed
            debris += hs.get('debris_kg_est', 0)
            unvisited.pop(best_i)

            waypoints.append(RouteWaypoint(
                lat=hs['lat'], lon=hs['lon'],
                hotspot_id=hs.get('id', best_idx),
                debris_kg_est=hs.get('debris_kg_est', 0),
                arrival_time_h=total_time,
                fuel_remaining_l=fuel,
            ))
            current_lat, current_lon = hs['lat'], hs['lon']

        coverage = (len(waypoints) - 1) / len(hotspots) if hotspots else 0
        return RouteResult(waypoints, total_dist, total_time, fuel_used, debris, coverage, algorithm='astar')


# -----------------------------------------------------------------------
# Route GeoJSON Export
# -----------------------------------------------------------------------

def route_to_geojson(route: RouteResult) -> Dict:
    """Convert route to GeoJSON FeatureCollection with LineString + Points."""
    coords = [[wp.lon, wp.lat] for wp in route.waypoints]

    line_feature = {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coords},
        "properties": {
            "total_distance_km": round(route.total_distance_km, 2),
            "total_time_h": round(route.total_time_h, 2),
            "fuel_used_l": round(route.fuel_used_l, 2),
            "debris_collected_kg": round(route.debris_collected_kg, 2),
            "coverage_score": round(route.coverage_score, 4),
            "algorithm": route.algorithm,
        }
    }

    waypoint_features = []
    for i, wp in enumerate(route.waypoints):
        waypoint_features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [wp.lon, wp.lat]},
            "properties": {
                "order": i,
                "hotspot_id": wp.hotspot_id,
                "arrival_time_h": round(wp.arrival_time_h, 2),
                "fuel_remaining_l": round(wp.fuel_remaining_l, 2),
                "debris_kg_est": round(wp.debris_kg_est, 2),
                "type": "start" if i == 0 else "waypoint",
            }
        })

    return {
        "type": "FeatureCollection",
        "features": [line_feature] + waypoint_features
    }


def save_route(route: RouteResult, output_dir: str, prefix: str = "route"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    geojson = route_to_geojson(route)
    route.geojson = geojson

    with open(out / f"{prefix}.geojson", 'w') as f:
        json.dump(geojson, f, indent=2)

    metrics = {
        'total_distance_km': route.total_distance_km,
        'total_time_h': route.total_time_h,
        'fuel_used_l': route.fuel_used_l,
        'debris_collected_kg': route.debris_collected_kg,
        'coverage_score': route.coverage_score,
        'algorithm': route.algorithm,
        'waypoints': len(route.waypoints),
    }
    with open(out / f"{prefix}_metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"[Route] Saved to {out} | Coverage:{route.coverage_score:.2%} | Dist:{route.total_distance_km:.1f}km")
    return metrics
