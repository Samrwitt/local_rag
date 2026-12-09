"""Offline country / nearest-city lookup from a GPS point.

Uses the Natural Earth-style country polygons in data/countries.geojson
(world.geo.json, public domain). No network call at query time.

Nearest city is approximate (haversine to a built-in major-city list) —
never treated as a street address.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

GEOJSON = Path(__file__).resolve().parent / "data" / "countries.geojson"

# Major cities only — approximate centroids for offline nearest-city hints.
# Precision is city-level, not address-level.
_CITY_COORDS: list[tuple[str, str, float, float]] = [
    ("Rome", "Italy", 41.9028, 12.4964),
    ("Milan", "Italy", 45.4642, 9.1900),
    ("Florence", "Italy", 43.7696, 11.2558),
    ("Venice", "Italy", 45.4408, 12.3155),
    ("Naples", "Italy", 40.8518, 14.2681),
    ("Paris", "France", 48.8566, 2.3522),
    ("Lyon", "France", 45.7640, 4.8357),
    ("London", "United Kingdom", 51.5074, -0.1278),
    ("Berlin", "Germany", 52.5200, 13.4050),
    ("Munich", "Germany", 48.1351, 11.5820),
    ("Madrid", "Spain", 40.4168, -3.7038),
    ("Barcelona", "Spain", 41.3874, 2.1686),
    ("Lisbon", "Portugal", 38.7223, -9.1393),
    ("Amsterdam", "Netherlands", 52.3676, 4.9041),
    ("Brussels", "Belgium", 50.8503, 4.3517),
    ("Vienna", "Austria", 48.2082, 16.3738),
    ("Zurich", "Switzerland", 47.3769, 8.5417),
    ("Athens", "Greece", 37.9838, 23.7275),
    ("Istanbul", "Turkey", 41.0082, 28.9784),
    ("Cairo", "Egypt", 30.0444, 31.2357),
    ("Addis Ababa", "Ethiopia", 9.0320, 38.7469),
    ("Nairobi", "Kenya", -1.2921, 36.8219),
    ("New York", "United States of America", 40.7128, -74.0060),
    ("Los Angeles", "United States of America", 34.0522, -118.2437),
    ("San Francisco", "United States of America", 37.7749, -122.4194),
    ("Chicago", "United States of America", 41.8781, -87.6298),
    ("Tokyo", "Japan", 35.6762, 139.6503),
    ("Osaka", "Japan", 34.6937, 135.5023),
    ("Seoul", "South Korea", 37.5665, 126.9780),
    ("Beijing", "China", 39.9042, 116.4074),
    ("Shanghai", "China", 31.2304, 121.4737),
    ("Hong Kong", "China", 22.3193, 114.1694),
    ("Singapore", "Singapore", 1.3521, 103.8198),
    ("Bangkok", "Thailand", 13.7563, 100.5018),
    ("Dubai", "United Arab Emirates", 25.2048, 55.2708),
    ("Sydney", "Australia", -33.8688, 151.2093),
    ("Melbourne", "Australia", -37.8136, 144.9631),
    ("Toronto", "Canada", 43.6532, -79.3832),
    ("Vancouver", "Canada", 49.2827, -123.1207),
    ("Montreal", "Canada", 45.5017, -73.5673),
]


def _bbox(ring: list) -> tuple[float, float, float, float]:
    lons = [pt[0] for pt in ring]
    lats = [pt[1] for pt in ring]
    return min(lons), min(lats), max(lons), max(lats)


def _point_in_ring(lon: float, lat: float, ring: list) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > lat) != (yj > lat):
            # Avoid a zero division on a horizontal edge.
            denom = (yj - yi) or 1e-15
            x_cross = (xj - xi) * (lat - yi) / denom + xi
            if lon < x_cross:
                inside = not inside
        j = i
    return inside


def _point_in_polygon(lon: float, lat: float, rings: list) -> bool:
    if not rings or not _point_in_ring(lon, lat, rings[0]):
        return False
    for hole in rings[1:]:
        if hole and _point_in_ring(lon, lat, hole):
            return False
    return True


@lru_cache(maxsize=1)
def _countries() -> list[dict]:
    if not GEOJSON.exists():
        raise FileNotFoundError(f"Missing country polygons: {GEOJSON}")
    collection = json.loads(GEOJSON.read_text(encoding="utf-8"))
    prepared = []
    for feature in collection["features"]:
        name = (feature.get("properties") or {}).get("name")
        geometry = feature.get("geometry") or {}
        gtype = geometry.get("type")
        coords = geometry.get("coordinates") or []
        polygons = []
        if gtype == "Polygon":
            polygons = [coords]
        elif gtype == "MultiPolygon":
            polygons = coords
        else:
            continue
        boxes = []
        for rings in polygons:
            if rings and rings[0]:
                boxes.append(_bbox(rings[0]))
        if name and polygons:
            prepared.append({"name": name, "polygons": polygons, "boxes": boxes})
    return prepared


def country_at(lat: float | None, lon: float | None) -> str | None:
    """Return the country name containing this point, or None."""
    if lat is None or lon is None:
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    for country in _countries():
        for box, rings in zip(country["boxes"], country["polygons"]):
            min_lon, min_lat, max_lon, max_lat = box
            if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
                continue
            if _point_in_polygon(lon, lat, rings):
                return country["name"]
    return None


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def nearest_city(
    lat: float | None,
    lon: float | None,
    *,
    max_km: float = 150.0,
    country: str | None = None,
) -> dict | None:
    """Approximate nearest major city. Not an address; abstain when too far.

    Returns dict with city, country, distance_km, precision='city_approx'.
    """
    if lat is None or lon is None:
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    best = None
    best_d = float("inf")
    for city, ctry, clat, clon in _CITY_COORDS:
        if country and ctry.lower() != country.lower():
            continue
        dist = _haversine_km(lat, lon, clat, clon)
        if dist < best_d:
            best_d = dist
            best = (city, ctry, dist)
    if best is None or best_d > max_km:
        return None
    city, ctry, dist = best
    return {
        "city": city,
        "country": ctry,
        "distance_km": round(dist, 1),
        "precision": "city_approx",
        "method": "offline_city_centroids",
    }
