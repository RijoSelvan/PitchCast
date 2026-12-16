"""Service for loading and querying the Venue Soil Knowledge Base."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Dict, List, Optional

from backend.app.config import VENUES_KB_PATH


@lru_cache(maxsize=1)
def _load_kb() -> Dict:
    with open(VENUES_KB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def list_venues(
    soil_type: Optional[str] = None,
    country: Optional[str] = None,
) -> List[Dict]:
    venues = _load_kb()["venues"]
    if soil_type:
        soil_lower = soil_type.strip().lower()
        venues = [v for v in venues if v["soil_type"].lower() == soil_lower]
    if country:
        country_lower = country.strip().lower()
        venues = [v for v in venues if v["country"].lower() == country_lower]
    return venues


def get_venue(venue_id: str) -> Optional[Dict]:
    for venue in _load_kb()["venues"]:
        if venue["venue_id"] == venue_id:
            return venue
    return None


def get_venue_metadata() -> Dict:
    return _load_kb()["metadata"]


def get_soil_types() -> List[str]:
    return sorted({v["soil_type"] for v in _load_kb()["venues"]})
