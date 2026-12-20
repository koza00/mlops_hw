from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sample_listings() -> pd.DataFrame:
    rows = []
    neighbourhoods = ["Camden", "Westminster", "Lambeth", "Hackney"]
    room_types = ["Entire home/apt", "Private room"]
    property_types = ["Entire rental unit", "Private room in rental unit"]
    for index in range(24):
        listing_id = 1000 + (index // 2)
        snapshot = "2026-03-21" if index % 2 == 0 else "2026-06-19"
        room_type = room_types[index % 2]
        rows.append(
            {
                "listing_id": listing_id,
                "snapshot_date": snapshot,
                "latitude": 51.5,
                "longitude": -0.12,
                "accommodates": 1 + (index % 5),
                "bathrooms": None if index == 3 else 1.0,
                "bedrooms": None if index == 5 else 1.0 + (index % 3),
                "beds": 1.0 + (index % 2),
                "minimum_nights": 2.0,
                "neighbourhood_cleansed": neighbourhoods[index % 4],
                "property_type": property_types[index % 2],
                "room_type": room_type,
                "price": 70.0 + 15.0 * (index % 6) + 10.0 * (index % 2),
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def listings() -> pd.DataFrame:
    return sample_listings()
