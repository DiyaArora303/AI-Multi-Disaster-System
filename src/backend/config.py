# src/backend/config.py

import os
from datetime import datetime
from typing import Dict, Any

DISASTER_TYPES = ["cyclone", "flood", "earthquake", "landslide", "heatwave", "drought"]

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
)

DATABASE_URL = os.getenv("DATABASE_URL", "")

PREDICTION_CACHE: Dict[str, Any] = {
    "last_updated": datetime.now().isoformat(),
    "stats": {
        "ai_accuracy_percent": 92.5,
        "total_affected_population_M": 0.0,
        "active_alert_count": 0,
        "critical_zone_count": 0,
    },
}

for dtype in DISASTER_TYPES:
    PREDICTION_CACHE[dtype] = []
