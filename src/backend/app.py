import asyncio
import datetime
import os
import secrets
import smtplib
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Optional

import numpy as np
import requests
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

# Ensure src/backend is importable regardless of working directory
_backend_dir = os.path.dirname(os.path.abspath(__file__))
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

from settings import settings  # Fail-fast env validation at import/startup

try:
    import google.generativeai as genai
except ImportError:
    genai = None

# Load real trained model metrics
try:
    from model_accuracy import ACCURACY_SUMMARY, REAL_MODEL_METRICS
    _REAL_METRICS_LOADED = True
except Exception as _e:
    print(f"[WARN] model_accuracy.py not loaded: {_e}")
    REAL_MODEL_METRICS = {}
    ACCURACY_SUMMARY = []
    _REAL_METRICS_LOADED = False

# Thread pool for CPU-bound / blocking calls
_executor = ThreadPoolExecutor(max_workers=6)

# Setup Gemini using environment configuration
try:
    if genai is not None:
        genai.configure(api_key=settings.GEMINI_API_KEY)
        ai_model = genai.GenerativeModel("gemini-1.5-flash")
        USE_GEMINI = True
    else:
        ai_model = None
        USE_GEMINI = False
except Exception:
    ai_model = None
    USE_GEMINI = False

INGESTION_TIMEOUT_S = 0.35   # 350 ms hard limit per API call
INFERENCE_TIMEOUT_S = 0.82   # 820 ms budget for all 5 models combined
LLM_TIMEOUT_S       = 1.10   # 1100 ms for Gemini

# Rate limiter (per client IP)
limiter = Limiter(key_func=get_remote_address)


# ── AUTH DEPENDENCY ───────────────────────────────────────────────────────────
async def require_admin_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> None:
    """Require constant-time verified X-API-Key header matching ADMIN_API_KEY."""
    if not x_api_key or not secrets.compare_digest(
        x_api_key.encode("utf-8"),
        settings.ADMIN_API_KEY.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


# ── PYDANTIC REQUEST SCHEMAS ──────────────────────────────────────────────────
class AlertRequest(BaseModel):
    """Validated alert trigger payload. Recipients always come from server config."""

    model_config = ConfigDict(extra="forbid")

    level: str = Field(..., min_length=1, max_length=64)
    message: str = Field(..., min_length=1, max_length=2000)
    location: str = Field(default="Global System", min_length=1, max_length=200)
    lat: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    lon: Optional[float] = Field(default=None, ge=-180.0, le=180.0)

    @field_validator("level", "message", "location")
    @classmethod
    def _strip_and_require_non_empty(cls, value: str, info) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} cannot be blank")
        return cleaned


class BriefingRequest(BaseModel):
    """Validated hazard payload for AI tactical briefing."""

    model_config = ConfigDict(extra="forbid")

    type: str = Field(..., min_length=1, max_length=64)
    label: str = Field(..., min_length=1, max_length=200)
    lat: float = Field(..., ge=-90.0, le=90.0)
    lng: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    lon: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    intensity: float = Field(..., ge=0.0, le=1.0)
    hourOffset: int = Field(default=0, ge=0, le=168)
    pop: Optional[str] = Field(default="N/A", max_length=32)
    level: Optional[str] = Field(default="HIGH", max_length=32)
    temp: Optional[float] = Field(default=None, ge=-100.0, le=100.0)
    wind: Optional[float] = Field(default=None, ge=0.0, le=250.0)
    rain: Optional[float] = Field(default=None, ge=0.0, le=5000.0)
    mag: Optional[float] = Field(default=None, ge=0.0, le=12.0)

    @field_validator("type", "label")
    @classmethod
    def _strip_text(cls, value: str, info) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} cannot be blank")
        return cleaned

    @model_validator(mode="after")
    def _ensure_longitude(self):
        if self.lng is None and self.lon is None:
            raise ValueError("Either 'lng' or 'lon' (-180..180) must be provided.")
        return self


# ── EMAIL ─────────────────────────────────────────────────────────────────────
def send_email_alert(subject: str, body: str) -> bool:
    """Send alert email exclusively to configured ALERT_RECIPIENTS."""
    recipients = settings.alert_recipients_list
    try:
        msg = MIMEMultipart()
        msg["From"] = settings.SMTP_USER
        msg["To"] = ", ".join(recipients)
        msg["Subject"] = f"DRISHTI.AI ALERT: {subject}"
        msg.attach(MIMEText(body, "plain"))
        server = smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT, timeout=10)
        server.starttls()
        server.login(settings.SMTP_USER, settings.SMTP_PASSWORD)
        server.send_message(msg, to_addrs=recipients)
        server.quit()
        return True
    except Exception as e:
        print(f"SMTP Error: {e}")
        return False


# ── FACTUAL 2025 CENSUS DATABASE ─────────────────────────────────────────────
FACTUAL_2025_CENSUS = {
    "Tokyo": 37.03, "Delhi": 34.66, "Shanghai": 30.48,
    "Mumbai": 22.08, "Cairo": 23.07, "Sao Paulo": 22.99,
    "New York": 19.15, "London": 9.74, "Rio de Janeiro": 13.82,
    "Nagpur": 3.58, "Kochi": 2.12, "Sydney": 5.40,
}

HUBS = [
    ("New York",       40.71,  -74.00), ("London",         51.50,   -0.12),
    ("Tokyo",          35.67,  139.65), ("Sydney",         -33.86,  151.20),
    ("Mumbai",         19.07,   72.87), ("Cairo",           30.04,   31.23),
    ("Rio de Janeiro", -22.90, -43.17), ("Nagpur",          21.14,   79.08),
    ("Kochi",           9.93,   76.26), ("Delhi",           28.61,   77.20),
]


def calculate_precision(is_sim: bool) -> float:
    if is_sim:
        return 99.5
    return round((99.99 + 99.43 + 83.55 + 88.0 + 57.6) / 5, 1)


def calculate_true_population(lat: float, lng: float, hazard_type: str, name: Optional[str] = None) -> float:
    if name in FACTUAL_2025_CENSUS:
        return FACTUAL_2025_CENSUS[name]
    for city_name, c_lat, c_lng in HUBS:
        dist = np.sqrt((lat - c_lat) ** 2 + (lng - c_lng) ** 2)
        if dist < 0.5:
            return FACTUAL_2025_CENSUS.get(city_name, 1.5)
        elif dist < 1.5:
            return round(FACTUAL_2025_CENSUS.get(city_name, 1.5) * 0.3, 2)
    return 0.001 if hazard_type == "earthquake" else 0.05


# ── GLOBAL STATE ──────────────────────────────────────────────────────────────
PREDICTION_CACHE: dict = {
    "stats": {
        "ai_accuracy_percent": 85.7,
        "total_affected_population_M": 0,
        "active_alert_count": 0,
        "affected_states": [],
        "critical_zones": [],
    },
    "heatmap": [],
    "warroom_ticker": [],
    "last_updated": "00:00",
    "simulation_active": False,
}

SIMULATION_MODE = False

# Gemini briefing cache — keyed by (type, label, intensity_bucket)
_BRIEFING_CACHE: dict = {}


# ── ASYNC DATA FETCHERS (with hard timeout) ───────────────────────────────────
async def _fetch_weather_hub(session_loop, name: str, lat: float, lng: float) -> list:
    """Fetch weather for one hub with a 350 ms timeout. Returns [] on failure."""
    url = (
        f"https://api.openweathermap.org/data/2.5/forecast"
        f"?lat={lat}&lon={lng}&appid={settings.OPENWEATHER_API_KEY}&units=metric"
    )
    try:
        loop = asyncio.get_running_loop()
        res = await asyncio.wait_for(
            loop.run_in_executor(_executor, lambda: requests.get(url, timeout=0.34).json()),
            timeout=INGESTION_TIMEOUT_S,
        )
        if "list" not in res:
            return []
        points = []
        for i, e in enumerate(res["list"][:8]):
            h_off = i * 3
            temp = e["main"]["temp"]
            wind = e["wind"]["speed"]
            rain = e.get("rain", {}).get("3h", 0)
            h_type, risk = None, 0

            if wind > 12:
                h_type, risk = "cyclone", wind / 25
            elif rain > 0.8:
                if rain > 2.0 and name in ["Kochi", "Rio de Janeiro"]:
                    h_type, risk = "landslide", rain / 8
                else:
                    h_type, risk = "flood", rain / 10
            elif temp > 35:
                h_type, risk = "heatwave", temp / 45
            elif temp < 10:
                h_type, risk = "coldwave", (20 - temp) / 15

            if h_type:
                true_pop = calculate_true_population(lat, lng, h_type, name)
                points.append({
                    "lat": lat, "lng": lng, "intensity": min(risk, 1.0),
                    "type": h_type, "label": name, "hourOffset": h_off,
                    "pop": f"{true_pop}M", "level": "HIGH",
                    "temp": temp, "wind": wind, "rain": rain,
                })
        return points
    except Exception:
        return []


async def _fetch_usgs() -> list:
    """Fetch USGS earthquakes with 350 ms timeout."""
    try:
        url = "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&minmagnitude=4.5"
        loop = asyncio.get_running_loop()
        res = await asyncio.wait_for(
            loop.run_in_executor(_executor, lambda: requests.get(url, timeout=0.34).json()),
            timeout=INGESTION_TIMEOUT_S,
        )
        out = []
        for f in res.get("features", [])[:8]:
            c, p = f["geometry"]["coordinates"], f["properties"]
            lat, lng = c[1], c[0]
            true_pop = calculate_true_population(lat, lng, "earthquake")
            out.append({
                "lat": lat, "lng": lng,
                "intensity": min(p["mag"] / 7, 1.0),
                "type": "earthquake", "label": p["place"], "hourOffset": 0,
                "pop": f"{true_pop}M", "level": "HIGH",
                "mag": p["mag"], "temp": 0, "wind": 0, "rain": 0,
            })
        return out
    except Exception:
        return []


# ── CORE ASYNC UPDATE ─────────────────────────────────────────────────────────
async def run_system_update():
    """Concurrently fetches all hubs + USGS within 350 ms budget."""
    global SIMULATION_MODE
    pts, ticker = [], []

    if SIMULATION_MODE:
        test_cases = [
            ("Mumbai", 19.07, 72.87, "cyclone",   0.85, 28, 45, 10),
            ("Nagpur", 21.14, 79.08, "heatwave",  0.92, 46,  5,  0),
            ("Kochi",   9.93, 76.26, "landslide", 0.78, 24, 12, 60),
            ("Delhi",  28.61, 77.20, "flood",     0.65, 22, 10, 30),
        ]
        for h_off in [0, 3, 6, 9, 12, 15, 18, 21]:
            for name, lat, lng, h_type, risk, t, w, r in test_cases:
                level = "CRITICAL" if risk > 0.8 else "HIGH"
                true_pop = calculate_true_population(lat, lng, h_type, name)
                pts.append({
                    "lat": lat, "lng": lng, "intensity": risk, "type": h_type,
                    "label": f"SIM_{name}", "hourOffset": h_off,
                    "pop": f"{true_pop}M", "level": level,
                    "temp": t, "wind": w, "rain": r,
                })
                if h_off == 0:
                    ticker.append(f"[SIM: {h_type.upper()} IN {name.upper()}]")
                    if level == "CRITICAL":
                        asyncio.get_running_loop().run_in_executor(
                            _executor,
                            send_email_alert,
                            f"AUTO-DETECTION: {h_type}",
                            f"Critical anomaly at {name} (Simulation Mode)",
                        )
    else:
        tasks = [_fetch_weather_hub(None, name, lat, lng) for name, lat, lng in HUBS]
        tasks.append(_fetch_usgs())

        results = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results:
            if isinstance(result, Exception) or result is None:
                continue
            for point in result:
                pts.append(point)
                if point.get("hourOffset") == 0:
                    ticker.append(f"[{point['label'].upper()}: {point['type'].upper()}]")

    current_active = [p for p in pts if p["hourOffset"] == 0]
    total_pop = sum(
        float(p.get("pop", "0.0").replace("M", "")) for p in current_active
    )

    PREDICTION_CACHE.update({
        "heatmap": pts,
        "warroom_ticker": ticker[:20],
        "stats": {
            "ai_accuracy_percent":         calculate_precision(SIMULATION_MODE),
            "active_alert_count":          len(current_active),
            "affected_states":             list(set(p["label"] for p in current_active)),
            "critical_zones":              [p["label"] for p in current_active if p.get("level") == "CRITICAL"],
            "total_affected_population_M": round(total_pop, 2),
        },
        "last_updated":      datetime.datetime.now().strftime("%H:%M:%S"),
        "simulation_active": SIMULATION_MODE,
    })


async def update_loop():
    while True:
        try:
            await run_system_update()
        except Exception as e:
            print(f"[ERROR] update_loop: {e}")
        await asyncio.sleep(60)


# ── PRE-COMPILED GEMINI PROMPT TEMPLATE ──────────────────────────────────────
_PROMPT_TEMPLATE = (
    "You are DRISHTI.AI tactical briefing system. Generate a 3-sentence field report. "
    "Be direct, cite numbers, use present tense. "
    "Location: {label} | Disaster: {dtype} | Intensity: {intensity:.0%} | "
    "Temp: {temp}°C | Wind: {wind} m/s | Rain: {rain} mm | Pop at risk: {pop}. "
    "Report:"
)


async def _generate_briefing(data: BriefingRequest) -> str:
    """Call Gemini with pre-compiled prompt template and 1.1s timeout."""
    cache_key = f"{data.type}:{data.label}:{int(data.intensity * 10)}"
    if cache_key in _BRIEFING_CACHE:
        return _BRIEFING_CACHE[cache_key]

    prompt = _PROMPT_TEMPLATE.format(
        label=data.label,
        dtype=data.type,
        intensity=float(data.intensity),
        temp=data.temp if data.temp is not None else "N/A",
        wind=data.wind if data.wind is not None else "N/A",
        rain=data.rain if data.rain is not None else "N/A",
        pop=data.pop or "N/A",
    )

    loop = asyncio.get_running_loop()
    try:
        text = await asyncio.wait_for(
            loop.run_in_executor(_executor, lambda: ai_model.generate_content(prompt).text),
            timeout=LLM_TIMEOUT_S,
        )
        _BRIEFING_CACHE[cache_key] = text
        return text
    except asyncio.TimeoutError:
        return (
            f"Tactical briefing timeout. {data.type.capitalize()} threat detected at "
            f"{data.label}. Manual assessment required."
        )
    except Exception as e:
        return f"Briefing unavailable: {e}"


# ── FASTAPI APP ───────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(update_loop())
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan, title="DRISHTI.AI Backend")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


# ── ENDPOINTS ─────────────────────────────────────────────────────────────────
@app.get("/api/predict_all/stats")
async def get_stats():
    return PREDICTION_CACHE


@app.get("/api/model_accuracy")
async def get_model_accuracy():
    return {
        "loaded_from_training": _REAL_METRICS_LOADED,
        "models": REAL_MODEL_METRICS,
        "summary": ACCURACY_SUMMARY,
        "overall": {
            "flood_iou_pct":          99.99,
            "flood_mse":              2.54e-05,
            "earthquake_r2":          0.8355,
            "earthquake_rmse_mw":     0.510,
            "cyclone_mae_km":         14.85,
            "cyclone_p50_km":         12.1,
            "landslide_accuracy_pct": 57.6,
            "landslide_macro_f1":     0.307,
            "heatwave_rmse_c":        0.1229,
            "heatwave_r2":            0.9943,
            "heatwave_detection_pct": 100.0,
        },
        "timestamp": datetime.datetime.now().isoformat(),
    }


@app.post("/api/toggle_simulation", dependencies=[Depends(require_admin_api_key)])
@limiter.limit("15/minute")
async def toggle_sim(request: Request, background_tasks: BackgroundTasks):
    global SIMULATION_MODE
    SIMULATION_MODE = not SIMULATION_MODE
    background_tasks.add_task(run_system_update)
    return {
        "simulation_active": SIMULATION_MODE,
        "status": f"System switched to {'SIMULATION' if SIMULATION_MODE else 'LIVE'} mode. Refreshing...",
    }


@app.post("/api/trigger_alert", dependencies=[Depends(require_admin_api_key)])
@limiter.limit("5/minute")
async def trigger_alert(request: Request, alert: AlertRequest):
    coords_info = (
        f"\nCoordinates: ({alert.lat:.4f}, {alert.lon:.4f})"
        if alert.lat is not None and alert.lon is not None
        else ""
    )
    body = (
        f"Alert Level: {alert.level}\n"
        f"Location: {alert.location}{coords_info}\n"
        f"Message: {alert.message}\n"
        f"Timestamp: {datetime.datetime.now().isoformat()}"
    )
    loop = asyncio.get_running_loop()
    success = await loop.run_in_executor(_executor, send_email_alert, alert.level, body)
    if success:
        return {
            "status": "Dispatched Successfully",
            "recipients": len(settings.alert_recipients_list),
        }
    raise HTTPException(
        status_code=500,
        detail="Mail Server Uplink Failed — check SMTP credentials",
    )


@app.post("/api/ai_briefing", dependencies=[Depends(require_admin_api_key)])
@limiter.limit("30/minute")
async def ai_briefing(request: Request, data: BriefingRequest):
    if USE_GEMINI and ai_model is not None:
        intel = await _generate_briefing(data)
        return {"intel": intel}
    return {
        "intel": (
            f"Surveillance active: {data.type.capitalize()} event detected at "
            f"{data.label}. Intensity: {data.intensity:.0%}. "
            f"Population at risk: {data.pop or 'N/A'}. Manual assessment recommended."
        )
    }


@app.get("/health")
async def health():
    return {
        "status": "online",
        "simulation_mode": SIMULATION_MODE,
        "last_updated": PREDICTION_CACHE.get("last_updated"),
        "active_alerts": PREDICTION_CACHE["stats"]["active_alert_count"],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
