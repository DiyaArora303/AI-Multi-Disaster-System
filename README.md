# AI Multi-Disaster Prediction System (DRISHTI.AI)

**AI-Driven Multi-Disaster Prediction and Resilience System**

Status: Deployment Ready | License: Academic/Research Use Only

---

## Project Overview

This repository hosts an end-to-end disaster intelligence platform designed to predict, monitor, and analyze multiple natural disasters in real time. The system integrates deep learning models, geospatial data analysis, and a responsive web dashboard to facilitate early warning systems, risk assessment, and data-driven decision-making.

---

## Deployment Access

- **Live Backend**: https://ai-multi-disaster-prediction-system.onrender.com

---

## Core Capabilities

1. **Multi-Disaster Prediction**
   - **Earthquakes** – Seismic activity monitoring and magnitude estimation (Random Forest)
   - **Floods** – Water level forecasting and flood inundation mapping (CNN U-Net)
   - **Cyclones** – Path tracking and intensity prediction (BiLSTM)
   - **Heatwaves** – Temperature anomaly and duration detection (Walk-Forward Regression)
   - **Landslides** – Terrain stability analysis and risk zoning (XGBoost)
2. **Geospatial Intelligence**
   - Integration of GADM administrative boundary shapefiles
   - Risk zone classification and 2025 census population impact estimation
   - Interactive Leaflet spatial layers and temporal 24-hour forecast slider
3. **Security & Hardening**
   - Strict environment-driven configuration (`pydantic-settings`) with fail-fast startup checks
   - Origin-restricted CORS (`ALLOWED_ORIGINS`)
   - Constant-time `X-API-Key` authentication (`secrets.compare_digest`), `slowapi` IP rate limiting, and strict Pydantic input validation

---

## Project Structure

```text
AI-Multi-Disaster-System/
├── src/
│   ├── backend/          # FastAPI backend, routers, services, settings, schemas
│   ├── frontend/         # React 18 + TypeScript + Vite + Tailwind dashboard
│   └── alerts_system/    # Alert engine modules
├── ops/
│   ├── configs/          # Reproducible model hyperparameters (hyperparameters.yaml)
│   ├── deployment/       # Dockerfiles, Kubernetes, Cloud Run, Nginx manifests
│   ├── scripts/          # Training and evaluation scripts
│   └── docker-compose.yml
├── data_science/
│   └── data_pipeline/    # Data download and preprocessing scripts
├── docs/                 # Research documentation and accuracy reports
├── .env.example          # Environment variable template (safe placeholders only)
├── render.yaml           # Render Blueprint configuration
├── Procfile              # Process start command
└── railway.toml          # Railway deployment config
```

---

## Configuration

All secrets and credentials are loaded from environment variables. The backend **fails immediately at startup** with a descriptive error if any required variable is missing — it never falls back to hard-coded values.

1. Copy the template at the repository root:
   ```bash
   cp .env.example .env
   ```
2. Populate all required values in `.env`:

| Variable | Required | Default | Description |
| :--- | :---: | :---: | :--- |
| `OPENWEATHER_API_KEY` | Yes | — | OpenWeatherMap API key for live meteorological forecasts |
| `GEMINI_API_KEY` | Yes | — | Google Gemini API key for tactical AI briefings |
| `SMTP_HOST` | Yes | — | Outbound SMTP hostname (e.g., `smtp.gmail.com`) |
| `SMTP_PORT` | Yes | — | Outbound SMTP TLS port (e.g., `587`) |
| `SMTP_USER` | Yes | — | SMTP sender email address |
| `SMTP_PASSWORD` | Yes | — | SMTP app password |
| `ALERT_RECIPIENTS` | Yes | — | Comma-separated alert recipient email addresses |
| `ADMIN_API_KEY` | Yes | — | Secret token required in the `X-API-Key` header for protected `POST` endpoints (`/api/trigger_alert`, `/api/toggle_simulation`, `/api/ai_briefing`) |
| `ALLOWED_ORIGINS` | No | `http://localhost:5173` | Comma-separated list of allowed frontend CORS origins (add `http://localhost:8080` when using Vite's configured dev port) |
| `VITE_API_URL` | No | Render URL | Public backend base URL used by the Vite frontend (`src/frontend/.env`) |

> **Never commit `.env`, `.pem`, `.key`, or SSH keys.** Protected `POST` endpoints require `X-API-Key: <ADMIN_API_KEY>`; alert recipients are read strictly from `ALERT_RECIPIENTS` on the server.

---

## Local Development Setup

### Backend
```bash
pip install -r src/backend/requirements.txt
uvicorn backend.app:app --app-dir src --host 0.0.0.0 --port 8000 --reload
```
Backend runs at `http://localhost:8000` (health check at `http://localhost:8000/health`).

### Frontend
```bash
cd src/frontend
npm install
npm run dev
```

---

## Contributors

- **Diya Arora** – Frontend Engineering, Deployment, System Integration
- **Aman** – Backend Engineering, Machine Learning, Data Pipelines

---

## License

Developed strictly for academic and research purposes. Commercial usage is prohibited without explicit written permission from the authors.
