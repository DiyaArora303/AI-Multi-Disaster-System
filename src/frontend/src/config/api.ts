export const API_BASE =
  import.meta.env.VITE_API_URL ||
  "https://ai-multi-disaster-prediction-system.onrender.com";

export const API_BASE_URL = API_BASE;

const ADMIN_KEY_STORAGE = "drishti_admin_api_key";

/**
 * Retrieves the operator's Admin API Key at runtime from sessionStorage or prompt.
 * Never embeds or reads secrets from VITE_* build-time variables.
 */
export function getRuntimeAdminApiKey(forcePrompt = false): string | null {
  if (!forcePrompt) {
    const cached = sessionStorage.getItem(ADMIN_KEY_STORAGE);
    if (cached && cached.trim()) {
      return cached.trim();
    }
  }
  const entered = window.prompt(
    "Enter Admin API Key (X-API-Key) to authorize this command:"
  );
  if (!entered || !entered.trim()) {
    return null;
  }
  const cleaned = entered.trim();
  sessionStorage.setItem(ADMIN_KEY_STORAGE, cleaned);
  return cleaned;
}

export function clearRuntimeAdminApiKey(): void {
  sessionStorage.removeItem(ADMIN_KEY_STORAGE);
}

export const API_ENDPOINTS = {
  predictAll: "/api/predict_all",
  flood: "/api/flood",
  cyclone: "/api/cyclone",
  earthquake: "/api/earthquake",
  landslide: "/api/landslide",
  heatwave: "/api/heatwave",
  activeAlerts: "/api/active_alerts",
  createAlert: "/api/create_alert",
  criticalZones: (disasterType: string) => `/api/critical_zones/${disasterType}`,
  population: "/api/population",
} as const;
