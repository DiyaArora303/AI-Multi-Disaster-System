import React, { useEffect, useMemo, useCallback } from 'react';
import { MapContainer, TileLayer, CircleMarker, Popup, useMap } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';

// Smooth camera transitions
const MapController = ({ focus }: { focus: [number, number] | null }) => {
  const map = useMap();
  useEffect(() => {
    if (focus) map.flyTo(focus, 6, { duration: 1.5, easeLinearity: 0.25 });
  }, [focus, map]);
  return null;
};

interface HazardPoint {
  lat: number;
  lng: number;
  type: 'cyclone' | 'flood' | 'earthquake' | 'heatwave' | 'coldwave' | 'landslide';
  label: string;
  intensity: number;
  hourOffset: number;
  pop?: string;
  level?: string;
  temp?: number;
  wind?: number;
  rain?: number;
}

interface IndiaMapProps {
  heatmap: HazardPoint[];
  focus: [number, number] | null;
  selectedHour: number;
}

// High-contrast, semi-transparent hazard configs for Leaflet pathOptions
const HAZARD_CONFIG: Record<string, { fill: string; stroke: string; glow: string }> = {
  cyclone:    { fill: '#00e5ff', stroke: '#00b8d4', glow: 'rgba(0,229,255,0.50)'   },  // Vivid cyan
  flood:      { fill: '#2979ff', stroke: '#1565c0', glow: 'rgba(41,121,255,0.50)'  },  // Vivid blue
  earthquake: { fill: '#e040fb', stroke: '#7b1fa2', glow: 'rgba(224,64,251,0.50)'  },  // Bright purple
  heatwave:   { fill: '#ff1744', stroke: '#b71c1c', glow: 'rgba(255,23,68,0.55)'   },  // Pure red
  landslide:  { fill: '#76ff03', stroke: '#33691e', glow: 'rgba(118,255,3,0.50)'   },  // Neon green
  coldwave:   { fill: '#e0f7fa', stroke: '#80deea', glow: 'rgba(224,247,250,0.35)' },  // Ice white-blue
};

const IndiaMap = ({ heatmap = [], focus = null, selectedHour = 0 }: IndiaMapProps) => {
  // Memoize filtered data — only re-filters when selectedHour or heatmap changes
  const filteredData = useMemo(
    () => heatmap.filter((p) => p.hourOffset === selectedHour),
    [heatmap, selectedHour]
  );

  const getConfig = useCallback(
    (type: string) => HAZARD_CONFIG[type] ?? { fill: '#ffffff', stroke: '#cccccc', glow: 'rgba(255,255,255,0.3)' },
    []
  );

  return (
    <div className="relative w-full h-[600px] rounded-[2rem] overflow-hidden border border-slate-700 bg-slate-950 shadow-2xl group">
      {/* Pulsing animation for hazard markers */}
      <style>{`
        @keyframes hazard-pulse {
          0%   { fill-opacity: 0.45; stroke-width: 1.5; }
          50%  { fill-opacity: 0.88; stroke-width: 2.5; }
          100% { fill-opacity: 0.45; stroke-width: 1.5; }
        }
        .hazard-marker path { animation: hazard-pulse 2s infinite ease-in-out; }
      `}</style>

      <MapContainer
        center={[20, 78]}
        zoom={4}
        style={{ height: '100%', width: '100%' }}
        zoomControl={false}
        attributionControl={false}
      >
        {/* Dark cartographic base tile */}
        <TileLayer
          url="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
          opacity={0.88}
        />

        <MapController focus={focus} />

        {filteredData.map((p, i) => {
          const cfg = getConfig(p.type);
          // Scale radius: base 8px + up to 26px based on intensity
          const radius = 8 + p.intensity * 26;

          return (
            <CircleMarker
              key={`${p.label}-${p.type}-${selectedHour}-${i}`}
              center={[p.lat, p.lng]}
              radius={radius}
              pathOptions={{
                fillColor:   cfg.fill,
                color:       cfg.stroke,
                weight:      2,
                fillOpacity: 0.62,   // Semi-transparent: hazard visible, map not obscured
                opacity:     0.92,
                className:   'hazard-marker',
              }}
            >
              <Popup minWidth={170} className="custom-popup">
                <div style={{
                  padding: '10px 12px',
                  fontFamily: 'JetBrains Mono, monospace',
                  background: '#0d1b2a',
                  borderRadius: '10px',
                  color: '#f0f9ff',
                  minWidth: '160px',
                }}>
                  {/* Header */}
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '6px' }}>
                    <span style={{ fontSize: '10px', fontWeight: 900, textTransform: 'uppercase', letterSpacing: '0.05em', color: cfg.fill }}>
                      ● {p.type} ALERT
                    </span>
                    <span style={{ fontSize: '9px', color: '#94a3b8' }}>T+{p.hourOffset}H</span>
                  </div>

                  {/* Location label */}
                  <div style={{ fontSize: '11px', fontWeight: 800, borderBottom: '1px solid #1e3a5f', paddingBottom: '6px', marginBottom: '6px', color: '#e2f0ff' }}>
                    {p.label}
                  </div>

                  {/* Metrics */}
                  <div style={{ fontSize: '9px', display: 'flex', flexDirection: 'column', gap: '3px' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span style={{ color: '#64748b' }}>INTENSITY</span>
                      <span style={{ fontWeight: 700, color: cfg.fill }}>{(p.intensity * 100).toFixed(0)}%</span>
                    </div>
                    {p.pop && (
                      <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                        <span style={{ color: '#64748b' }}>POP AT RISK</span>
                        <span style={{ fontWeight: 700, color: '#f0f9ff' }}>{p.pop}</span>
                      </div>
                    )}
                    {p.level && (
                      <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                        <span style={{ color: '#64748b' }}>LEVEL</span>
                        <span style={{ fontWeight: 700, color: p.level === 'CRITICAL' ? '#ff1744' : '#ff9800' }}>{p.level}</span>
                      </div>
                    )}
                  </div>

                  {/* Intensity bar */}
                  <div style={{ width: '100%', background: '#1e293b', height: '4px', marginTop: '8px', borderRadius: '2px', overflow: 'hidden' }}>
                    <div style={{
                      width: `${p.intensity * 100}%`,
                      height: '100%',
                      background: cfg.fill,
                      boxShadow: `0 0 6px ${cfg.glow}`,
                      transition: 'width 0.4s ease',
                    }} />
                  </div>
                </div>
              </Popup>
            </CircleMarker>
          );
        })}
      </MapContainer>

      {/* HUD — Top Left */}
      <div className="absolute top-5 left-5 z-[1000] pointer-events-none">
        <div className="hud-panel" style={{ minWidth: '148px' }}>
          <p className="hud-label">Live Surveillance</p>
          <p className="hud-value" style={{ marginTop: '2px' }}>
            {filteredData.length} ACTIVE NODES
          </p>
          <p style={{ fontSize: '9px', color: '#64748b', marginTop: '2px', fontFamily: 'JetBrains Mono, monospace' }}>
            T+{selectedHour}H WINDOW
          </p>
        </div>
      </div>

      {/* Legend — Top Right */}
      <div
        className="absolute top-5 right-5 z-[1000] backdrop-blur-md rounded-2xl shadow-2xl"
        style={{ background: 'hsl(222 47% 7% / 0.94)', border: '1px solid hsl(222 47% 22%)', padding: '14px 16px' }}
      >
        <h4 style={{
          fontSize: '10px', fontWeight: 900, color: '#f0f9ff',
          marginBottom: '10px', textTransform: 'uppercase', letterSpacing: '0.15em',
          borderBottom: '1px solid hsl(222 47% 22%)', paddingBottom: '8px',
          display: 'flex', alignItems: 'center', gap: '6px',
        }}>
          <span style={{ width: '6px', height: '6px', background: '#ff1744', borderRadius: '50%', display: 'inline-block' }} />
          Hazard Types
        </h4>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '7px' }}>
          {Object.entries(HAZARD_CONFIG).map(([type, cfg]) => (
            <div key={type} style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
              <div style={{
                width: '11px', height: '11px', borderRadius: '50%',
                background: cfg.fill,
                boxShadow: `0 0 8px ${cfg.glow}`,
                border: '1px solid rgba(255,255,255,0.2)',
                flexShrink: 0,
              }} />
              <span style={{ fontSize: '10px', color: '#cbd5e1', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                {type}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

export default IndiaMap;