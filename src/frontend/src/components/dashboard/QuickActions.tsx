import React, { useState, useCallback } from 'react';
import { AlertCircle, Zap, Radio, Bell, Play, Loader2 } from 'lucide-react';
import { toast } from 'sonner';
import { API_BASE, clearRuntimeAdminApiKey, getRuntimeAdminApiKey } from '@/config/api';

interface QuickActionsProps {
  simulationActive?: boolean;
}

const QuickActions = ({ simulationActive }: QuickActionsProps) => {
  const [loadingKey, setLoadingKey] = useState<string | null>(null);

  const dispatchAlert = useCallback(async (level: string, message: string, key: string) => {
    // Input validation
    if (!level.trim()) {
      toast.error('VALIDATION FAILED', { description: 'Alert level is required.' });
      return;
    }

    const apiKey = getRuntimeAdminApiKey();
    if (!apiKey) {
      toast.error('AUTHORIZATION REQUIRED', { description: 'Admin API Key is required to dispatch alerts.' });
      return;
    }

    setLoadingKey(key);
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 8000); // 8s timeout

      const response = await fetch(`${API_BASE}/api/trigger_alert`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-API-Key': apiKey,
        },
        body: JSON.stringify({ level, message, location: 'Global System' }),
        signal: controller.signal,
      });
      clearTimeout(timeout);

      if (response.status === 401) {
        clearRuntimeAdminApiKey();
        throw new Error('Unauthorized — invalid Admin API Key.');
      }
      if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${response.status} — SMTP relay error`);
      }

      toast.success(`✓ ${level} DISPATCHED`, {
        description: 'Alert sent via secure SMTP relay to all registered contacts.',
        duration: 4000,
      });
    } catch (e: any) {
      if (e.name === 'AbortError') {
        toast.error('UPLINK TIMEOUT', { description: 'Mail server did not respond in 8 seconds.', duration: 5000 });
      } else {
        toast.error('UPLINK FAILED', {
          description: e.message || 'Check SMTP configuration in backend .env',
          duration: 5000,
        });
      }
    } finally {
      setLoadingKey(null);
    }
  }, []);

  const toggleSimMode = useCallback(async () => {
    const apiKey = getRuntimeAdminApiKey();
    if (!apiKey) {
      toast.error('AUTHORIZATION REQUIRED', { description: 'Admin API Key is required to toggle simulation mode.' });
      return;
    }

    setLoadingKey('sim');
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 6000);

      const res = await fetch(`${API_BASE}/api/toggle_simulation`, {
        method: 'POST',
        headers: { 'X-API-Key': apiKey },
        signal: controller.signal,
      });
      clearTimeout(timeout);

      if (res.status === 401) {
        clearRuntimeAdminApiKey();
        throw new Error('Unauthorized — invalid Admin API Key.');
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = await res.json();

      toast.info(
        json.simulation_active ? '⚡ SIMULATION LINK ACTIVE' : '🛰 REAL-TIME FEED RESTORED',
        { description: json.status || 'System state updated.', duration: 3000 }
      );
    } catch (e: any) {
      toast.error('SIM MODE TOGGLE FAILED', {
        description: e.name === 'AbortError' ? 'Backend timeout.' : e.message,
      });
    } finally {
      setLoadingKey(null);
    }
  }, []);

  const actions = [
    {
      key: 'soft',
      label: 'Issue Alert',
      icon: AlertCircle,
      color: 'text-amber-400',
      hoverBorder: 'hover:border-amber-500/60',
      action: () => dispatchAlert('SOFT ALERT', 'General caution issued for regional monitoring.', 'soft'),
    },
    {
      key: 'emergency',
      label: 'Emergency',
      icon: Zap,
      color: 'text-red-400',
      hoverBorder: 'hover:border-red-500/60',
      action: () => dispatchAlert('EMERGENCY', 'Immediate threat detected! Urgent intervention required.', 'emergency'),
    },
    {
      key: 'broadcast',
      label: 'Broadcast',
      icon: Radio,
      color: 'text-blue-400',
      hoverBorder: 'hover:border-blue-500/60',
      action: () => dispatchAlert('BROADCAST', 'Global system-wide broadcast sequence initiated.', 'broadcast'),
    },
    {
      key: 'notify',
      label: 'Notify',
      icon: Bell,
      color: 'text-emerald-400',
      hoverBorder: 'hover:border-emerald-500/60',
      action: () => dispatchAlert('PING', 'Developer system ping.', 'notify'),
    },
    {
      key: 'sim',
      label: simulationActive ? 'Live Mode' : 'Sim Mode',
      icon: Play,
      color: simulationActive ? 'text-emerald-400' : 'text-pink-400',
      hoverBorder: simulationActive ? 'hover:border-emerald-500/60' : 'hover:border-pink-500/60',
      action: toggleSimMode,
    },
  ];

  return (
    <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
      {actions.map((act) => {
        const isLoading = loadingKey === act.key;
        const Icon = isLoading ? Loader2 : act.icon;
        return (
          <button
            key={act.key}
            onClick={act.action}
            disabled={loadingKey !== null}
            aria-label={act.label}
            className={`flex items-center gap-3 p-4 bg-slate-900/60 border border-slate-700 rounded-2xl
              transition-all duration-200 ${act.hoverBorder} hover:bg-slate-800
              disabled:opacity-50 disabled:cursor-not-allowed active:scale-95`}
          >
            <Icon
              className={`${act.color} flex-shrink-0 ${isLoading ? 'animate-spin' : ''}`}
              size={22}
            />
            <span className="text-xs font-black uppercase tracking-wider text-slate-200 leading-tight">
              {isLoading ? 'SENDING...' : act.label}
            </span>
          </button>
        );
      })}
    </div>
  );
};

export default QuickActions;