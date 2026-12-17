import { useEffect, useState } from 'react';
import type { MouseEvent } from 'react';
import { CheckCircle2, Download, X } from 'lucide-react';
import { apiFetch } from '../lib/api';

type PullState = 'idle' | 'starting' | 'pulling' | 'done' | 'error';

type PullStatus = {
  model: string;
  state: PullState;
  installed: boolean;
  percent: number;
  downloaded?: string;
  total?: string;
  speed?: string;
  eta?: string;
  message?: string;
};

const dismissedKey = (model: string) => `ultron-model-ready-dismissed:${model}`;

function useModelPull(): PullStatus | null {
  const [status, setStatus] = useState<PullStatus | null>(null);
  useEffect(() => {
    let cancelled = false;
    const tick = async () => {
      try {
        const r = await apiFetch('/v1/ultron/model-pull');
        if (!r.ok) return;
        const data = (await r.json()) as PullStatus;
        if (!cancelled) setStatus(data);
      } catch {
        // Backend restarting — keep the last known state.
      }
    };
    void tick();
    const id = window.setInterval(tick, 2500);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, []);
  return status;
}

/**
 * Background local-model download progress (GET /v1/ultron/model-pull).
 * `banner` renders a full-width strip under the layout header (all app pages);
 * `compact` renders a small pill for the Ultron voice screen header.
 * Hidden when idle; shows a dismissible "ready" note once installed.
 */
export function ModelPullStatus({ variant = 'banner' }: { variant?: 'banner' | 'compact' }) {
  const status = useModelPull();
  const [dismissed, setDismissed] = useState(false);

  if (!status || status.state === 'idle') return null;
  if (status.state === 'done') {
    if (dismissed) return null;
    try {
      if (localStorage.getItem(dismissedKey(status.model))) return null;
    } catch {
      // storage unavailable — just show it
    }
  }

  const isDone = status.state === 'done';
  const isError = status.state === 'error';
  const isActive = status.state === 'pulling' || status.state === 'starting';
  const showDismiss = isDone || isError;

  const dismiss = (e: MouseEvent) => {
    e.stopPropagation();
    if (isDone) {
      try {
        localStorage.setItem(dismissedKey(status.model), '1');
      } catch {
        // ignore
      }
    }
    setDismissed(true);
  };

  const detail = [
    status.downloaded && status.total
      ? `${status.downloaded} / ${status.total}`
      : status.downloaded,
    status.speed,
    status.eta ? `${status.eta} left` : '',
  ]
    .filter(Boolean)
    .join(' · ');

  if (variant === 'compact') {
    return (
      <div
        className="flex items-center gap-2 rounded-lg px-2.5 py-1.5"
        title={
          isDone
            ? `${status.model} is installed`
            : isError
              ? status.message || 'Download failed'
              : `Downloading ${status.model}${detail ? ` — ${detail}` : ''}`
        }
        style={{
          border: '1px solid var(--line, rgba(255,255,255,.15))',
          background: 'var(--panel, rgba(255,255,255,.04))',
          color: 'var(--text, inherit)',
          fontFamily: '"Cascadia Mono", Consolas, ui-monospace, monospace',
          minWidth: 148,
          maxWidth: 280,
        }}
      >
        {isDone ? (
          <>
            <CheckCircle2 size={14} color="var(--acc, #38bdf8)" style={{ flexShrink: 0 }} />
            <span className="text-xs truncate" style={{ letterSpacing: '.04em' }}>
              {status.model} ready
            </span>
            <button
              onClick={dismiss}
              aria-label="Dismiss model ready notice"
              style={{ marginLeft: 'auto', color: 'var(--muted, inherit)', background: 'transparent', border: 'none', cursor: 'pointer', display: 'grid', placeItems: 'center' }}
            >
              <X size={12} />
            </button>
          </>
        ) : isError ? (
          <>
            <span className="text-xs truncate" style={{ color: '#f87171' }}>
              Download failed
            </span>
            <button
              onClick={dismiss}
              aria-label="Dismiss download error"
              style={{ marginLeft: 'auto', color: 'var(--muted, inherit)', background: 'transparent', border: 'none', cursor: 'pointer', display: 'grid', placeItems: 'center' }}
            >
              <X size={12} />
            </button>
          </>
        ) : (
          <>
            <Download size={14} color="var(--acc, #38bdf8)" style={{ flexShrink: 0 }} />
            <div className="flex-1 flex flex-col gap-1 min-w-0">
              <div className="flex items-center justify-between gap-2 text-[11px]" style={{ letterSpacing: '.04em' }}>
                <span className="truncate">{status.model}</span>
                <span>{status.percent}%</span>
              </div>
              <div className="h-1 rounded-full overflow-hidden" style={{ background: 'var(--line, rgba(255,255,255,.15))' }}>
                <div
                  style={{
                    width: `${status.percent}%`,
                    height: '100%',
                    background: 'var(--acc, #38bdf8)',
                    transition: 'width .4s ease',
                  }}
                />
              </div>
              {(isActive || status.downloaded) && detail && (
                <div className="text-[10px] truncate" style={{ color: 'var(--muted, inherit)', opacity: 0.85 }}>
                  {[status.eta ? `${status.eta} left` : '', status.speed].filter(Boolean).join(' · ') || detail}
                </div>
              )}
            </div>
          </>
        )}
      </div>
    );
  }

  if (isDone || isError) {
    return (
      <div
        className="flex items-center gap-3 px-4 py-2 text-sm shrink-0"
        style={{
          background: isDone
            ? 'color-mix(in srgb, var(--color-accent) 8%, transparent)'
            : 'color-mix(in srgb, var(--color-error) 8%, transparent)',
          borderBottom: isDone
            ? '1px solid color-mix(in srgb, var(--color-accent) 15%, transparent)'
            : '1px solid color-mix(in srgb, var(--color-error) 15%, transparent)',
          color: 'var(--color-text)',
        }}
      >
        {isDone ? (
          <CheckCircle2 size={16} style={{ color: 'var(--color-accent)', flexShrink: 0 }} />
        ) : (
          <X size={16} style={{ color: 'var(--color-error)', flexShrink: 0 }} />
        )}
        <span>
          {isDone
            ? `${status.model} is ready — local answers just got upgraded`
            : `Model download failed${status.message ? `: ${status.message}` : ''}`}
        </span>
        {showDismiss && (
          <button
            onClick={dismiss}
            className="p-1 rounded cursor-pointer ml-auto shrink-0"
            aria-label="Dismiss model download status"
            style={{ color: 'var(--color-text-tertiary)', background: 'transparent', border: 'none' }}
          >
            <X size={14} />
          </button>
        )}
      </div>
    );
  }

  return (
    <div
      className="flex items-center gap-3 px-4 py-2 text-sm shrink-0"
      style={{
        background: 'color-mix(in srgb, var(--color-accent) 8%, transparent)',
        borderBottom: '1px solid color-mix(in srgb, var(--color-accent) 15%, transparent)',
        color: 'var(--color-text)',
      }}
    >
      <Download size={16} style={{ color: 'var(--color-accent)', flexShrink: 0 }} />
      <span className="shrink-0">
        Downloading <b>{status.model}</b>
      </span>
      <div
        className="flex-1 h-1.5 rounded-full overflow-hidden"
        style={{ background: 'var(--color-border)', minWidth: 60 }}
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={status.percent}
        aria-label={`Downloading ${status.model}`}
      >
        <div
          style={{
            width: `${status.percent}%`,
            height: '100%',
            background: 'var(--color-accent)',
            transition: 'width .4s ease',
          }}
        />
      </div>
      <span className="shrink-0 tabular-nums">{status.percent}%</span>
      {detail && (
        <span
          className="hidden sm:inline text-xs shrink-0"
          style={{ color: 'var(--color-text-tertiary)' }}
        >
          {detail}
        </span>
      )}
    </div>
  );
}
