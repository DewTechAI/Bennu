import { useEffect, useState } from 'react';
import { AlertCircle, CheckCircle2, Download, X } from 'lucide-react';
import { fetchModelPulls, type ModelPullsResponse, type PullJob } from '../../lib/api';

const ACTIVE = new Set(['queued', 'starting', 'pulling']);

function detailOf(job: Partial<PullJob>): string {
  return [
    job.downloaded && job.total ? `${job.downloaded} / ${job.total}` : job.downloaded,
    job.speed,
    job.eta ? `${job.eta} left` : '',
  ]
    .filter(Boolean)
    .join(' · ');
}

function stateLabel(state?: string): string {
  if (state === 'queued') return 'Queued';
  if (state === 'starting') return 'Starting…';
  if (state === 'pulling') return 'Downloading';
  return state || '';
}

/**
 * Sidebar corner download monitor. Polls /v1/ultron/model-pulls and shows a
 * progress bar for every active manual or auto download, plus a dismissible
 * done/error notice for the latest finished job.
 */
export function ModelDownloadCorner() {
  const [data, setData] = useState<ModelPullsResponse | null>(null);
  const [dismissed, setDismissed] = useState<Set<string>>(() => new Set());

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const next = await fetchModelPulls();
        if (!cancelled) setData(next);
      } catch {
        // Backend restarting — keep the last known state.
      }
      if (!cancelled) timer = window.setTimeout(tick, 1500);
    };
    void tick();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, []);

  if (!data) return null;

  const jobs = Array.isArray(data.jobs) ? data.jobs : [];
  const activeJobs = jobs.filter((j) => ACTIVE.has(j.state));

  type ActiveItem = {
    id: string;
    model: string;
    percent: number;
    state: string;
    detail: string;
  };

  const items: ActiveItem[] = activeJobs.map((j) => ({
    id: j.id || j.model,
    model: j.model,
    percent: Math.max(0, Math.min(100, Math.round(j.percent || 0))),
    state: j.state,
    detail: detailOf(j),
  }));

  const auto = data.auto;
  const autoState = auto?.state || '';
  const autoModel = auto?.model || '';
  if (
    auto &&
    ACTIVE.has(autoState) &&
    !auto.deduped &&
    autoModel &&
    !activeJobs.some((j) => j.model.toLowerCase() === autoModel.toLowerCase())
  ) {
    items.push({
      id: `auto-${autoModel}`,
      model: autoModel,
      percent: Math.max(0, Math.min(100, Math.round(auto.percent || 0))),
      state: autoState,
      detail: detailOf(auto),
    });
  }

  const latestFinished = [...jobs]
    .filter((j) => j.state === 'done' || j.state === 'error')
    .sort((a, b) => (b.updated_at || 0) - (a.updated_at || 0))[0];
  const showFinished =
    items.length === 0 &&
    latestFinished &&
    !dismissed.has(latestFinished.id || latestFinished.model);

  if (items.length === 0 && !showFinished) return null;

  const dismiss = (id: string) =>
    setDismissed((prev) => {
      const next = new Set(prev);
      next.add(id);
      return next;
    });

  return (
    <div
      data-testid="sidebar-download-corner"
      className="mx-3 mb-2 flex flex-col gap-1.5"
      aria-live="polite"
    >
      {items.map((item) => (
        <div
          key={item.id}
          data-testid="sidebar-download-progress"
          title={`${stateLabel(item.state)} ${item.model}${item.detail ? ` — ${item.detail}` : ''}`}
          className="rounded-lg px-2.5 py-2"
          style={{
            background: 'var(--color-bg-secondary)',
            border: '1px solid var(--color-accent)',
          }}
        >
          <div className="flex items-center gap-1.5 text-[11px]" style={{ color: 'var(--color-text)' }}>
            <Download size={12} style={{ color: 'var(--color-accent)', flexShrink: 0 }} />
            <span className="truncate flex-1" style={{ fontWeight: 500 }}>{item.model}</span>
            <span className="tabular-nums shrink-0" style={{ color: 'var(--color-accent)' }}>
              {item.state === 'pulling' ? `${item.percent}%` : stateLabel(item.state)}
            </span>
          </div>
          <div
            className="mt-1.5 h-1.5 rounded-full overflow-hidden"
            style={{ background: 'var(--color-border)' }}
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={item.percent}
            aria-label={`Downloading ${item.model}`}
          >
            <div
              style={{
                width: `${item.percent}%`,
                height: '100%',
                background: 'var(--color-accent)',
                transition: 'width .4s ease',
              }}
            />
          </div>
          {item.detail && (
            <div
              className="mt-1 text-[10px] truncate"
              style={{ color: 'var(--color-text-tertiary)' }}
            >
              {item.detail}
            </div>
          )}
        </div>
      ))}

      {showFinished && latestFinished && (
        <div
          data-testid="sidebar-download-done"
          className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[11px]"
          style={{
            background:
              latestFinished.state === 'done'
                ? 'color-mix(in srgb, var(--color-accent) 8%, transparent)'
                : 'color-mix(in srgb, var(--color-error) 8%, transparent)',
            border: `1px solid ${
              latestFinished.state === 'done' ? 'var(--color-accent)' : 'var(--color-error)'
            }`,
            color: 'var(--color-text)',
          }}
          title={latestFinished.message || undefined}
        >
          {latestFinished.state === 'done' ? (
            <CheckCircle2 size={12} style={{ color: 'var(--color-accent)', flexShrink: 0 }} />
          ) : (
            <AlertCircle size={12} style={{ color: 'var(--color-error)', flexShrink: 0 }} />
          )}
          <span className="truncate flex-1">
            {latestFinished.state === 'done'
              ? `${latestFinished.model} installed`
              : `${latestFinished.model} failed`}
          </span>
          <button
            type="button"
            onClick={() => dismiss(latestFinished.id || latestFinished.model)}
            aria-label="Dismiss download notice"
            className="p-0.5 rounded cursor-pointer"
            style={{ color: 'var(--color-text-tertiary)', background: 'transparent', border: 'none' }}
          >
            <X size={11} />
          </button>
        </div>
      )}
    </div>
  );
}
