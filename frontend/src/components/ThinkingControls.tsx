import { Brain, Sparkles } from 'lucide-react';
import { useAppStore } from '../lib/store';
import { THINKING_OPTIONS, type ThinkingSetting } from '../lib/thinking';

export function ThinkingLevelPicker({ compact = false }: { compact?: boolean }) {
  const level = useAppStore((s) => s.settings.thinkingLevel);
  const updateSettings = useAppStore((s) => s.updateSettings);

  return (
    <div
      role="radiogroup"
      aria-label="Thinking level"
      className={compact ? 'flex items-center gap-1 w-full' : 'flex items-center gap-1'}
    >
      {THINKING_OPTIONS.map((opt) => {
        const active = level === opt.value;
        return (
          <button
            key={opt.value}
            type="button"
            role="radio"
            aria-checked={active}
            data-testid={`thinking-${opt.value}`}
            title={opt.description}
            onClick={() => updateSettings({ thinkingLevel: opt.value as ThinkingSetting })}
            className="flex-1 px-2 py-1 rounded-md text-[11px] font-medium transition-colors cursor-pointer"
            style={{
              background: active ? 'var(--color-accent-subtle)' : 'transparent',
              color: active ? 'var(--color-accent)' : 'var(--color-text-tertiary)',
              border: `1px solid ${active ? 'var(--color-accent)' : 'var(--color-border)'}`,
            }}
          >
            {opt.short}
          </button>
        );
      })}
    </div>
  );
}

export function SmartModelToggle({ compact = false }: { compact?: boolean }) {
  const smartMode = useAppStore((s) => s.settings.smartMode);
  const updateSettings = useAppStore((s) => s.updateSettings);

  if (!compact) {
    return (
      <button
        type="button"
        role="switch"
        aria-checked={smartMode}
        aria-label="Smart model selection"
        onClick={() => updateSettings({ smartMode: !smartMode })}
        className="relative w-11 h-6 rounded-full transition-colors cursor-pointer"
        style={{ background: smartMode ? 'var(--color-accent)' : 'var(--color-bg-tertiary)' }}
      >
        <span
          className="absolute top-0.5 left-0.5 w-5 h-5 rounded-full transition-transform bg-white"
          style={{
            transform: smartMode ? 'translateX(20px)' : 'translateX(0)',
            boxShadow: '0 1px 3px rgba(0,0,0,0.2)',
          }}
        />
      </button>
    );
  }

  return (
    <button
      type="button"
      role="switch"
      aria-checked={smartMode}
      aria-label="Smart model selection"
      onClick={() => updateSettings({ smartMode: !smartMode })}
      className="flex items-center gap-2 w-full px-2 py-1.5 rounded-lg text-xs transition-colors cursor-pointer"
      style={{
        background: smartMode ? 'var(--color-accent-subtle)' : 'transparent',
        border: `1px solid ${smartMode ? 'var(--color-accent)' : 'var(--color-border)'}`,
        color: smartMode ? 'var(--color-accent)' : 'var(--color-text-tertiary)',
      }}
      title="Automatically pick the best installed model for each task"
    >
      {smartMode ? <Sparkles size={13} /> : <Brain size={13} />}
      <span className="flex-1 text-left font-medium">Smart mode</span>
      <span className="text-[10px]">{smartMode ? 'On' : 'Off'}</span>
    </button>
  );
}
