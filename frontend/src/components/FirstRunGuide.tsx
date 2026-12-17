import { useCallback, useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router';
import {
  ArrowLeft,
  ArrowRight,
  AudioLines,
  BarChart3,
  BookOpen,
  Bot,
  Check,
  CheckCircle2,
  Cloud,
  Command,
  Cpu,
  Database,
  LayoutGrid,
  Lock,
  MessageSquare,
  Mic,
  ScrollText,
  Settings,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import { useAppStore } from '../lib/store';
import { authHeaders } from '../lib/api';

interface GuidePoint {
  icon: LucideIcon;
  title: string;
  body: string;
}

interface GuideAction {
  label: string;
  icon: LucideIcon;
}

interface GuideStep {
  id: string;
  label: string;
  icon: LucideIcon;
  title: string;
  lead: string;
  points: GuidePoint[];
  action?: GuideAction;
  footnote?: string;
}

export function FirstRunGuide() {
  const navigate = useNavigate();
  const setGuideOpen = useAppStore((s) => s.setGuideOpen);
  const setCommandPaletteOpen = useAppStore((s) => s.setCommandPaletteOpen);
  const selectedModel = useAppStore((s) => s.selectedModel);
  const serverModel = useAppStore((s) => s.serverInfo?.model || '');
  const models = useAppStore((s) => s.models);
  const [step, setStep] = useState(0);
  const [name, setName] = useState('Bennu');
  useEffect(() => {
    const load = () =>
      fetch('/v1/ultron/settings', { headers: authHeaders() })
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => d?.name && setName(d.name))
        .catch(() => undefined);
    void load();
    const onChange = (e: Event) => {
      const d = (e as CustomEvent).detail;
      if (d?.name) setName(d.name);
    };
    window.addEventListener('ultron-prefs-changed', onChange);
    return () => window.removeEventListener('ultron-prefs-changed', onChange);
  }, []);

  const close = useCallback(() => setGuideOpen(false), [setGuideOpen]);

  const openModelPicker = useCallback(() => {
    close();
    navigate('/');
    setCommandPaletteOpen(true);
  }, [close, navigate, setCommandPaletteOpen]);

  const openVoiceMode = useCallback(() => {
    close();
    navigate('/?voice=1');
  }, [close, navigate]);

  const startChatting = useCallback(() => {
    close();
    navigate('/');
  }, [close, navigate]);

  const activeModel = selectedModel || serverModel || 'No model selected yet';
  const modelCountText =
    models.length === 0
      ? 'Models load automatically when the hub starts'
      : `${models.length} model${models.length === 1 ? '' : 's'} available in the model picker`;

  const steps: GuideStep[] = useMemo(
    () => [
      {
        id: 'welcome',
        label: 'Welcome',
        icon: Sparkles,
        title: `Welcome to ${name}`,
        lead: 'Your private AI hub — chat, tools, agents, and voice, running on this laptop.',
        points: [
          {
            icon: Sparkles,
            title: 'Local-first',
            body: 'Local models run through Ollama on your machine. Conversations and settings stay in this browser profile — nothing leaves the laptop unless you connect a cloud model yourself.',
          },
          {
            icon: ShieldCheck,
            title: 'You stay in control',
            body: 'Anything that runs code, deletes files, sends messages, or changes power asks for your approval first. Pending requests show up in the approval bell at the top.',
          },
          {
            icon: CheckCircle2,
            title: 'Right now',
            body: `Active model: ${activeModel}. ${modelCountText}.`,
          },
        ],
        footnote: 'This guide takes about a minute. Press Esc to skip — you can reopen it any time from the sidebar.',
      },
      {
        id: 'chat',
        label: 'Chat',
        icon: MessageSquare,
        title: 'Chat & tools',
        lead: `Type a question, pick the right model, and let ${name} call tools when they help.`,
        points: [
          {
            icon: Command,
            title: 'Pick a model first',
            body: 'Press Ctrl+K (⌘K on Mac) or click the model badge at the top of the sidebar. The picker switches models and refreshes installed models every time it opens.',
          },
          {
            icon: MessageSquare,
            title: 'Type or talk',
            body: 'Write in the box at the bottom and press Enter to send. The mic button opens the animated voice bubble in Chat, and the paperclip attaches files to your message.',
          },
          {
            icon: LayoutGrid,
            title: 'Tools & Deep Research',
            body: 'Toggle Deep Research to search your connected data sources and cite what it finds. Tool calls and results appear inline in the conversation.',
          },
          {
            icon: ShieldCheck,
            title: 'Approval gates',
            body: `Risky tool calls pause and wait for your OK before anything runs. You can review exactly what ${name} wants to do before approving.`,
          },
        ],
      },
      {
        id: 'models',
        label: 'Models',
        icon: Cpu,
        title: 'Local & cloud models',
        lead: 'Run Ollama models locally, or bring your own cloud key for bigger models.',
        points: [
          {
            icon: Cpu,
            title: 'Automatic local downloads',
            body: 'Missing default local models are downloaded in the background when the hub starts. Watch progress in the strip under the header — it shows the real model name, size, speed, and ETA.',
          },
          {
            icon: Cloud,
            title: 'OpenRouter & cloud APIs',
            body: 'Open the Cloud Models tab in the model picker or Settings → API Keys. Keys are saved locally on this machine (cloud-keys.env, owner-only permissions) and are only sent to the provider you choose.',
          },
          {
            icon: Sparkles,
            title: 'Live OpenRouter catalog',
            body: 'Search hundreds of models with pricing, context length, and free badges. Pick openrouter/auto to let OpenRouter choose the best model, or select any provider/model directly.',
          },
        ],
        action: { label: 'Open model picker', icon: Command },
      },
      {
        id: 'voice',
        label: 'Voice',
        icon: AudioLines,
        title: 'Voice Mode',
        lead: 'An animated voice sphere appears inside Chat, listens, thinks, and talks back.',
        points: [
          {
            icon: AudioLines,
            title: 'The voice bubble',
            body: 'Press the mic button in Chat. The animated sphere rises in place of the text bar while your conversation stays visible above it.',
          },
          {
            icon: Mic,
            title: 'Wake word & Space',
            body: `Tap the sphere or press Space to pause or resume listening. Say “${name} …” to give a command. Your mic pauses automatically when you switch tabs and resumes when you return.`,
          },
          {
            icon: Lock,
            title: 'Voiceprint & approvals',
            body: `Optionally teach ${name} your voice during its setup tour so it only obeys you. Destructive or outgoing actions still wait for your spoken or clicked confirmation.`,
          },
        ],
        action: { label: 'Open Voice Mode', icon: AudioLines },
      },
      {
        id: 'workspace',
        label: 'Workspace',
        icon: LayoutGrid,
        title: 'Find your way around',
        lead: 'Everything else lives in the sidebar — one click away.',
        points: [
          {
            icon: BarChart3,
            title: 'Dashboard',
            body: 'Usage, token usage, energy, and cost savings over time.',
          },
          {
            icon: Database,
            title: 'Data Sources',
            body: 'Connect Gmail, Calendar, and other connectors for research and tools.',
          },
          {
            icon: Bot,
            title: 'Agents',
            body: 'Managed agents and scheduled tasks, with a live event stream.',
          },
          {
            icon: ScrollText,
            title: 'Logs',
            body: 'Tool calls, agent events, and server activity in one place.',
          },
          {
            icon: Settings,
            title: 'Settings',
            body: 'Theme, font size, time zone, default model, voice options, and API keys.',
          },
          {
            icon: Command,
            title: 'Shortcuts',
            body: 'Ctrl/⌘+K opens the model picker. Ctrl/⌘+I toggles the system panel. The sidebar theme button cycles light, dark, and system.',
          },
        ],
      },
      {
        id: 'ready',
        label: 'Ready',
        icon: ShieldCheck,
        title: 'Private by default — you are ready',
        lead: 'Everything is set up. Here is what to remember before you dive in.',
        points: [
          {
            icon: ShieldCheck,
            title: 'Private by default',
            body: 'Chats, settings, and the guide flag stay in this browser’s local storage. No cloud is used unless you add a key yourself.',
          },
          {
            icon: Lock,
            title: 'Secrets stay local',
            body: 'API keys are stored in ~/.openjarvis/cloud-keys.env with owner-only permissions. The UI only ever shows whether a key is set, never the key itself.',
          },
          {
            icon: BookOpen,
            title: 'Reopen any time',
            body: 'Click Guide in the sidebar to replay this tour at any time.',
          },
        ],
        footnote: 'Press Esc at any time to close this guide.',
        action: { label: 'Start chatting', icon: MessageSquare },
      },
    ],
    [activeModel, modelCountText, name],
  );

  const total = steps.length;
  const current = steps[step];
  const isLast = step === total - 1;
  const StepIcon = current.icon;
  const ActionIcon = current.action?.icon;

  const next = useCallback(() => {
    setStep((s) => Math.min(total - 1, s + 1));
  }, [total]);
  const back = useCallback(() => {
    setStep((s) => Math.max(0, s - 1));
  }, []);

  const runAction = useCallback(
    (action: GuideAction) => {
      if (current.id === 'models') openModelPicker();
      else if (current.id === 'voice') openVoiceMode();
      else if (current.id === 'ready') startChatting();
      else void action;
    },
    [current.id, openModelPicker, openVoiceMode, startChatting],
  );

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const typing =
        !!target &&
        (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable);
      if (e.key === 'Escape') {
        e.preventDefault();
        close();
      } else if (!typing && e.key === 'ArrowRight') {
        e.preventDefault();
        next();
      } else if (!typing && e.key === 'ArrowLeft') {
        e.preventDefault();
        back();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [close, next, back]);

  return (
    <div
      className="fixed inset-0 z-[70] flex items-center justify-center p-3 sm:p-6"
      style={{ background: 'rgba(0,0,0,0.55)', backdropFilter: 'blur(8px)' }}
      onClick={(event) => {
        if (event.target === event.currentTarget) close();
      }}
      data-testid="first-run-guide"
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="first-run-guide-title"
        className="w-full max-w-3xl max-h-[92dvh] rounded-2xl overflow-hidden flex flex-col sm:flex-row"
        style={{
          background: 'var(--color-bg)',
          border: '1px solid var(--color-border)',
          boxShadow: '0 24px 80px rgba(0,0,0,0.35)',
        }}
      >
        {/* Step rail (desktop) */}
        <aside
          className="hidden sm:flex sm:flex-col shrink-0 w-52 p-5 gap-1"
          style={{
            background: 'var(--color-bg-secondary)',
            borderRight: '1px solid var(--color-border)',
          }}
        >
          <div className="flex items-center gap-2 mb-5 px-1">
            <div
              className="w-8 h-8 rounded-lg flex items-center justify-center shrink-0"
              style={{ background: 'var(--color-accent-subtle)', color: 'var(--color-accent)' }}
            >
              <Sparkles size={16} />
            </div>
            <div className="min-w-0">
              <div className="text-sm font-semibold leading-tight" style={{ color: 'var(--color-text)' }}>
                {name} Guide
              </div>
              <div className="text-[11px]" style={{ color: 'var(--color-text-tertiary)' }}>
                {step + 1} of {total}
              </div>
            </div>
          </div>
          <ol className="flex flex-col gap-0.5">
            {steps.map((s, index) => {
              const Icon = s.icon;
              const active = index === step;
              const done = index < step;
              return (
                <li key={s.id}>
                  <button
                    type="button"
                    onClick={() => setStep(index)}
                    aria-current={active ? 'step' : undefined}
                    className="flex items-center gap-2.5 w-full px-2.5 py-2 rounded-lg text-left text-xs transition-colors cursor-pointer"
                    style={{
                      background: active ? 'var(--color-accent-subtle)' : 'transparent',
                      color: active
                        ? 'var(--color-text)'
                        : done
                          ? 'var(--color-text-secondary)'
                          : 'var(--color-text-tertiary)',
                      fontWeight: active ? 600 : 400,
                    }}
                  >
                    <span
                      className="w-5 h-5 rounded-full flex items-center justify-center shrink-0"
                      style={{
                        background: active || done ? 'var(--color-accent)' : 'var(--color-bg-tertiary)',
                        color: active || done ? 'var(--color-on-accent)' : 'var(--color-text-tertiary)',
                      }}
                    >
                      {done ? <Check size={12} /> : <Icon size={12} />}
                    </span>
                    {s.label}
                  </button>
                </li>
              );
            })}
          </ol>
          <div className="mt-auto pt-4 px-1">
            <div
              className="h-1 rounded-full overflow-hidden"
              style={{ background: 'var(--color-bg-tertiary)' }}
            >
              <div
                className="h-full rounded-full transition-all duration-300"
                style={{
                  width: `${((step + 1) / total) * 100}%`,
                  background: 'var(--color-accent)',
                }}
              />
            </div>
          </div>
        </aside>

        {/* Content */}
        <section className="flex flex-col flex-1 min-w-0 min-h-0">
          {/* Mobile header */}
          <div
            className="flex items-center gap-2 px-4 pt-4 sm:hidden"
            style={{ color: 'var(--color-text-tertiary)' }}
          >
            <Sparkles size={14} style={{ color: 'var(--color-accent)' }} />
            <span className="text-[11px] font-medium uppercase tracking-wide">
              {name} Guide
            </span>
            <span className="text-[11px] ml-auto">{step + 1} / {total}</span>
          </div>
          <div className="flex gap-1 px-4 pt-2 sm:hidden">
            {steps.map((s, index) => (
              <span
                key={s.id}
                className="h-1 flex-1 rounded-full transition-colors"
                style={{
                  background:
                    index <= step ? 'var(--color-accent)' : 'var(--color-bg-tertiary)',
                  opacity: index === step ? 1 : 0.7,
                }}
              />
            ))}
          </div>

          <div className="relative flex-1 overflow-y-auto p-5 sm:p-7">
            <button
              type="button"
              aria-label="Close guide"
              onClick={close}
              className="absolute right-3 top-3 p-1.5 rounded-lg cursor-pointer"
              style={{ color: 'var(--color-text-tertiary)' }}
              onMouseEnter={(e) => (e.currentTarget.style.background = 'var(--color-bg-tertiary)')}
              onMouseLeave={(e) => (e.currentTarget.style.background = 'transparent')}
            >
              <X size={16} />
            </button>

            <div className="flex items-center gap-3 mb-4 pr-8">
              <div
                className="w-11 h-11 rounded-xl flex items-center justify-center shrink-0"
                style={{
                  background: 'var(--color-accent-subtle)',
                  color: 'var(--color-accent)',
                }}
              >
                <StepIcon size={22} />
              </div>
              <div className="min-w-0">
                <div
                  className="text-[11px] font-medium uppercase tracking-wider"
                  style={{ color: 'var(--color-text-tertiary)' }}
                >
                  Step {step + 1} of {total} · {current.label}
                </div>
                <h2
                  id="first-run-guide-title"
                  className="text-xl sm:text-2xl font-semibold leading-tight"
                  style={{ color: 'var(--color-text)' }}
                >
                  {current.title}
                </h2>
              </div>
            </div>

            <p
              className="text-sm leading-relaxed mb-5"
              style={{ color: 'var(--color-text-secondary)' }}
            >
              {current.lead}
            </p>

            <div className="flex flex-col gap-2.5">
              {current.points.map((point) => {
                const Icon = point.icon;
                return (
                  <div
                    key={point.title}
                    className="flex items-start gap-3 rounded-xl px-3.5 py-3"
                    style={{
                      background: 'var(--color-surface)',
                      border: '1px solid var(--color-border)',
                    }}
                  >
                    <div
                      className="w-7 h-7 rounded-lg flex items-center justify-center shrink-0 mt-0.5"
                      style={{
                        background: 'var(--color-bg-tertiary)',
                        color: 'var(--color-accent)',
                      }}
                    >
                      <Icon size={14} />
                    </div>
                    <div className="min-w-0">
                      <div
                        className="text-[13px] font-medium mb-0.5"
                        style={{ color: 'var(--color-text)' }}
                      >
                        {point.title}
                      </div>
                      <div
                        className="text-xs leading-relaxed"
                        style={{ color: 'var(--color-text-secondary)' }}
                      >
                        {point.body}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>

            {current.action && ActionIcon && (
              <button
                type="button"
                onClick={() => runAction(current.action!)}
                className="mt-4 inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-sm font-medium transition-opacity cursor-pointer"
                style={{
                  background: 'var(--color-accent)',
                  color: 'var(--color-on-accent)',
                }}
                onMouseEnter={(e) => (e.currentTarget.style.opacity = '0.9')}
                onMouseLeave={(e) => (e.currentTarget.style.opacity = '1')}
              >
                <ActionIcon size={16} />
                {current.action.label}
              </button>
            )}

            {current.footnote && (
              <p
                className="text-[11px] leading-relaxed mt-4"
                style={{ color: 'var(--color-text-tertiary)' }}
              >
                {current.footnote}
              </p>
            )}
          </div>

          {/* Footer */}
          <div
            className="flex items-center gap-2 px-4 sm:px-6 py-3.5 shrink-0"
            style={{ borderTop: '1px solid var(--color-border)', background: 'var(--color-surface)' }}
          >
            <button
              type="button"
              onClick={close}
              className="text-xs px-2 py-2 rounded-lg cursor-pointer"
              style={{ color: 'var(--color-text-tertiary)' }}
              onMouseEnter={(e) => (e.currentTarget.style.color = 'var(--color-text-secondary)')}
              onMouseLeave={(e) => (e.currentTarget.style.color = 'var(--color-text-tertiary)')}
            >
              Skip guide
            </button>
            <div className="flex-1" />
            {step > 0 && (
              <button
                type="button"
                onClick={back}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium cursor-pointer"
                style={{
                  background: 'var(--color-bg-secondary)',
                  color: 'var(--color-text-secondary)',
                  border: '1px solid var(--color-border)',
                }}
              >
                <ArrowLeft size={14} />
                Back
              </button>
            )}
            {isLast ? (
              <button
                type="button"
                onClick={close}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-medium cursor-pointer transition-opacity"
                style={{ background: 'var(--color-accent)', color: 'var(--color-on-accent)' }}
                autoFocus
              >
                <Check size={14} />
                Finish
              </button>
            ) : (
              <button
                type="button"
                onClick={next}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-medium cursor-pointer transition-opacity"
                style={{ background: 'var(--color-accent)', color: 'var(--color-on-accent)' }}
                autoFocus
              >
                Next
                <ArrowRight size={14} />
              </button>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
