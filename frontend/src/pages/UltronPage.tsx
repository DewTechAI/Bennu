import { useCallback, useEffect, useRef, useState } from 'react';
import { Mic, MicOff, SlidersHorizontal, Square, X } from 'lucide-react';
import { authHeaders, synthesizeSpeech, transcribeAudio } from '../lib/api';
import { generateId, useAppStore } from '../lib/store';
import { streamChat } from '../lib/sse';
import { useTtsStore } from '../lib/tts';
import { needsDesktopBrain, ownsVoiceReply, spokenVoiceText, voiceHistory, voiceModel } from '../lib/voiceChat';
import { pickSmartModel } from '../lib/smartModel';
import { resolveThinking } from '../lib/thinking';
import type { TokenUsage, ToolCallInfo } from '../types';
import { VoiceOrb, VOICE_ORB_CSS, ORB_THEMES, ORB_THEME_ORDER, type OrbThemeKey } from '../components/VoiceOrb';
import { UltronTour, VOICE } from '../components/UltronTour';
import { computerTaskText } from '../lib/computerTasks';
import { runComputerTaskInBackground } from '../lib/computerRunner';
import { splitStatusFrames, type Effort, type OrbEvent } from '../lib/orbStates';

/**
 * Inline voice mode — an animated liquid-glass sphere inside Chat.
 * Loop: listen -> transcribe -> reply in the active Chat conversation -> speak.
 * The microphone, model and playback states drive the sphere. Legacy /ultron
 * URLs redirect to Chat with the same voice engine already listening.
 */


type Phase = 'idle' | 'listening' | 'thinking' | 'speaking';
type Look = 'orb' | 'humanoid';
type Line = { role: 'user' | 'ultron' | 'system'; text: string; meta?: string };

const ACCENTS = {
  ultron: { label: 'Bennu red', c: '#ff2a1f' },
  neon: { label: 'Neon blue', c: '#2f9bff' },
  arc: { label: 'Arc cyan', c: '#3ee6ff' },
  crimson: { label: 'Crimson', c: '#ff4d5e' },
  gold: { label: 'Gold', c: '#ffc247' },
  emerald: { label: 'Emerald', c: '#3dffa8' },
  violet: { label: 'Violet', c: '#b388ff' },
} as const;
type Accent = keyof typeof ACCENTS;

const KOKORO_VOICES = [
  ['bm_george', 'George — British male'],
  ['bm_lewis', 'Lewis — British male'],
  ['bf_emma', 'Emma — British female'],
  ['bf_isabella', 'Isabella — British female'],
  ['am_adam', 'Adam — American male'],
  ['am_michael', 'Michael — American male'],
  ['af_heart', 'Heart — American female'],
  ['af_bella', 'Bella — American female'],
] as const;

type Settings = {
  accent: Accent;
  ears: 'browser' | 'whisper'; // browser = Edge/Chrome cloud recognition, live + fast
  lang: 'en-IN' | 'en-GB' | 'en-US' | 'hi-IN';
  engine: 'ultron' | 'browser' | 'kokoro';
  browserVoice: string; // '' = best British voice available
  kokoroVoice: string;
  rate: number;
  replyStyle: 'short' | 'detailed';
  callMe: string;
  creator: string; // used only on this PC, never sent to the cloud model
  wakeWord: boolean;
  sensitivity: number; // 1 (noisy room) .. 5 (quiet room)
  pauseMs: number; // silence that ends your sentence
  bargeIn: boolean; // talking while Ultron speaks interrupts it
  orb: 'neural' | 'classic'; // neural = v3 particle orb (WebGL), classic = filament web
  orbTheme: OrbThemeKey;
  orbBlur: number;
  orbSpeed: number;
  orbSize: number;
  orbGlow: number;
};

const DEFAULTS: Settings = {
  accent: 'ultron',
  ears: 'browser',
  lang: 'en-IN',
  engine: 'ultron',
  browserVoice: '',
  kokoroVoice: 'bm_george',
  rate: 1.05,
  replyStyle: 'short',
  callMe: 'sir',
  creator: '',
  wakeWord: false,
  sensitivity: 3,
  pauseMs: 1600,
  bargeIn: true,
  orb: 'neural',
  orbTheme: 'aurora',
  orbBlur: 44,
  orbSpeed: 1,
  orbSize: 252,
  orbGlow: 1,
};

const ONSET_MS = 120;
const MAX_UTTERANCE_MS = 20000;
const IDLE_RECORDER_RESET_MS = 12000;
const FOLLOW_UP_MS = 30000; // wake word needed again after 30 s of quiet
// Saying just one of these while the assistant talks stops it, with no reply.
const LEARN_VOICE = /\b(learn|train on|record|set up|remember) my voice\b/i;
function stopWords(name: string): RegExp {
  const custom = (name || 'Bennu').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(
    `^\\s*(ok(ay)?\\s+)?((ultron|${custom})\\s+)?(stop|wait|hold on|enough|shut up|quiet|ruko|bas|chup)\\b[\\s.!,]*((ultron|${custom}|please))?[\\s.!]*$`,
    'i',
  );
}
function wakeRegex(name: string): RegExp {
  const n = (name || 'Bennu').trim() || 'Bennu';
  if (/^ultron$/i.test(n)) {
    // fuzzy list of how speech-to-text tends to mishear "Ultron".
    return /\b(ultron|ultrons|ultran|altron|alltron|all tron|ul tron|ultra on)\b/i;
  }
  return new RegExp(`\\b(${n.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})\\b`, 'i');
}
function spacedBrand(name: string): string {
  const n = (name || 'Bennu').trim() || 'Bennu';
  const letters = n.replace(/\s+/g, '').toUpperCase().split('');
  return letters.every((c) => /[A-Z0-9]/.test(c)) ? letters.join('·') : n.toUpperCase();
}
const THRESHOLDS = [0.035, 0.026, 0.018, 0.012, 0.008];

type Ring = { buf: Float32Array; pos: number; rate: number; stop: () => void };

/** Ask the server whether samples [from, to) of the ring are the owner talking.
 * Raw 16-bit PCM, no encoding: the check takes ~0.3 s. Fails open. */
async function isOwnerVoice(ring: Ring, from: number, to: number): Promise<boolean> {
  const n = Math.min(Math.max(0, Math.floor(to - from)), ring.buf.length);
  if (n < ring.rate * 0.8) return true; // too short to judge
  const pcm = new Int16Array(n);
  for (let i = 0; i < n; i++) {
    const v = ring.buf[(Math.floor(from) + i) % ring.buf.length];
    pcm[i] = Math.max(-1, Math.min(1, v)) * 32767;
  }
  try {
    const r = await fetch(`/v1/ultron/voice/check?rate=${ring.rate}`, {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/octet-stream' }),
      body: pcm,
    });
    const d = await r.json();
    console.info('[ultron] voice check', d.score);
    return d.owner !== false;
  } catch {
    return true;
  }
}

function loadSettings(): Settings {
  try {
    const saved = JSON.parse(localStorage.getItem('ultron.settings') || '{}');
    // Ultron -> Ultron: move old saved settings onto Ultron's voice and colour once.
    if (saved.ultron !== 2) Object.assign(saved, { ultron: 2, engine: 'ultron', accent: 'ultron' });
    // An older build saved the humanoid as an orb style; it is a separate look now.
    if (saved.orb !== 'neural' && saved.orb !== 'classic') delete saved.orb;
    // Keep orb fine-tuning values sane if localStorage was edited or is from an older build.
    const num = (v: unknown, fallback: number, min: number, max: number) =>
      typeof v === 'number' && Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : fallback;
    if (!ORB_THEMES[saved.orbTheme as OrbThemeKey]) saved.orbTheme = DEFAULTS.orbTheme;
    saved.orbBlur = num(saved.orbBlur, DEFAULTS.orbBlur, 18, 90);
    saved.orbSpeed = num(saved.orbSpeed, DEFAULTS.orbSpeed, 0.2, 2.6);
    saved.orbSize = num(saved.orbSize, DEFAULTS.orbSize, 160, 340);
    saved.orbGlow = num(saved.orbGlow, DEFAULTS.orbGlow, 0.3, 1.6);
    return { ...DEFAULTS, ...saved };
  } catch {
    return DEFAULTS;
  }
}

function systemPrompt(s: Settings, name = 'Bennu'): string {
  const length =
    s.replyStyle === 'short'
      ? 'Reply in one to three short spoken sentences.'
      : 'Reply thoroughly but conversationally, in short spoken sentences.';
  const language =
    s.lang === 'hi-IN'
      ? 'Reply in simple spoken Hindi written in Devanagari script (keep English tech words in Latin letters).'
      : 'Always reply in English, even if the user mixes in Hindi words.';
  return (
    `Your name is ${name}: a calm, confident, precise and highly capable personal AI assistant. You are speaking out loud. ` +
    'Never call yourself Nemotron, Qwen, Gemma or any model name, and never mention NVIDIA, Google or who trained you. ' +
    `If asked who you are or who made you, say exactly: I am ${name}, an Artificial Intelligence created by your creator. ` +
    'Speech-to-text can mishear; if a request looks garbled, briefly ask the user to repeat it. ' +
    `${language} ${length} Prefer plain spoken prose. If asked for code, return complete runnable code in a fenced block; it is saved in the shared Chat, not read aloud. Never use emoji. ` +
    (s.callMe ? `Address the user as "${s.callMe}" occasionally. ` : '') +
    `The current time is ${new Date().toLocaleString()}.`
  );
}

function cleanForSpeech(text: string, creator = '', name = 'Bennu'): string {
  const by = creator ? `created by ${creator}` : 'created by my creator';
  const self = name || 'Bennu';
  return text
    .replace(/<think>[\s\S]*?(<\/think>|$)/g, '')
    // ponytail: Nemotron ignores persona prompts (verified against NVIDIA's API
    // directly), so rename it in the output. Swap models if this ever leaks.
    .replace(/\b(a |an )?(large )?language model (called |named )?Nemotron\b/gi, () => self)
    .replace(/\bNemotron\b/gi, () => self)
    .replace(/\b(a |an )?(large )?language model\b/gi, 'an Artificial Intelligence')
    .replace(/\b(trained|created|made|developed|built) by (the )?(researchers |team )?(from |at )?NVIDIA( researchers| team)?/gi, by)
    // Creator name is applied here, on this PC only; the cloud model never sees it.
    .replace(/\b(created |made |built )?by (your|my|the user's) creator\b/gi, by)
    .replace(/\bbuilt on Ultron\b/gi, by)
    .replace(/\bUltron\b/g, () => self)
    .replace(/[*_#`>~]/g, '')
    .replace(/\[(.*?)\]\(.*?\)/g, '$1')
    .replace(/\s+/g, ' ')
    .trim();
}

/** Ultron's voice from the local server (deep neural voice + metallic effect). */
async function ultronSpeech(text: string, signal?: AbortSignal): Promise<Blob> {
  const r = await fetch('/v1/ultron/speak', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ text: text.slice(0, 1500) }),
    signal,
  });
  if (!r.ok) throw new Error(`voice ${r.status}`);
  return r.blob();
}

function pickBrowserVoice(name: string): SpeechSynthesisVoice | undefined {
  const voices = speechSynthesis.getVoices();
  if (name) return voices.find((v) => v.name === name);
  // Edge ships natural neural voices; prefer a British male, then any en-GB.
  return (
    voices.find((v) => /Ryan.*Natural|Thomas.*Natural/i.test(v.name)) ||
    voices.find((v) => /en-GB/i.test(v.lang) && /Natural/i.test(v.name)) ||
    voices.find((v) => /George|Ryan/i.test(v.name)) ||
    voices.find((v) => /en-GB/i.test(v.lang)) ||
    voices.find((v) => /^en/i.test(v.lang))
  );
}

export function UltronPage({ onClose }: { onClose?: () => void } = {}) {
  const [settings, setSettings] = useState<Settings>(loadSettings);
  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const activeId = useAppStore((s) => s.activeId);
  const selectedModel = useAppStore((s) => s.selectedModel);
  const sharedMessages = useAppStore((s) => s.messages);
  const defaultModel = useAppStore((s) => s.settings.defaultModel);
  const serverModel = useAppStore((s) => s.serverInfo?.model || '');
  const chatTitle = useAppStore((s) => s.conversations.find((c) => c.id === s.activeId)?.title || 'New conversation');
  const chatModel = voiceModel(selectedModel, defaultModel, serverModel);
  const [servingModel, setServingModel] = useState('');
  const [showSettings, setShowSettings] = useState(false);
  // Assistant name + online messaging permission live on the server so Chat,
  // Voice Mode, notifications and the Settings page all agree.
  const [assistantName, setAssistantName] = useState('Bennu');
  const assistantNameRef = useRef('Bennu');
  assistantNameRef.current = assistantName;
  const [onlineMessaging, setOnlineMessaging] = useState<'ask' | 'allow' | 'block'>('ask');
  const [nameDraft, setNameDraft] = useState('Bennu');
  useEffect(() => {
    const load = () =>
      fetch('/v1/ultron/settings', { headers: authHeaders() })
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => {
          if (!d) return;
          setAssistantName(d.name || 'Bennu');
          setOnlineMessaging(d.online_messaging === 'allow' || d.online_messaging === 'block' ? d.online_messaging : 'ask');
        })
        .catch(() => undefined);
    void load();
    const onChange = (e: Event) => {
      const d = (e as CustomEvent).detail;
      if (!d) return;
      if (d.name) setAssistantName(d.name);
      if (d.online_messaging === 'allow' || d.online_messaging === 'block' || d.online_messaging === 'ask') {
        setOnlineMessaging(d.online_messaging);
      }
    };
    window.addEventListener('ultron-prefs-changed', onChange);
    return () => window.removeEventListener('ultron-prefs-changed', onChange);
  }, []);
  useEffect(() => {
    if (!showSettings) setNameDraft(assistantName);
  }, [assistantName, showSettings]);
  const savePrefs = useCallback(async (patch: { name?: string; online_messaging?: string }) => {
    try {
      const r = await fetch('/v1/ultron/settings', {
        method: 'POST',
        headers: authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(patch),
      });
      if (!r.ok) return;
      const d = await r.json();
      if (d.name) {
        setAssistantName(d.name);
        setNameDraft(d.name);
      }
      if (d.online_messaging === 'allow' || d.online_messaging === 'block' || d.online_messaging === 'ask') {
        setOnlineMessaging(d.online_messaging);
      }
      window.dispatchEvent(new CustomEvent('ultron-prefs-changed', { detail: d }));
    } catch {
      /* keep current values if the server is unreachable */
    }
  }, []);
  // Voice setup (voiceprint recording) opens on request, not automatically.
  // It is also reachable from the wake/voice-setup event and "learn my voice".
  const [tour, setTour] = useState<number | null>(null);
  const tourRef = useRef(tour);
  const voiceSetupSeen = useRef(-1); // -1: not polled yet
  tourRef.current = tour;
  const closeTour = useCallback(() => {
    localStorage.setItem('ultron.toured', '1');
    setTour(null);
  }, []);
  type Action = { ts: number; channel: string; tool: string; args: string; result: string };
  const [actions, setActions] = useState<Action[] | null>(null);
  const openActions = useCallback(() => {
    setActions([]);
    fetch('/v1/ultron/actions?limit=150', { headers: authHeaders() })
      .then((r) => (r.ok ? r.json() : { actions: [] }))
      .then((d) => setActions(d.actions))
      .catch(() => setActions([]));
  }, []);

  const [phase, setPhase] = useState<Phase>('idle');
  const [log, setLog] = useState<Line[]>(() =>
    voiceHistory(useAppStore.getState().messages, 60).map((m) => ({
      role: m.role === 'assistant' ? 'ultron' : 'user', text: m.content,
    })),
  );
  useEffect(() => {
    if (sharedMessages[sharedMessages.length - 1]?.content.startsWith('Computer task ·'))
      setLog(voiceHistory(sharedMessages, 60).map((m) => ({ role: m.role === 'assistant' ? 'ultron' : 'user', text: m.content })));
  }, [sharedMessages]);
  const [draft, setDraft] = useState('');
  type Finding = { severity: string; title: string; target: string; detail: string };
  type Bounty = { active: string | null; in_scope?: string[]; counts?: Record<string, number>; findings?: Finding[] };
  const [bounty, setBounty] = useState<Bounty>({ active: null });

  // Active bug-bounty session + findings, refreshed often (they grow during recon).
  useEffect(() => {
    const load = () =>
      fetch('/v1/ultron/bugbounty', { headers: authHeaders() })
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => d && setBounty(d))
        .catch(() => undefined);
    load();
    const id = setInterval(load, 15000);
    return () => clearInterval(id);
  }, []);

  const [now, setNow] = useState(() => new Date());
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);

  const logRef = useRef<HTMLDivElement>(null);
  const phaseRef = useRef<Phase>('idle');
  const levelRef = useRef(0);
  // What the orb reacts to beyond the phase: effort and tools from the brain's
  // status frames, and one-off beats (performance.now() times).
  const orbRef = useRef({ effort: 'easy' as Effort, tools: 0, wakeAt: -Infinity, doneAt: -Infinity, errorAt: -Infinity });
  const orbBeat = useCallback((beat: 'wakeAt' | 'doneAt' | 'errorAt') => {
    orbRef.current[beat] = performance.now();
  }, []);

  const ctxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const micAnalyserRef = useRef<AnalyserNode | null>(null);
  const pcmRef = useRef<Ring | null>(null); // the last 20 s of mic audio, for the voice check
  const outAnalyserRef = useRef<AnalyserNode | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const vadRef = useRef({ floor: 0.01, aboveSince: 0, belowSince: 0, speech: false, speechStart: 0, recStart: 0 });

  const abortRef = useRef<AbortController | null>(null);
  const sourceRef = useRef<AudioBufferSourceNode | null>(null);
  const voiceTurnRef = useRef<{
    conversationId: string; assistantId: string; content: string;
  } | null>(null);
  // Only the immediately preceding native turn may supply an approval.
  const nativePendingRef = useRef<{ conversationId: string; assistantId: string } | null>(null);
  const micGenerationRef = useRef(0);
  const micStartingRef = useRef(false);
  const mountedRef = useRef(true);
  // Whether voice should resume automatically when the tab becomes visible.
  const wantsMicRef = useRef(true);
  const autoListened = useRef(false);
  const hiddenStopped = useRef(false);
  const [micError, setMicError] = useState('');
  const [micStarting, setMicStarting] = useState(false);
  const [orbTuneOpen, setOrbTuneOpen] = useState(false);
  // The appearance dock fades away when left alone and returns on pointer or
  // keyboard activity, so the orb stays uncluttered during a conversation.
  const [dockVisible, setDockVisible] = useState(true);
  const dockRef = useRef<HTMLDivElement>(null);
  const dockTimer = useRef<number | null>(null);
  const armDockHide = useCallback(() => {
    if (dockTimer.current) window.clearTimeout(dockTimer.current);
    const tick = () => {
      if (dockRef.current?.contains(document.activeElement)) {
        dockTimer.current = window.setTimeout(tick, 1200);
        return;
      }
      setDockVisible(false);
      setOrbTuneOpen(false);
      dockTimer.current = null;
    };
    dockTimer.current = window.setTimeout(tick, 3600);
  }, []);
  const revealDock = useCallback(() => {
    setDockVisible(true);
    armDockHide();
  }, [armDockHide]);
  useEffect(() => {
    revealDock();
    return () => {
      if (dockTimer.current) window.clearTimeout(dockTimer.current);
    };
  }, [revealDock]);
  useEffect(() => {
    if (dockRef.current) dockRef.current.inert = !dockVisible;
  }, [dockVisible]);
  const runIdRef = useRef(0);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const recogRef = useRef<any>(null);
  const heardRef = useRef<(said: string) => void>(() => {});
  const awakeRef = useRef(0); // follow-ups skip the wake word until this time
  const spokenRef = useRef(''); // reply currently being spoken (echo filter)
  const spokeAtRef = useRef(0); // when Ultron last finished speaking
  const netErrRef = useRef(0); // consecutive "network" errors from the recognizer
  const bargeRef = useRef<() => void>(() => {}); // stop speaking + listen (set below)
  const [awakeUntil, setAwakeUntil] = useState(0);
  const [heardLive, setHeardLive] = useState('');

  const update = (patch: Partial<Settings>) =>
    setSettings((s) => {
      const next = { ...s, ...patch };
      try {
        localStorage.setItem('ultron.settings', JSON.stringify(next));
      } catch {
        /* private mode: settings just don't persist */
      }
      return next;
    });

  // Ultron's look (orb or humanoid) is saved on the server, so a voice command, this panel and the
  // Settings page agree. It is kept apart from the orb settings: switching must not restart the mic loop.
  const [look, setLookState] = useState<Look>('orb');
  const lookRef = useRef<Look>('orb');
  lookRef.current = look;
  const setLook = (v: Look) => {
    setLookState(v);
    fetch(`/v1/ultron/sentinel?on=${v === 'humanoid'}`, { method: 'POST', headers: authHeaders() }).catch(() => undefined);
  };

  // The humanoid follows this window's voice, or the desktop app's wake-word voice when this window is idle.
  // It runs from the other local host name, so the browser gives it its own process: its heavy start-up
  // and rendering never stall this window.
  const humanoidRef = useRef<HTMLIFrameElement>(null);
  const humanoidOrigin = `${location.protocol}//${location.hostname === 'localhost' ? '127.0.0.1' : 'localhost'}:${location.port}`;
  useEffect(() => {
    if (look !== 'humanoid') return;
    const DESKTOP: Record<string, string> = { hearing: 'listening', follow: 'listening', thinking: 'thinking', speaking: 'speaking' };
    let desktop = 'idle';
    let sent = '';
    const push = (force = false) => {
      const p = phaseRef.current;
      const state = p !== 'idle' ? p : desktop;
      if (state !== sent || force) {
        sent = state;
        humanoidRef.current?.contentWindow?.postMessage({ state }, '*'); // sandboxed: no origin to name; it only carries a state
      }
    };
    const fast = setInterval(push, 150);
    const slow = setInterval(() => {
      fetch('/v1/ultron/presence', { headers: authHeaders() })
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => { desktop = DESKTOP[d?.state] ?? 'idle'; push(true); })
        .catch(() => undefined);
    }, 700);
    return () => { clearInterval(fast); clearInterval(slow); };
  }, [look, humanoidOrigin]);
  // Which side panels are folded away, remembered between visits.
  const [folded, setFolded] = useState<Record<string, boolean>>(() => {
    try { return JSON.parse(localStorage.getItem('ultron.folded') || '{}'); } catch { return {}; }
  });
  const fold = (k: string) => setFolded((f) => {
    const next = { ...f, [k]: !f[k] };
    try { localStorage.setItem('ultron.folded', JSON.stringify(next)); } catch { /* not saved */ }
    return next;
  });

  const go = useCallback((p: Phase) => {
    phaseRef.current = p;
    setPhase(p);
  }, []);

  const say = useCallback((line: Line) => setLog((l) => [...l.slice(-60), line]), []);

  // ---------------------------------------------------------------- recording
  const startRecorder = useCallback(() => {
    const stream = streamRef.current;
    if (!stream) return;
    const mime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus') ? 'audio/webm;codecs=opus' : '';
    const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    chunksRef.current = [];
    rec.ondataavailable = (e) => e.data.size && chunksRef.current.push(e.data);
    rec.start();
    recorderRef.current = rec;
    Object.assign(vadRef.current, { speech: false, aboveSince: 0, belowSince: 0, recStart: performance.now() });
  }, []);

  const stopRecorder = useCallback(
    () =>
      new Promise<Blob | null>((resolve) => {
        recogRef.current?.abort();
        recogRef.current = null;
        const rec = recorderRef.current;
        recorderRef.current = null;
        if (!rec || rec.state === 'inactive') return resolve(null);
        rec.onstop = () => resolve(new Blob(chunksRef.current, { type: rec.mimeType || 'audio/webm' }));
        rec.stop();
      }),
    [],
  );

  /**
   * True when *heard* is most likely Ultron's own voice coming back through
   * the mic: it overlaps the reply being spoken (or just spoken).
   * ponytail: word-overlap heuristic; headphones avoid echo entirely.
   */
  const isEcho = useCallback((heard: string): boolean => {
    const recent = phaseRef.current === 'speaking' || phaseRef.current === 'thinking' || Date.now() - spokeAtRef.current < 1500;
    if (!recent) return false;
    // After Ultron stops, a short answer like "send"/"cancel" is the user,
    // even though the draft read-back contains those words.
    if (phaseRef.current === 'listening' && /^\s*(send|yes|yeah|ok|cancel|no|nope|haan|nahi|stop)\b/i.test(heard)) return false;
    const reply: string[] = spokenRef.current.toLowerCase().match(/[a-z0-9']+/g) ?? [];
    const all: string[] = heard.toLowerCase().match(/[a-z0-9']+/g) ?? [];
    // Ignore little words ("the", "to", "it") that match any reply.
    const words = all.filter((w) => w.length > 3);
    if (!words.length) return all.length > 0 && all.every((w) => reply.includes(w));
    if (!reply.length) return false;
    // Loose match: recognizers mishear our own voice ("Draft saved" -> "Draft
    // safe"), so a word counts if a reply word shares its first 4 letters.
    const inReply = (w: string) => reply.some((r) => r === w || (w.length >= 4 && r.startsWith(w.slice(0, 4))));
    return words.filter(inReply).length / words.length >= 0.5;
  }, []);

  /**
   * Cut Ultron's own words out of what was heard, keeping the user's. isEcho
   * judges the whole utterance, so when you talk over the tail of a reply the
   * mix ("…I said bug bounty. Could you please repeat the request…") slips
   * through. Any run of 3+ words that also runs in the reply is echo.
   */
  const stripEcho = useCallback((heard: string): string => {
    const recent = phaseRef.current === 'speaking' || phaseRef.current === 'thinking' || Date.now() - spokeAtRef.current < 4000;
    if (!recent) return heard;
    const norm = (w: string) => w.toLowerCase().replace(/[^a-z0-9']/g, '');
    const reply = (spokenRef.current.match(/\S+/g) ?? []).map(norm).filter(Boolean);
    const toks = heard.match(/\S+/g) ?? [];
    const words = toks.map(norm);
    const same = (a: string, b: string) => a === b || (a.length >= 4 && b.startsWith(a.slice(0, 4)));
    const cut = new Array(toks.length).fill(false);
    for (let i = 0; i < toks.length; i++) {
      for (let j = 0; j < reply.length; j++) {
        let k = 0;
        while (i + k < toks.length && j + k < reply.length && same(words[i + k], reply[j + k])) k++;
        if (k >= 3) for (let n = i; n < i + k; n++) cut[n] = true;
      }
    }
    return toks.filter((_, n) => !cut[n]).join(' ');
  }, []);

  /**
   * Always-on browser speech recognition (Edge: Azure, Chrome: Google): one
   * continuous session for as long as the mic is on, also while Ultron talks.
   * Words accumulate until you pause for `pauseMs`, so a short breath mid-
   * sentence doesn't cut you off. Returns false when unsupported (→ Whisper).
   */
  const startRecognition = useCallback((): boolean => {
    if (!mountedRef.current || document.hidden || !streamRef.current) return false;
    if (recogRef.current) return true; // already listening
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const w = window as any;
    const SR = w.SpeechRecognition || w.webkitSpeechRecognition;
    if (!SR) return false;
    const r = new SR();
    const generation = micGenerationRef.current;
    const current = () => mountedRef.current && !document.hidden && !!streamRef.current
      && generation === micGenerationRef.current && recogRef.current === r;
    r.lang = settingsRef.current.lang;
    r.interimResults = true;
    r.continuous = true;
    let final = '';
    let interim = '';
    let failed = false;
    let retryMs = 0;
    let timer: number | undefined;
    let uttFrom = -1; // where this sentence starts in the mic ring buffer
    const commit = () => {
      timer = undefined;
      if (!current()) return;
      const said = stripEcho(`${final} ${interim}`.replace(/\s+/g, ' ').trim());
      final = '';
      interim = '';
      setHeardLive('');
      const ring = pcmRef.current;
      const from = uttFrom;
      uttFrom = -1;
      if (!said || isEcho(said)) return;
      if (!ring || from < 0) return heardRef.current(said);
      // Only the owner's voice gets answered (a no-op until a voice is learned).
      const to = ring.pos - ring.rate * (settingsRef.current.pauseMs / 1000 - 0.3);
      const runId = runIdRef.current;
      void isOwnerVoice(ring, from, to).then((ok) => {
        if (!current() || runId !== runIdRef.current) return;
        if (ok) heardRef.current(said);
        else setLog((l) => [...l, { role: 'system', text: `Ignored “${said}” (not your voice).` }]);
      });
    };
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    r.onresult = (e: any) => {
      if (!current()) return;
      const ring = pcmRef.current;
      // results arrive ~1 s after you start talking: start the clip that much earlier
      if (uttFrom < 0 && ring) uttFrom = Math.max(0, ring.pos - ring.rate);
      interim = '';
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const t = e.results[i][0].transcript;
        if (e.results[i].isFinal) final += ` ${t}`;
        else interim += t;
      }
      const live = `${final} ${interim}`.replace(/\s+/g, ' ').trim();
      if (isEcho(live)) {
        final = '';
        interim = '';
        uttFrom = -1;
        return;
      }
      netErrRef.current = 0;
      setHeardLive(live);
      // Barge-in: stop Ultron the moment you start talking over it, not after
      // your sentence ends. Two words (or "stop"/"wait") so a cough doesn't.
      const p = phaseRef.current;
      if ((p === 'speaking' || p === 'thinking') && settingsRef.current.bargeIn) {
        if (live.split(' ').length >= 2 || stopWords(assistantNameRef.current).test(live)) bargeRef.current();
      }
      window.clearTimeout(timer);
      timer = window.setTimeout(commit, settingsRef.current.pauseMs);
    };
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    r.onerror = (e: any) => {
      if (!current()) return;
      console.warn('[ultron] speech recognition error:', e.error, e.message);
      if (!['no-speech', 'aborted'].includes(e.error)) {
        setLog((l) => [...l, { role: 'system', text: `Speech recognition: ${e.error}${e.message ? ` (${e.message})` : ''}` }]);
      }
      if (e.error === 'network' && ++netErrRef.current < 3) {
        retryMs = 1000; // internet blip: retry the browser recognizer first
        return;
      }
      if (['not-allowed', 'service-not-allowed', 'network', 'language-not-supported'].includes(e.error)) {
        failed = true;
        setLog((l) => [...l, { role: 'system', text: `Browser speech recognition unavailable (${e.error}); using local Whisper.` }]);
        setSettings((s) => ({ ...s, ears: 'whisper' }));
        settingsRef.current = { ...settingsRef.current, ears: 'whisper' };
      }
    };
    r.onend = () => {
      if (!current()) {
        window.clearTimeout(timer);
        return;
      }
      recogRef.current = null;
      if (failed) {
        if (phaseRef.current === 'listening') startRecorder();
        return;
      }
      // Browsers end even "continuous" sessions now and then: restart right
      // away. Words already heard stay pending; the pause timer still fires.
      window.setTimeout(() => {
        if (!mountedRef.current || document.hidden || !streamRef.current
          || generation !== micGenerationRef.current) return;
        startRecognitionRef.current();
      }, retryMs);
      retryMs = 0;
    };
    r.onstart = () => console.info('[ultron] speech recognition listening', r.lang);
    try {
      r.start();
    } catch (e) {
      console.warn('[ultron] speech recognition failed to start:', e);
      return false;
    }
    recogRef.current = r;
    return true;
  }, [isEcho, stripEcho, startRecorder]);
  const startRecognitionRef = useRef(startRecognition);
  startRecognitionRef.current = startRecognition;

  /** Back to listening if the mic is live, else standby. */
  const resume = useCallback(() => {
    if (!streamRef.current) return go('idle');
    go('listening');
    if (settingsRef.current.ears === 'whisper' || !startRecognition()) startRecorder();
  }, [go, startRecognition, startRecorder]);

  // ----------------------------------------------------------------- speaking
  const playKokoro = useCallback(async (blob: Blob, runId: number) => {
    const ctx = ctxRef.current ?? new AudioContext();
    ctxRef.current = ctx;
    if (!outAnalyserRef.current) {
      const out = ctx.createAnalyser();
      out.fftSize = 1024;
      out.connect(ctx.destination);
      outAnalyserRef.current = out;
    }
    const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
    if (runId !== runIdRef.current) return;
    await new Promise<void>((resolve) => {
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(outAnalyserRef.current!);
      src.onended = () => resolve();
      sourceRef.current = src;
      src.start();
    });
    sourceRef.current = null;
  }, []);

  const playBrowser = useCallback(
    (text: string, runId: number) =>
      new Promise<void>((resolve) => {
        if (runId !== runIdRef.current) return resolve();
        const u = new SpeechSynthesisUtterance(text);
        const s = settingsRef.current;
        // Hindi needs a Hindi voice: an English one mangles it
        const hindi = /[\u0900-\u097f]/.test(text);
        const v = hindi ? speechSynthesis.getVoices().find((x) => x.lang === 'hi-IN') : pickBrowserVoice(s.browserVoice);
        if (v) u.voice = v;
        if (hindi) u.lang = 'hi-IN';
        u.rate = s.rate;
        u.onend = u.onerror = () => resolve();
        speechSynthesis.speak(u);
      }),
    [],
  );

  const persistVoiceTurn = useCallback((content: string, tools?: ToolCallInfo[], usage?: TokenUsage) => {
    const turn = voiceTurnRef.current;
    const app = useAppStore.getState();
    if (!turn || app.activeId !== turn.conversationId || !ownsVoiceReply(app.messages, turn.assistantId)) return;
    turn.content = content;
    app.updateLastAssistant(turn.conversationId, content, tools, usage);
  }, []);

  const interrupt = useCallback(() => {
    const turn = voiceTurnRef.current;
    if (turn) {
      persistVoiceTurn(turn.content || '(Voice response stopped)');
      const app = useAppStore.getState();
      if (app.streamState.conversationId === turn.conversationId) app.resetStream();
      voiceTurnRef.current = null;
    }
    runIdRef.current++;
    orbRef.current.tools = 0;
    orbRef.current.effort = 'easy';
    spokeAtRef.current = Date.now(); // keep filtering echo of the cut-off reply
    abortRef.current?.abort();
    abortRef.current = null;
    speechSynthesis.cancel();
    try {
      sourceRef.current?.stop();
    } catch {
      /* already stopped */
    }
    sourceRef.current = null;
  }, [persistVoiceTurn]);

  /** Speak a server event (fired reminder, morning brief) without asking the model. */
  const announce = useCallback(
    async (text: string) => {
      const runId = ++runIdRef.current;
      const s = settingsRef.current;
      const shown = cleanForSpeech(text, s.creator, assistantNameRef.current);
      say({ role: 'ultron', text: shown });
      spokenRef.current = shown;
      go('speaking');
      for (const part of shown.match(/[^.!?…।]+[.!?…।]*\s*/g) || [shown]) {
        if (runId !== runIdRef.current) return;
        if (s.engine !== 'browser') {
          const blob = await (s.engine === 'ultron'
            ? ultronSpeech(part)
            : synthesizeSpeech(part, { voiceId: s.kokoroVoice, speed: s.rate })).catch(() => null);
          if (blob) await playKokoro(blob, runId);
          else await playBrowser(part, runId);
        } else await playBrowser(part, runId);
      }
      spokeAtRef.current = Date.now();
      if (runId === runIdRef.current) resume();
    },
    [go, playBrowser, playKokoro, resume, say],
  );

  // ------------------------------------------------------------- conversation
  const respond = useCallback(
    async (text: string) => {
      const app = useAppStore.getState();
      if (app.streamState.isStreaming || app.modelLoading) {
        say({ role: 'system', text: 'Wait for the current Chat response or model to finish.' });
        return resume();
      }
      const baseModel = voiceModel(app.selectedModel, app.settings.defaultModel, app.serverInfo?.model);
      const smartPick = app.settings.smartMode
        ? pickSmartModel(text, app.models, baseModel)
        : null;
      const model = smartPick?.model || baseModel;
      if (!model) {
        say({ role: 'system', text: 'Choose a model in Chat first, then turn on the microphone.' });
        return resume();
      }
      const thinking = resolveThinking(app.settings.thinkingLevel, text);
      const computerTask = computerTaskText(text);
      if (computerTask) {
        nativePendingRef.current = null;
        const runId = ++runIdRef.current;
        const conversationId = app.activeId || app.createConversation(model);
        say({ role: 'user', text });
        go('thinking');
        const result = await runComputerTaskInBackground(computerTask, { conversationId, model });
        if (runId !== runIdRef.current) return;
        if (result.error) orbBeat('errorAt');
        const spoken = result.spoken || result.error || 'Computer task finished.';
        await announce(spoken);
        return;
      }
      const previousReply = app.messages[app.messages.length - 1];
      const pendingAction = nativePendingRef.current;
      const approvalReply = pendingAction?.conversationId === app.activeId && pendingAction?.assistantId === previousReply?.id
        ? previousReply.content : '';
      const desktopAction = needsDesktopBrain(text, approvalReply);
      nativePendingRef.current = null;
      const conversationId = app.activeId || app.createConversation(model);
      app.addMessage(conversationId, { id: generateId(), role: 'user', content: text, timestamp: Date.now() });
      const runId = ++runIdRef.current;
      const abort = new AbortController();
      abortRef.current = abort;
      const s = settingsRef.current;
      const name = assistantNameRef.current;
      const messages = [
        { role: 'system', content: systemPrompt(s, name) },
        ...voiceHistory(useAppStore.getState().messages),
      ];
      const assistantId = generateId();
      app.addMessage(conversationId, { id: assistantId, role: 'assistant', content: '', timestamp: Date.now() });
      voiceTurnRef.current = { conversationId, assistantId, content: '' };
      app.setStreamState({ conversationId, isStreaming: true, content: '', phase: 'Voice · thinking', elapsedMs: 0, activeToolCalls: [] });
      setServingModel(desktopAction ? 'Desktop tools' : model);
      orbRef.current.effort = 'easy';
      orbRef.current.tools = 0;
      go('thinking');
      say({ role: 'user', text });
      if (LEARN_VOICE.test(text)) setTour(VOICE);

      // Sentences are voiced as soon as they complete, in order, so speech
      // starts long before the whole reply has been generated.
      let playing: Promise<void> = Promise.resolve();
      let playbackCancelled = false;
      const speak = (sentence: string) => {
        const clean = cleanForSpeech(sentence, s.creator, name);
        if (!/[a-z0-9]/i.test(clean)) return;
        const audio =
          s.engine === 'kokoro'
            ? synthesizeSpeech(clean, { voiceId: s.kokoroVoice, speed: s.rate, signal: abort.signal }).catch(() => null)
            : s.engine === 'ultron'
              ? ultronSpeech(clean, abort.signal).catch(() => null)
              : null;
        playing = playing.then(async () => {
          if (runId !== runIdRef.current || playbackCancelled) return;
          const blob = await audio;
          if (runId !== runIdRef.current || playbackCancelled) return;
          if (phaseRef.current !== 'speaking') go('speaking');
          if (s.engine !== 'browser' && blob) await playKokoro(blob, runId);
          else await playBrowser(clean, runId);
        });
      };

      let full = '';
      let pending = '';
      let usage: TokenUsage | undefined;
      const toolCalls: ToolCallInfo[] = [];
      let lastFlush = 0;
      say({ role: 'ultron', text: '' });
      // Show and voice text as it arrives, one finished sentence at a time.
      const feed = (delta: string) => {
        if (runId !== runIdRef.current || abort.signal.aborted) return;
        full += delta;
        pending += delta;
        if (voiceTurnRef.current?.assistantId === assistantId) voiceTurnRef.current.content = full;
        const shown = cleanForSpeech(spokenVoiceText(full), s.creator, name);
        spokenRef.current = shown;
        setLog((l) => [...l.slice(0, -1), { role: 'ultron', text: full }]);
        if (Date.now() - lastFlush > 80) {
          persistVoiceTurn(full, [...toolCalls], usage);
          app.setStreamState({ content: full, phase: '' });
          lastFlush = Date.now();
        }
        // Once code starts, retain it in Chat without reading source aloud.
        if (full.includes('```') || full.includes('<think>')) return;
        let m: RegExpMatchArray | null;
        while ((m = pending.match(/^([\s\S]*?[.!?…।])(\s+)/))) {
          speak(m[1]);
          pending = pending.slice(m[0].length);
        }
      };
      try {
        if (desktopAction) {
          // Existing native actions retain their backend approval gates. Use the
          // real Chat ID, so pending confirmations cannot leak across chats.
          const r = await fetch('/v1/ultron/reply/stream', {
            method: 'POST',
            headers: authHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify({ conversation_id: conversationId, messages, events: true }),
            signal: abort.signal,
          });
          if (!r.ok || !r.body) throw new Error(`Desktop assistant: ${r.status}`);
          const reader = r.body.getReader();
          const dec = new TextDecoder();
          let partial = '';
          const onEvent = (ev: OrbEvent) => {
            if (runId !== runIdRef.current) return;
            const o = orbRef.current;
            if (ev.type === 'effort') o.effort = ev.level;
            else if (ev.type === 'tool') o.tools = Math.max(0, o.tools + (ev.phase === 'start' ? 1 : -1));
            else if (ev.type === 'error') orbBeat('errorAt');
          };
          try {
            for (;;) {
              const { done, value } = await reader.read();
              if (done) break;
              const { text: chunk, events, rest } = splitStatusFrames(partial + dec.decode(value, { stream: true }));
              partial = rest;
              events.forEach(onEvent);
              if (chunk) feed(chunk);
            }
          } finally {
            reader.releaseLock();
          }
        } else {
          // Same model, history, temperature, token limit and endpoint as Chat.
          for await (const event of streamChat({
            model, messages, stream: true,
            temperature: app.settings.temperature, max_tokens: app.settings.maxTokens,
            thinking_level: thinking,
          }, abort.signal)) {
            if (runId !== runIdRef.current) break;
            let data;
            try { data = JSON.parse(event.data); } catch { continue; }
            if (event.event === 'tool_call_start') {
              toolCalls.push({ id: generateId(), tool: data.tool, arguments: JSON.stringify(data.arguments ?? {}), status: 'running' });
              orbRef.current.tools++;
            } else if (event.event === 'tool_call_end') {
              const tool = toolCalls.find((t) => t.tool === data.tool && t.status === 'running');
              if (tool) Object.assign(tool, { status: data.success ? 'success' : 'error', result: data.result, latency: data.latency });
              orbRef.current.tools = Math.max(0, orbRef.current.tools - 1);
            } else {
              if (data.error) throw new Error(data.error.message || 'Chat request failed');
              if (data.model) setServingModel(data.model);
              if (data.usage) usage = data.usage;
              const delta = data.choices?.[0]?.delta?.content;
              if (delta) feed(delta);
            }
          }
        }
        if (runId !== runIdRef.current) return;
        if (!full) throw new Error('No response was generated. Please try again.');
        persistVoiceTurn(full, toolCalls, usage);
        if (desktopAction && needsDesktopBrain('yes', full)) {
          nativePendingRef.current = { conversationId, assistantId };
        }
        speak(spokenVoiceText(pending));
        await playing;
        if (runId !== runIdRef.current) return;
        orbBeat('doneAt');
        awakeRef.current = Date.now() + FOLLOW_UP_MS;
        spokeAtRef.current = Date.now();
        setAwakeUntil(awakeRef.current);
      } catch (e) {
        if (runId !== runIdRef.current || abort.signal.aborted) return;
        playbackCancelled = true;
        abort.abort();
        speechSynthesis.cancel();
        try { sourceRef.current?.stop(); } catch { /* playback already ended */ }
        sourceRef.current = null;
        orbBeat('errorAt');
        const error = (e as Error).message;
        persistVoiceTurn(full || `Error: ${error}`, toolCalls, usage);
        setLog((l) => full ? [...l, { role: 'system', text: error }] : [...l.slice(0, -1), { role: 'system', text: error }]);
      } finally {
        if (runId === runIdRef.current) {
          orbRef.current.tools = 0;
          orbRef.current.effort = 'easy';
          voiceTurnRef.current = null;
          if (useAppStore.getState().streamState.conversationId === conversationId) app.resetStream();
          abortRef.current = null;
          resume();
        }
      }
    },
    [announce, go, orbBeat, persistVoiceTurn, playBrowser, playKokoro, resume, say],
  );

  // Reminders and the morning brief. While this page is listening it speaks
  // them and the background desktop app keeps its mic off (no double answers).
  useEffect(() => {
    const tick = () => {
      // While the setup records your voice the desktop app must not answer it either.
      const listening = streamRef.current || tourRef.current !== null ? 1 : 0;
      fetch(`/v1/ultron/events?client=hud&listening=${listening}`, { headers: authHeaders() })
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => {
          if (d?.look === 'humanoid' || d?.look === 'orb') setLookState(d.look);
          // "learn my voice" said to the desktop app: open the voice setup here
          const at = d?.voice_setup_at ?? 0;
          if (voiceSetupSeen.current >= 0 && at > voiceSetupSeen.current) setTour(VOICE);
          voiceSetupSeen.current = at;
          for (const ev of d?.events ?? []) {
            if (phaseRef.current === 'idle' || phaseRef.current === 'listening') void announce(ev.text);
            else say({ role: 'system', text: ev.text });
          }
        })
        .catch(() => undefined);
    };
    tick(); // at once, so the saved look (orb or humanoid) shows on open
    const id = setInterval(tick, 4000);
    return () => clearInterval(id);
  }, [announce, say]);

  /** Shared by both ears: filter noise, apply the wake word, then answer. */
  const handleHeard = useCallback(
    async (raw: string) => {
      if (!mountedRef.current || document.hidden || !streamRef.current) return;
      let said = raw.trim();
      console.info('[ultron] heard:', JSON.stringify(said));
      // Always listening: speaking over Ultron interrupts it (echo of its own
      // voice was already filtered out by the recognizer).
      if (phaseRef.current === 'thinking' || phaseRef.current === 'speaking') {
        if (!settingsRef.current.bargeIn) return;
        interrupt();
      }
      // "stop" / "wait" just silences the assistant (already done above); no reply.
      if (stopWords(assistantNameRef.current).test(said)) return resume();
      const ignore = (why: string) => {
        if (said) setLog((l) => [...l, { role: 'system', text: `Ignored “${said}” (${why}).` }]);
        resume();
      };
      // Whisper hallucinates short filler on near-silence; ignore it.
      if (said.length < 2 || /^(thank you\.?|you\.?|bye\.?|\.+)$/i.test(said)) return ignore('sounded like noise');
      if (settingsRef.current.wakeWord) {
        const name = assistantNameRef.current;
        const WAKE = wakeRegex(name);
        // Only the first question needs the wake word; follow-ups within
        // FOLLOW_UP_MS of the assistant finishing a reply are heard directly.
        const awake = Date.now() < awakeRef.current;
        if (!awake && !WAKE.test(said)) return ignore(`no “${name}” wake word — turn it off in Settings to talk freely`);
        if (!awake) orbBeat('wakeAt');
        said = said.replace(new RegExp(`^.*?${WAKE.source}[,.!?]?\\s*`, 'i'), '') || 'Yes?';
      }
      await respond(said);
    },
    [interrupt, orbBeat, respond, resume],
  );
  heardRef.current = (said) => void handleHeard(said);
  bargeRef.current = () => {
    interrupt();
    resume();
  };

  const finishUtterance = useCallback(async () => {
    const generation = micGenerationRef.current;
    const runId = runIdRef.current;
    const current = () => mountedRef.current && !document.hidden && !!streamRef.current
      && generation === micGenerationRef.current && runId === runIdRef.current;
    if (!current()) return;
    go('thinking');
    const blob = await stopRecorder();
    if (!current()) return;
    console.info('[ultron] utterance recorded:', blob?.size ?? 0, 'bytes');
    if (!blob || blob.size < 2000) return resume();
    try {
      const { text } = await transcribeAudio(blob, 'utterance.webm');
      if (!current()) return;
      await handleHeard(text || '');
    } catch (e) {
      if (!current()) return;
      orbBeat('errorAt');
      say({ role: 'system', text: `Didn't catch that: ${(e as Error).message}` });
      resume();
    }
  }, [go, handleHeard, orbBeat, resume, say, stopRecorder]);

  // ---------------------------------------------------------------- session
  const startMic = useCallback(async () => {
    if (document.hidden || !mountedRef.current || streamRef.current || micStartingRef.current) return;
    const generation = ++micGenerationRef.current;
    micStartingRef.current = true;
    setMicStarting(true);
    setMicError('');
    let acquired: MediaStream | null = null;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      acquired = stream;
      // A delayed permission grant must not leave a live mic after Back to Chat,
      // a hidden tab, or a second click to cancel the microphone request.
      if (generation !== micGenerationRef.current || !mountedRef.current || document.hidden) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      const ctx = ctxRef.current ?? new AudioContext();
      ctxRef.current = ctx;
      await ctx.resume().catch(() => undefined); // created suspended in some browsers
      if (generation !== micGenerationRef.current || !mountedRef.current || document.hidden) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      const mic = ctx.createAnalyser();
      mic.fftSize = 1024;
      const src = ctx.createMediaStreamSource(stream);
      src.connect(mic);
      // Keep the last 20 s of raw mic audio, so the voice check gets exactly the
      // sentence the browser ears heard. ponytail: ScriptProcessor is deprecated but
      // needs no extra worklet file; AudioWorklet if browsers ever drop it.
      const tap = ctx.createScriptProcessor(4096, 1, 1);
      const mute = ctx.createGain();
      mute.gain.value = 0;
      const ring: Ring = {
        buf: new Float32Array(ctx.sampleRate * 20),
        pos: 0,
        rate: ctx.sampleRate,
        stop: () => (src.disconnect(), tap.disconnect()),
      };
      tap.onaudioprocess = (e) => {
        const x = e.inputBuffer.getChannelData(0);
        for (let i = 0; i < x.length; i++) ring.buf[(ring.pos + i) % ring.buf.length] = x[i];
        ring.pos += x.length;
      };
      src.connect(tap);
      tap.connect(mute);
      mute.connect(ctx.destination);
      pcmRef.current?.stop();
      pcmRef.current = ring;
      streamRef.current = stream;
      micAnalyserRef.current = mic;
      vadRef.current.floor = 0.01;
      // Drop the stale failure notice once the microphone is actually live.
      setLog((l) => l.length && l[l.length - 1].role === 'system' && l[l.length - 1].text.startsWith('Microphone unavailable:') ? l.slice(0, -1) : l);
      if (phaseRef.current === 'idle') resume();
    } catch (e) {
      acquired?.getTracks().forEach((t) => t.stop());
      if (generation !== micGenerationRef.current || !mountedRef.current) return;
      orbBeat('errorAt');
      const message = `Microphone unavailable: ${(e as Error).message}. Close voice to type, or tap the sphere to try again.`;
      setMicError(message);
      say({ role: 'system', text: message });
    } finally {
      if (generation === micGenerationRef.current) {
        micStartingRef.current = false;
        if (mountedRef.current) setMicStarting(false);
      }
    }
  }, [orbBeat, resume, say]);

  const stopMic = useCallback(() => {
    micGenerationRef.current++;
    micStartingRef.current = false;
    if (mountedRef.current) setMicStarting(false);
    void stopRecorder();
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    pcmRef.current?.stop();
    pcmRef.current = null;
    micAnalyserRef.current = null;
    go('idle');
  }, [go, stopRecorder]);

  // The bubble mounts when the Chat mic is clicked: start listening once it is
  // actually visible. Hiding the tab releases the mic and showing it resumes.
  useEffect(() => {
    if (autoListened.current || document.hidden) return;
    const t = window.setTimeout(() => {
      if (autoListened.current || document.hidden) return;
      autoListened.current = true;
      if (!streamRef.current && phaseRef.current === 'idle') void startMic();
    }, 80);
    return () => window.clearTimeout(t);
  }, [startMic]);

  // Hidden tabs never keep a live microphone; coming back resumes only if the
  // user has not paused voice themselves.
  useEffect(() => {
    const onVisibility = () => {
      if (document.hidden) {
        if (streamRef.current || micStartingRef.current) {
          hiddenStopped.current = true;
          interrupt();
          stopMic();
        }
      } else if (hiddenStopped.current) {
        hiddenStopped.current = false;
        if (wantsMicRef.current && !streamRef.current && phaseRef.current === 'idle') void startMic();
      }
    };
    document.addEventListener('visibilitychange', onVisibility);
    return () => document.removeEventListener('visibilitychange', onVisibility);
  }, [interrupt, startMic, stopMic]);

  const shutdown = useCallback(() => {
    wantsMicRef.current = false;
    hiddenStopped.current = false;
    interrupt();
    stopMic();
    void ctxRef.current?.close();
    ctxRef.current = null;
    outAnalyserRef.current = null;
    go('idle');
  }, [go, interrupt, stopMic]);

  /** Sphere / Space: start listening, stop listening, or interrupt a reply. */
  const onCore = useCallback(() => {
    const p = phaseRef.current;
    if (p === 'thinking' || p === 'speaking') {
      interrupt();
      resume();
    } else if (streamRef.current || micStartingRef.current) {
      wantsMicRef.current = false;
      hiddenStopped.current = false;
      stopMic();
    } else {
      wantsMicRef.current = true;
      void startMic();
    }
  }, [interrupt, resume, startMic, stopMic]);

  const closeVoice = useCallback(() => {
    shutdown();
    onClose?.();
  }, [onClose, shutdown]);

  const onKeyCore = useRef(onCore);
  onKeyCore.current = onCore;
  const onKeyClose = useRef(closeVoice);
  onKeyClose.current = closeVoice;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (document.querySelector('[data-computer-dialog]')) return;
      const target = e.target as HTMLElement | null;
      const typing = typeof target?.closest === 'function' && target.closest('input, textarea, select');
      if (e.code === 'Space' && !typing) {
        e.preventDefault();
        onKeyCore.current();
      } else if (e.key === 'Escape') {
        e.preventDefault();
        onKeyClose.current();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    useTtsStore.getState().stop();
    return () => {
      mountedRef.current = false;
      shutdown();
    };
  }, [shutdown]);

  // Never carry an in-flight voice answer across a model/conversation switch.
  const chatIdentityRef = useRef({ activeId, chatModel });
  useEffect(() => {
    const before = chatIdentityRef.current;
    chatIdentityRef.current = { activeId, chatModel };
    if ((before.chatModel && before.chatModel !== chatModel) || (before.activeId && before.activeId !== activeId)) {
      wantsMicRef.current = false;
      hiddenStopped.current = false;
      interrupt();
      stopMic();
      nativePendingRef.current = null;
      setLog(voiceHistory(useAppStore.getState().messages, 60).map((m) => ({
        role: m.role === 'assistant' ? 'ultron' : 'user', text: m.content,
      })));
    }
  }, [activeId, chatModel, interrupt, stopMic]);
  // The setup's sentences start with "Ultron": don't answer them.
  useEffect(() => {
    if (tour !== null) {
      wantsMicRef.current = false;
      hiddenStopped.current = false;
      interrupt();
      stopMic();
    }
  }, [tour, interrupt, stopMic]);

  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), 1000);
    const loadVoices = () => setVoices(speechSynthesis.getVoices());
    loadVoices();
    speechSynthesis.addEventListener('voiceschanged', loadVoices);
    return () => {
      clearInterval(id);
      speechSynthesis.removeEventListener('voiceschanged', loadVoices);
    };
  }, []);

  useEffect(() => {
    logRef.current?.scrollTo({ top: logRef.current.scrollHeight });
  }, [log]);

  // -------------------------------------------- VAD + live voice level loop
  useEffect(() => {
    const buf = new Float32Array(1024);
    let raf = 0;

    const rms = (a: AnalyserNode | null) => {
      if (!a) return 0;
      a.getFloatTimeDomainData(buf);
      let s = 0;
      for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i];
      return Math.sqrt(s / buf.length);
    };

    const frame = (t: number) => {
      raf = requestAnimationFrame(frame);
      const p = phaseRef.current;
      const micLevel = rms(micAnalyserRef.current);

      if (p === 'listening' && recorderRef.current) {
        const v = vadRef.current;
        const thr = Math.max(THRESHOLDS[settingsRef.current.sensitivity - 1] ?? 0.018, v.floor * 3);
        if (!v.speech) v.floor = v.floor * 0.98 + Math.min(micLevel, 0.05) * 0.02;
        if (micLevel > thr) {
          v.belowSince = 0;
          if (!v.aboveSince) v.aboveSince = t;
          if (!v.speech && t - v.aboveSince > ONSET_MS) {
            v.speech = true;
            v.speechStart = t;
          }
        } else {
          v.aboveSince = 0;
          if (!v.belowSince) v.belowSince = t;
        }
        if (v.speech && ((v.belowSince && t - v.belowSince > settingsRef.current.pauseMs) || t - v.speechStart > MAX_UTTERANCE_MS)) {
          void finishUtterance();
        } else if (!v.speech && t - v.recStart > IDLE_RECORDER_RESET_MS) {
          void stopRecorder().then(() => phaseRef.current === 'listening' && startRecorder());
        }
      }

      // Browser voices expose no audio stream, so animate a synthetic level.
      const speakingLevel = outAnalyserRef.current && sourceRef.current
        ? rms(outAnalyserRef.current) * 4
        : 0.35 + 0.25 * Math.sin(t / 90) * Math.sin(t / 233);
      const target = p === 'speaking' ? speakingLevel : p === 'listening' ? micLevel * 6 : 0;
      levelRef.current += (Math.min(target, 1) - levelRef.current) * 0.25;
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [finishUtterance, startRecorder, stopRecorder]);

  // ------------------------------------------------------------------- view
  const listening = !!streamRef.current && phase !== 'idle';
  const statusText = {
    idle: 'Paused',
    listening:
      settings.wakeWord && now.getTime() >= awakeUntil
        ? `Listening for “${assistantName}”`
        : settings.wakeWord
          ? `Listening · follow-up ${Math.max(0, Math.ceil((awakeUntil - now.getTime()) / 1000))}s`
          : 'Listening',
    thinking: 'Thinking',
    speaking: 'Speaking',
  }[phase];
  const lastNotice = [...log].reverse().find((l) => l.role === 'system')?.text || '';
  const orbLabel = listening ? 'Pause listening' : phase === 'thinking' || phase === 'speaking' ? 'Interrupt and listen' : 'Start listening';

  return (
    <section className={`vb vb-${phase}`} data-voice-bubble aria-label={`${assistantName} voice`}>
      <style>{CSS}{VOICE_ORB_CSS}{VB_CSS}</style>
      <div
        className="vb-card"
        onPointerMove={revealDock}
        onPointerDown={revealDock}
        onTouchStart={revealDock}
        onFocusCapture={revealDock}
      >
        <button type="button" className="vb-close" onClick={closeVoice} aria-label="Close voice and show text bar" title="Back to text (Esc)">
          <X size={17} />
        </button>
        <div className="vb-stage" style={{ width: `${settings.orbSize}px` }}>
          <VoiceOrb
            phase={phase}
            levelRef={levelRef}
            onActivate={onCore}
            label={orbLabel}
            theme={settings.orbTheme}
            blur={settings.orbBlur}
            speed={settings.orbSpeed}
            glow={settings.orbGlow}
          />
        </div>
        <div className="vb-copy">
          <div className="vb-status" role="status">
            <span className="vb-dot" aria-hidden="true" />
            <span>{micStarting ? 'Connecting' : statusText}</span>
          </div>
          <p className="vb-live" aria-live="polite">
            {micStarting
              ? 'Connecting your microphone…'
              : heardLive
                ? `“${heardLive}”`
                : listening
                  ? 'Speak naturally — your conversation stays in Chat.'
                  : phase === 'thinking' || phase === 'speaking'
                    ? `${assistantName} is responding…`
                    : 'Tap the sphere to start listening, or close voice to type.'}
          </p>
          {micError && <p className="vb-error" role="alert">{micError}</p>}
          {!micError && lastNotice && <p className="vb-notice" role="status">{lastNotice}</p>}
        </div>
        <div className="vb-controls">
          <button
            type="button"
            className={`vb-pill ${listening ? 'on' : ''}`}
            onClick={onCore}
            aria-label={listening ? 'Pause listening' : 'Start listening'}
          >
            {phase === 'speaking' || phase === 'thinking' ? <Square size={13} /> : listening ? <Mic size={14} /> : <MicOff size={14} />}
            <span>{phase === 'speaking' || phase === 'thinking' ? 'Interrupt' : listening ? 'Listening' : 'Paused'}</span>
          </button>
          <button type="button" className="vb-pill vb-text" onClick={closeVoice}>
            <X size={13} />
            <span>Back to text</span>
          </button>
        </div>
        <div ref={dockRef} className={`vo-dock${dockVisible ? '' : ' vo-dock-hidden'}`} aria-hidden={!dockVisible}>
          {orbTuneOpen && (
            <div className="vo-drawer" id="voice-orb-tune">
              <label className="vo-slider-group">
                <span className="vo-slider-head"><span>Blur Depth</span><span className="vo-slider-val">{settings.orbBlur}px</span></span>
                <input type="range" className="vo-slider" aria-label="Blur depth" min={18} max={90} step={1} value={settings.orbBlur} onChange={(e) => { update({ orbBlur: Number(e.target.value) }); revealDock(); }} />
              </label>
              <label className="vo-slider-group">
                <span className="vo-slider-head"><span>Motion Speed</span><span className="vo-slider-val">{settings.orbSpeed.toFixed(1)}×</span></span>
                <input type="range" className="vo-slider" aria-label="Motion speed" min={0.2} max={2.6} step={0.1} value={settings.orbSpeed} onChange={(e) => { update({ orbSpeed: Number(e.target.value) }); revealDock(); }} />
              </label>
              <label className="vo-slider-group">
                <span className="vo-slider-head"><span>Orb Size</span><span className="vo-slider-val">{settings.orbSize}px</span></span>
                <input type="range" className="vo-slider" aria-label="Orb size" min={160} max={340} step={5} value={settings.orbSize} onChange={(e) => { update({ orbSize: Number(e.target.value) }); revealDock(); }} />
              </label>
              <label className="vo-slider-group">
                <span className="vo-slider-head"><span>Glow Intensity</span><span className="vo-slider-val">{Math.round(settings.orbGlow * 100)}%</span></span>
                <input type="range" className="vo-slider" aria-label="Glow intensity" min={0.3} max={1.6} step={0.05} value={settings.orbGlow} onChange={(e) => { update({ orbGlow: Number(e.target.value) }); revealDock(); }} />
              </label>
            </div>
          )}
          <div className="vo-dock-bar">
            <div className="vo-swatches" role="group" aria-label="Orb colour theme">
              {ORB_THEME_ORDER.map((key) => {
                const t = ORB_THEMES[key];
                return (
                  <button
                    key={key}
                    type="button"
                    className={`vo-swatch ${settings.orbTheme === key ? 'active' : ''}`}
                    style={{ background: `linear-gradient(135deg, ${t.c1}, ${t.c2}, ${t.c3})` }}
                    onClick={() => { update({ orbTheme: key }); revealDock(); }}
                    aria-label={`${t.name} theme`}
                    aria-pressed={settings.orbTheme === key}
                    title={t.name}
                  />
                );
              })}
            </div>
            <span className="vo-dock-divider" aria-hidden="true" />
            <button
              type="button"
              className={`vo-tune ${orbTuneOpen ? 'active' : ''}`}
              onClick={() => { setOrbTuneOpen((v) => !v); revealDock(); }}
              aria-label="Fine-tune orb appearance"
              aria-expanded={orbTuneOpen}
              aria-controls="voice-orb-tune"
              title="Fine-tune orb parameters"
            >
              <SlidersHorizontal size={15} />
            </button>
          </div>
        </div>
      </div>
      {tour !== null && <UltronTour key={tour} start={tour} name={assistantName} onClose={closeTour} />}
    </section>
  );
}

const VB_CSS = `
.vb{--acc:#7dd3fc;width:100%;max-width:var(--chat-max-width,860px);margin:0 auto;padding:0 16px 14px;box-sizing:border-box;color:#1e293b;font-family:inherit}
.vb *{box-sizing:border-box}
.vb-card{position:relative;overflow:visible;display:flex;flex-direction:column;align-items:center;min-height:296px;padding:14px 12px 10px;border-radius:28px;border:0;background:transparent;box-shadow:none;animation:vb-rise .34s cubic-bezier(.2,.8,.2,1) both}
.vb-close{position:absolute;top:8px;right:8px;z-index:5;display:grid;place-items:center;width:36px;height:36px;border-radius:50%;border:1px solid rgba(255,255,255,.14);background:rgba(12,14,24,.55);backdrop-filter:blur(18px) saturate(160%);-webkit-backdrop-filter:blur(18px) saturate(160%);color:rgba(255,255,255,.88);cursor:pointer;box-shadow:0 6px 20px rgba(0,0,0,.18);transition:background .18s,border-color .18s,color .18s}
.vb-close:hover{background:rgba(30,41,59,.75);border-color:rgba(165,243,252,.5);color:#fff}
.vb-stage{position:relative;display:grid;place-items:center;width:252px;max-width:100%;aspect-ratio:1;margin-top:2px}
.vb-sphere:focus-visible,.vb-close:focus-visible,.vb-pill:focus-visible,.vo-slider:focus-visible,.vo-swatch:focus-visible,.vo-tune:focus-visible{outline:2px solid #7dd3fc;outline-offset:4px}
.vb-copy{position:relative;z-index:2;display:flex;flex-direction:column;align-items:center;gap:6px;text-align:center;max-width:min(540px,92%);margin-top:2px}
.vb-status{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border-radius:999px;border:1px solid rgba(255,255,255,.12);background:rgba(12,14,24,.56);backdrop-filter:blur(18px) saturate(160%);-webkit-backdrop-filter:blur(18px) saturate(160%);box-shadow:0 8px 24px rgba(0,0,0,.14);font-size:11px;font-weight:600;letter-spacing:.2em;text-transform:uppercase;color:rgba(255,255,255,.9)}
.vb-dot{width:7px;height:7px;border-radius:50%;background:#7dd3fc;box-shadow:0 0 12px #38bdf8}
.vb-listening .vb-dot,.vb-speaking .vb-dot,.vb-thinking .vb-dot{animation:vb-pulse 1.3s ease-in-out infinite}
.vb-live{margin:0;min-height:1.5em;padding:6px 14px;border-radius:999px;border:1px solid rgba(15,23,42,.08);background:rgba(255,255,255,.62);backdrop-filter:blur(14px) saturate(140%);-webkit-backdrop-filter:blur(14px) saturate(140%);font-size:13px;line-height:1.45;color:#1e293b;overflow-wrap:anywhere}
.vb-error{margin:2px 0 0;padding:7px 12px;border-radius:12px;border:1px solid rgba(248,113,113,.42);background:rgba(254,226,226,.88);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);color:#991b1b;font-size:12px;line-height:1.45}
.vb-notice{margin:0;padding:4px 12px;border-radius:999px;background:rgba(255,255,255,.55);color:#475569;font-size:11px;line-height:1.4}
.vb-controls{position:relative;z-index:2;display:flex;align-items:center;justify-content:center;gap:8px;margin-top:8px;flex-wrap:wrap}
.vb-pill{display:inline-flex;align-items:center;gap:6px;height:34px;padding:0 14px;border-radius:999px;border:1px solid rgba(255,255,255,.14);background:rgba(12,14,24,.56);backdrop-filter:blur(20px) saturate(160%);-webkit-backdrop-filter:blur(20px) saturate(160%);color:rgba(255,255,255,.88);font:500 11px/1 inherit;letter-spacing:.03em;cursor:pointer;box-shadow:0 8px 22px rgba(0,0,0,.16);transition:background .18s,border-color .18s,color .18s}
.vb-pill:hover{background:rgba(30,41,59,.75);border-color:rgba(165,243,252,.45);color:#fff}
.vb-pill.on{border-color:rgba(125,211,252,.55);background:rgba(14,116,144,.58);color:#f0f9ff;box-shadow:0 8px 22px rgba(0,0,0,.16),0 0 18px rgba(34,211,238,.22)}
.vb-text{opacity:.9}
.vo-dock{position:relative;z-index:2;display:flex;flex-direction:column;align-items:center;gap:10px;width:min(100%,520px);margin-top:10px;transition:opacity .25s ease,transform .25s ease}
.vo-dock.vo-dock-hidden{opacity:0;transform:translateY(6px);pointer-events:none}
.vo-drawer{width:100%;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px 24px;padding:14px 18px;border-radius:20px;border:1px solid rgba(255,255,255,.12);background:rgba(12,14,24,.62);backdrop-filter:blur(26px) saturate(180%);-webkit-backdrop-filter:blur(26px) saturate(180%);box-shadow:0 20px 55px rgba(0,0,0,.35),inset 0 1px 0 rgba(255,255,255,.1);animation:vo-drawer .28s cubic-bezier(.22,1,.36,1) both}
.vo-slider-group{display:flex;flex-direction:column;gap:7px;min-width:0}
.vo-slider-head{display:flex;align-items:center;justify-content:space-between;gap:10px;font-size:11px;line-height:1.2;color:rgba(255,255,255,.66);letter-spacing:.02em}
.vo-slider-val{font-variant-numeric:tabular-nums;font-weight:500;color:rgba(255,255,255,.94);flex-shrink:0}
input[type="range"].vo-slider{-webkit-appearance:none;appearance:none;width:100%;height:4px;margin:0;border-radius:999px;background:rgba(255,255,255,.18);outline:none;cursor:pointer}
input[type="range"].vo-slider::-webkit-slider-thumb{-webkit-appearance:none;appearance:none;width:14px;height:14px;border-radius:50%;border:0;background:#fff;box-shadow:0 0 12px rgba(255,255,255,.65),0 2px 6px rgba(0,0,0,.4);transition:transform .15s ease}
input[type="range"].vo-slider::-webkit-slider-thumb:hover{transform:scale(1.18)}
input[type="range"].vo-slider::-moz-range-thumb{width:14px;height:14px;border:0;border-radius:50%;background:#fff;box-shadow:0 0 12px rgba(255,255,255,.65),0 2px 6px rgba(0,0,0,.4)}
.vo-dock-bar{display:flex;align-items:center;justify-content:center;gap:10px;flex-wrap:wrap;padding:7px 12px;border-radius:999px;border:1px solid rgba(255,255,255,.12);background:rgba(12,14,24,.62);backdrop-filter:blur(24px) saturate(180%);-webkit-backdrop-filter:blur(24px) saturate(180%);box-shadow:0 18px 46px rgba(0,0,0,.28),inset 0 1px 0 rgba(255,255,255,.12)}
.vo-swatches{display:flex;align-items:center;gap:8px}
.vo-swatch{width:22px;height:22px;padding:0;border-radius:50%;border:1.5px solid rgba(255,255,255,.28);cursor:pointer;flex-shrink:0;transition:transform .2s ease,box-shadow .2s ease,border-color .2s ease}
.vo-swatch:hover{transform:scale(1.16)}
.vo-swatch.active{border-color:#fff;transform:scale(1.12);box-shadow:0 0 0 2.5px rgba(255,255,255,.22),0 0 14px rgba(125,211,252,.5)}
.vo-dock-divider{width:1px;height:22px;background:rgba(255,255,255,.14);flex-shrink:0}
.vo-tune{width:32px;height:32px;padding:0;border-radius:50%;border:1px solid rgba(255,255,255,.1);background:rgba(255,255,255,.06);color:rgba(255,255,255,.82);display:inline-flex;align-items:center;justify-content:center;cursor:pointer;flex-shrink:0;transition:background .2s,color .2s}
.vo-tune:hover,.vo-tune.active{background:rgba(255,255,255,.18);color:#fff}
@keyframes vb-rise{from{opacity:0;transform:translateY(10px) scale(.985)}to{opacity:1;transform:none}}
@keyframes vo-drawer{from{opacity:0;transform:translateY(8px) scale(.98)}to{opacity:1;transform:none}}
@keyframes vb-pulse{50%{opacity:.35;transform:scale(.82)}}
@media (max-width:640px){
  .vb{padding:0 8px 8px}
  .vb-card{min-height:264px;padding:12px 8px 8px;border-radius:22px}
  .vb-live{font-size:12px}
  .vb-controls{margin-top:6px;gap:6px}
  .vb-pill{padding:0 10px;gap:5px}
  .vo-drawer{grid-template-columns:1fr;gap:12px;padding:12px 14px}
}
@media (prefers-reduced-motion:reduce){
  .vb-card,.vb-dot,.vo-drawer{animation:none!important}
  .vb-close,.vb-pill,.vo-swatch,.vo-tune,.vo-dock,input[type="range"].vo-slider::-webkit-slider-thumb{transition:none}
}
`;
const CSS = `
/* Shared setup/voice-print tour styles (the old full-screen HUD styles are gone). */
.vb{--line:rgba(255,205,170,.28);--text:#f4e9e3;--muted:#c9a796}
.jv-scrim{position:fixed;inset:0;background:rgba(0,0,0,.62);display:flex;justify-content:center;align-items:center;z-index:40;animation:jv-fade .2s ease-out}
.jv-panel{display:flex;flex-direction:column;gap:12px;padding:16px 18px;border:1px solid var(--line);border-radius:14px;background:rgba(20,12,11,.94);backdrop-filter:blur(6px);position:relative;color:var(--text)}
.jv-icon{display:grid;place-items:center;width:44px;height:44px;border:1px solid var(--line);border-radius:10px;background:transparent;color:var(--text);cursor:pointer;transition:background .2s,border-color .2s}
.jv-icon:hover:not(:disabled){background:rgba(255,180,140,.14);border-color:#ffb892}
.jv-icon:disabled{opacity:.4;cursor:default}
.jv-scrim button:focus-visible{outline:2px solid #ffb892;outline-offset:2px}
.jv-reset{height:44px;padding:0 18px;border:1px solid var(--line);border-radius:10px;background:transparent;color:var(--muted);cursor:pointer}
.jv-reset:hover{color:var(--text);border-color:#ffb892}
.jv-go{border-color:#ffb892!important;color:var(--text)!important;background:rgba(255,184,146,.18)!important}
.jv-go:disabled{opacity:.4;cursor:default}
.jv-tour{width:min(560px,calc(100% - 32px));max-height:calc(100% - 48px);overflow-y:auto;padding:24px 28px;font-size:15px;line-height:1.55}
.jv-tour h2{margin:0;font:600 15px/1.2 "Cascadia Mono",Consolas,monospace;letter-spacing:.25em;text-transform:uppercase;color:#ffb892}
.jv-tour p,.jv-tour ul{margin:0;color:var(--muted)}
.jv-tour ul{padding-left:20px;display:flex;flex-direction:column;gap:6px}
.jv-tour b{color:var(--text)}
.jv-tour kbd{padding:1px 6px;border:1px solid var(--line);border-radius:4px;font:12px "Cascadia Mono",Consolas,monospace}
.jv-tour-dots{display:flex;gap:6px}
.jv-tour-dots span{width:24px;height:4px;border-radius:2px;background:var(--line)}
.jv-tour-dots .done{background:rgba(255,184,146,.5)}
.jv-tour-dots .on{background:#ffb892}
.jv-tour-count{color:var(--muted);font-size:12px;letter-spacing:.08em}
.jv-tour-foot{display:flex;gap:10px;margin-top:8px}
.jv-tour-foot span{flex:1}
.jv-skills{margin:0;display:flex;flex-direction:column;gap:8px}
.jv-skills div{display:grid;grid-template-columns:130px 1fr;gap:12px}
.jv-skills dt{color:#ffb892;font:600 12px/1.6 "Cascadia Mono",Consolas,monospace;letter-spacing:.06em;text-transform:uppercase}
.jv-skills dd{margin:0;color:var(--muted);font-size:14px;line-height:1.45}
.jv-skills small{display:block;color:var(--text);font-size:13px}
.jv-voice{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:8px}
.jv-voice li{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:10px 12px;border:1px solid var(--line);border-radius:10px}
.jv-voice li.next{border-color:rgba(255,184,146,.6)}
.jv-voice li.rec{border-color:#ffb892;box-shadow:0 0 16px rgba(255,184,146,.35)}
.jv-voice li.ok .jv-icon{color:#4ade80}
.jv-voice-line{flex:1;min-width:0;color:var(--text)}
.jv-voice-rec{width:100%;color:#ffb892;animation:jv-blink 1s infinite}
.jv-voice-actions{display:flex;gap:10px}
.jv-voice-status{min-height:1.5em;color:var(--text)!important}
@keyframes jv-blink{50%{opacity:.35}}
@keyframes jv-fade{from{opacity:0}}
@media (prefers-reduced-motion:reduce){
  .jv-scrim,.jv-voice-rec{animation:none!important}
}
`;
