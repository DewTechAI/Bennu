import { useState, useRef, useEffect, useCallback, useMemo } from 'react';
import { Search, Cpu, X, Download, Loader2, Trash2, Check, Cloud, Key, Eye, EyeOff, BookOpen, RefreshCw, ExternalLink } from 'lucide-react';
import { useAppStore } from '../lib/store';
import {
  pullModel,
  startModelPull,
  fetchModelPulls,
  searchHfModels,
  fetchStrataCatalog,
  fetchModelPresets,
  fetchHfScan,
  deleteModel,
  fetchModels,
  preloadModel,
  isTauri,
  getCloudKeyStatus,
  saveCloudKey,
  getCustomProviders,
  saveCustomProvider,
  deleteCustomProvider,
  fetchOpenRouterModels,
  type CustomProvider,
  type OpenRouterModel,
  type PullJob,
  type HfModel,
  type HfCategoryInfo,
  type StrataFamily,
  type StrataCatalogResponse,
  type PresetModule,
  type ModelPresetsResponse,
  type HfScanResponse,
} from '../lib/api';
import { externalLinkProps } from '../lib/externalLinks';
import { normalizeModelRef, hfTarget, HF_QUANTS } from '../lib/modelRefs';
import {
  HF_CATEGORY_DESCRIPTIONS,
  buildCategoryChips,
  groupHfModels,
  hfCategoryLabel,
} from '../lib/hfCategories';

/** Popular models that users can download from the catalogue. */
const CATALOGUE_MODELS = [
  { id: 'qwen3.5:0.8b', size: '~1 GB', desc: 'Qwen 3.5 0.8B — fast, lightweight' },
  { id: 'qwen3.5:2b', size: '~2.7 GB', desc: 'Qwen 3.5 2B' },
  { id: 'qwen3.5:4b', size: '~3.4 GB', desc: 'Qwen 3.5 4B — recommended default' },
  { id: 'qwen3.5:9b', size: '~6.6 GB', desc: 'Qwen 3.5 9B' },
  { id: 'qwen3.5:27b', size: '~17 GB', desc: 'Qwen 3.5 27B' },
  { id: 'qwen3.5:35b', size: '~24 GB', desc: 'Qwen 3.5 35B' },
  { id: 'qwen3.5:122b', size: '~81 GB', desc: 'Qwen 3.5 122B — largest' },
  { id: 'llama3.3:latest', size: '~4.9 GB', desc: 'Llama 3.3 8B' },
  { id: 'mistral:latest', size: '~4.1 GB', desc: 'Mistral 7B' },
  { id: 'gemma3:latest', size: '~3.3 GB', desc: 'Gemma 3 4B' },
  { id: 'deepseek-r1:7b', size: '~4.7 GB', desc: 'DeepSeek R1 7B' },
  { id: 'phi4:latest', size: '~9.1 GB', desc: 'Phi-4 14B' },
];

const PRESET_OPTIONS = [
  { id: 'gemini', label: 'Gemini' },
  { id: 'gemini-neon', label: 'Gemini Neon' },
  { id: 'chatgpt-astra-6-3', label: 'ChatGPT-Astra-6.3' },
  { id: 'chatgpt-astra-6', label: 'ChatGPT-Astra-6' },
  { id: 'claude-code', label: 'Claude Code' },
  { id: 'codex', label: 'Codex' },
];

/** Cloud provider definitions */
interface CloudProvider {
  name: string;
  envKey: string;
  models: Array<{ id: string; desc: string }>;
}

const CLOUD_PROVIDERS: CloudProvider[] = [
  {
    name: 'OpenAI',
    envKey: 'OPENAI_API_KEY',
    models: [
      { id: 'gpt-4o', desc: 'GPT-4o — fast, multimodal' },
      { id: 'gpt-4o-mini', desc: 'GPT-4o Mini — cheap, fast' },
      { id: 'o3-mini', desc: 'o3-mini — reasoning' },
    ],
  },
  {
    name: 'Anthropic',
    envKey: 'ANTHROPIC_API_KEY',
    models: [
      { id: 'claude-sonnet-4-6', desc: 'Claude Sonnet 4.6 — balanced' },
      { id: 'claude-opus-4-6', desc: 'Claude Opus 4.6 — most capable' },
      { id: 'claude-haiku-4-5', desc: 'Claude Haiku 4.5 — fastest' },
    ],
  },
  {
    name: 'Google',
    envKey: 'GEMINI_API_KEY',
    models: [
      { id: 'gemini-3.8-flash', desc: 'Gemini 3.8 Flash — fast' },
      { id: 'gemini-3.1-pro-preview', desc: 'Gemini 3.1 Pro Preview — reasoning' },
      { id: 'gemini-3.1-flash-lite', desc: 'Gemini 3.1 Flash Lite — lightweight' },
    ],
  },
  {
    name: 'OpenRouter',
    envKey: 'OPENROUTER_API_KEY',
    models: [
      { id: 'openrouter/auto', desc: 'Auto — best model for the task' },
      { id: 'openrouter/anthropic/claude-sonnet-4.5', desc: 'Claude Sonnet 4.5 via OpenRouter' },
      { id: 'openrouter/deepseek/deepseek-r1-0528', desc: 'DeepSeek R1 via OpenRouter' },
    ],
  },
  {
    name: 'Atlas Cloud',
    envKey: 'ATLASCLOUD_API_KEY',
    models: [
      { id: 'atlascloud/openai/gpt-4.1-mini', desc: 'GPT-4.1 Mini via Atlas Cloud' },
      { id: 'atlascloud/deepseek-ai/deepseek-v3.2', desc: 'DeepSeek V3.2 via Atlas Cloud' },
      { id: 'atlascloud/Qwen/Qwen3-235B-A22B-Instruct-2507', desc: 'Qwen3 235B via Atlas Cloud' },
    ],
  },
];

type Tab = 'installed' | 'catalogue' | 'hf' | 'cloud';

const GUIDE_KEY = 'ultron-model-guide-dismissed';

function jobDetail(job: PullJob): string {
  return [
    job.downloaded && job.total ? `${job.downloaded} / ${job.total}` : job.downloaded,
    job.speed,
    job.eta ? `${job.eta} left` : '',
  ]
    .filter(Boolean)
    .join(' · ');
}

export function CommandPalette() {
  const [query, setQuery] = useState('');
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [tab, setTab] = useState<Tab>('installed');
  const [pulling, setPulling] = useState<string | null>(null);
  const [pullJobs, setPullJobs] = useState<PullJob[]>([]);
  const handledFinishedRef = useRef<Set<string>>(new Set());
  const finishedInitializedRef = useRef(false);
  const [pullError, setPullError] = useState<string | null>(null);
  const [pullSuccess, setPullSuccess] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const [customModel, setCustomModel] = useState('');
  const [guideDismissed, setGuideDismissed] = useState<boolean>(() => {
    try {
      return localStorage.getItem(GUIDE_KEY) === '1';
    } catch {
      return false;
    }
  });
  const [hfModels, setHfModels] = useState<HfModel[]>([]);
  const [hfLoading, setHfLoading] = useState(false);
  const [hfSource, setHfSource] = useState('');
  const [hfWarning, setHfWarning] = useState<string | null>(null);
  const [hfError, setHfError] = useState<string | null>(null);
  const [hfQuant, setHfQuant] = useState<string>('Q4_K_M');
  const [hfCategory, setHfCategory] = useState<string>('all');
  const [hfFacets, setHfFacets] = useState<HfCategoryInfo[]>([]);
  const [strataFamilies, setStrataFamilies] = useState<StrataFamily[]>([]);
  const [strataMeta, setStrataMeta] = useState<StrataCatalogResponse | null>(null);
  const [strataLoading, setStrataLoading] = useState(false);
  const [strataError, setStrataError] = useState<string | null>(null);
  const [presetSelected, setPresetSelected] = useState<string>('');
  const [presetsData, setPresetsData] = useState<ModelPresetsResponse | null>(null);
  const [presetsLoading, setPresetsLoading] = useState(false);
  const [presetsError, setPresetsError] = useState<string | null>(null);
  const presetsRequested = useRef(false);
  const [hfScan, setHfScan] = useState<HfScanResponse | null>(null);
  const [hfScanLoading, setHfScanLoading] = useState(false);
  const [hfScanError, setHfScanError] = useState<string | null>(null);
  const hfScanRequested = useRef(false);
  const [showKeys, setShowKeys] = useState<Record<string, boolean>>({});
  const [apiKeys, setApiKeys] = useState<Record<string, string>>({});
  const [cloudKeyStatus, setCloudKeyStatus] = useState<Record<string, boolean>>({});
  const [cloudKeyError, setCloudKeyError] = useState<string | null>(null);
  const [savingKey, setSavingKey] = useState<string | null>(null);
  const [openRouterModels, setOpenRouterModels] = useState<OpenRouterModel[]>([]);
  const [openRouterLoading, setOpenRouterLoading] = useState(false);
  const [openRouterError, setOpenRouterError] = useState<string | null>(null);
  const [openRouterSource, setOpenRouterSource] = useState('');
  const [openRouterLoaded, setOpenRouterLoaded] = useState(false);
  const [openRouterQuery, setOpenRouterQuery] = useState('');
  const [customProviders, setCustomProviders] = useState<CustomProvider[]>([]);
  const [customEditingId, setCustomEditingId] = useState<string | null>(null);
  const [customName, setCustomName] = useState('');
  const [customBaseUrl, setCustomBaseUrl] = useState('');
  const [customApiKey, setCustomApiKey] = useState('');
  const [customModels, setCustomModels] = useState('');
  const [customSaving, setCustomSaving] = useState(false);
  const [customDeleting, setCustomDeleting] = useState<string | null>(null);
  const [customProviderError, setCustomProviderError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const models = useAppStore((s) => s.models);
  const selectedModel = useAppStore((s) => s.selectedModel);
  const setSelectedModel = useAppStore((s) => s.setSelectedModel);
  const setModels = useAppStore((s) => s.setModels);
  const setCommandPaletteOpen = useAppStore((s) => s.setCommandPaletteOpen);

  const installedIds = new Set(models.map((m) => m.id));
  const desktopKeyStorage = isTauri();

  const refreshCloudKeyStatus = useCallback(async () => {
    try {
      setCloudKeyStatus(await getCloudKeyStatus());
      setCloudKeyError(null);
    } catch (e: any) {
      setCloudKeyStatus({});
      setCloudKeyError(e?.message || 'Failed to read cloud key status');
    }
  }, []);

  const loadOpenRouterModels = useCallback(async (refresh = false) => {
    setOpenRouterLoading(true);
    setOpenRouterError(null);
    try {
      const result = await fetchOpenRouterModels(refresh);
      setOpenRouterModels(result.models);
      setOpenRouterSource(result.source);
      if (result.warning) {
        setOpenRouterError(
          `Live OpenRouter catalog unavailable (${result.warning}). Showing cached/fallback models.`,
        );
      }
    } catch (e: any) {
      setOpenRouterError(e?.message || 'Failed to load OpenRouter models');
    } finally {
      setOpenRouterLoading(false);
    }
  }, []);

  const loadCustomProviders = useCallback(async () => {
    try {
      setCustomProviders(await getCustomProviders());
    } catch (e: any) {
      setCustomProviderError(e?.message || 'Failed to load custom providers');
    }
  }, []);

  const loadPresets = useCallback(async () => {
    setPresetsLoading(true);
    setPresetsError(null);
    try {
      const data = await fetchModelPresets();
      setPresetsData(data);
    } catch (e: any) {
      setPresetsError(e?.message || 'Failed to check assistant presets');
    } finally {
      setPresetsLoading(false);
    }
  }, []);

  // Check system hardware + live Hugging Face matches once when the download
  // tabs are first opened (the backend caches results for a few minutes).
  useEffect(() => {
    if (tab !== 'catalogue' && tab !== 'hf') return;
    if (presetsRequested.current) return;
    presetsRequested.current = true;
    void loadPresets();
  }, [tab, loadPresets]);

  const loadHfScan = useCallback(async (refresh = false) => {
    setHfScanLoading(true);
    setHfScanError(null);
    try {
      const data = await fetchHfScan(refresh);
      setHfScan(data);
    } catch (e: any) {
      setHfScanError(e?.message || 'Failed to scan Hugging Face');
    } finally {
      setHfScanLoading(false);
    }
  }, []);

  // Automatically scan Hugging Face for top/largest GGUF modules when the
  // download tab opens; the backend caches the scan for a few minutes.
  useEffect(() => {
    if (tab !== 'hf') return;
    if (hfScanRequested.current) return;
    hfScanRequested.current = true;
    void loadHfScan();
  }, [tab, loadHfScan]);

  const openRouterFallbackModels: OpenRouterModel[] = (CLOUD_PROVIDERS
    .find((p) => p.envKey === 'OPENROUTER_API_KEY')?.models || []).map((m) => ({
      id: m.id,
      model_id: m.id,
      name: m.desc,
      description: m.desc,
      free: false,
    }));
  const openRouterCatalog = openRouterModels.length > 0 ? openRouterModels : openRouterFallbackModels;
  const openRouterQueryLower = openRouterQuery.trim().toLowerCase();
  const filteredOpenRouter = openRouterQueryLower
    ? openRouterCatalog.filter((m) =>
        m.model_id.toLowerCase().includes(openRouterQueryLower) ||
        m.name.toLowerCase().includes(openRouterQueryLower) ||
        m.description.toLowerCase().includes(openRouterQueryLower),
      )
    : openRouterCatalog;
  const visibleOpenRouter = filteredOpenRouter.slice(0, 120);
  const hasOpenRouterKey = !!cloudKeyStatus.OPENROUTER_API_KEY;

  const formatOpenRouterMeta = (m: OpenRouterModel) => {
    const parts: string[] = [m.model_id];
    if (m.context_length) {
      const ctx = m.context_length >= 1_000_000
        ? `${Math.round(m.context_length / 100_000) / 10}M`
        : m.context_length >= 1000
        ? `${Math.round(m.context_length / 100) / 10}K`
        : String(m.context_length);
      parts.push(`${ctx} ctx`);
    }
    if (m.free) {
      parts.push('free');
    } else if (m.prompt_price != null || m.completion_price != null) {
      const fmt = (v?: number | null) =>
        v == null ? '?' : `$${Number(v.toFixed(v > 0 && v < 0.01 ? 4 : 2))}`;
      parts.push(`${fmt(m.prompt_price)} / ${fmt(m.completion_price)} per 1M`);
    }
    return parts.join(' · ');
  };

  const filtered = tab === 'installed'
    ? (query
        ? models.filter((m) => m.id.toLowerCase().includes(query.toLowerCase()))
        : models)
    : tab === 'catalogue'
    ? CATALOGUE_MODELS.filter((m) =>
        !installedIds.has(m.id) &&
        (!query || m.id.toLowerCase().includes(query.toLowerCase()) || m.desc.toLowerCase().includes(query.toLowerCase()))
      )
    : []; // cloud tab doesn't use filtered

  useEffect(() => {
    inputRef.current?.focus();
    // Refresh installed models whenever the picker opens so newly
    // auto-downloaded models show up with their exact names.
    fetchModels()
      .then((m) => setModels(m))
      .catch(() => {});
  }, [setModels]);

  useEffect(() => {
    void refreshCloudKeyStatus();
    void loadCustomProviders();
  }, [refreshCloudKeyStatus, loadCustomProviders]);

  useEffect(() => {
    if (tab === 'cloud') {
      void refreshCloudKeyStatus();
      void loadCustomProviders();
    }
  }, [tab, refreshCloudKeyStatus, loadCustomProviders]);

  useEffect(() => {
    if (tab !== 'cloud' || !hasOpenRouterKey || openRouterLoaded) return;
    setOpenRouterLoaded(true);
    void loadOpenRouterModels(false);
  }, [tab, hasOpenRouterKey, openRouterLoaded, loadOpenRouterModels]);

  useEffect(() => {
    setSelectedIdx(0);
  }, [query, tab]);

  useEffect(() => {
    if (pullSuccess) {
      const t = setTimeout(() => setPullSuccess(null), 3000);
      return () => clearTimeout(t);
    }
  }, [pullSuccess]);

  // Poll download jobs while the picker is open; progress fills both the
  // download button and the sidebar corner. Finished jobs refresh the model
  // list, select the new model and log the result exactly once.
  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const data = await fetchModelPulls();
        if (cancelled) return;
        const jobs = Array.isArray(data.jobs) ? data.jobs : [];
        setPullJobs(jobs);
        const keys = (job: PullJob) => job.id || job.model;
        if (!finishedInitializedRef.current) {
          finishedInitializedRef.current = true;
          for (const job of jobs) {
            if (job.state === 'done' || job.state === 'error') {
              handledFinishedRef.current.add(keys(job));
            }
          }
        } else {
          for (const job of jobs) {
            if (job.state !== 'done' && job.state !== 'error') continue;
            const key = keys(job);
            if (handledFinishedRef.current.has(key)) continue;
            handledFinishedRef.current.add(key);
            if (job.state === 'done') {
              setPullSuccess(job.model);
              useAppStore.getState().addLogEntry({
                timestamp: Date.now(), level: 'info', category: 'model',
                message: `Downloaded ${job.model}`,
              });
              fetchModels()
                .then((m) => {
                  setModels(m);
                  setSelectedModel(job.model);
                })
                .catch(() => setSelectedModel(job.model));
            } else {
              const detail = job.message ? `${job.model}: ${job.message}` : job.model;
              setPullError(`Download failed for ${detail}`);
              useAppStore.getState().addLogEntry({
                timestamp: Date.now(), level: 'error', category: 'model',
                message: `Download failed for ${detail}`,
              });
            }
          }
        }
      } catch {
        // Backend restarting — try again on the next tick.
      }
      if (!cancelled) timer = window.setTimeout(tick, 1000);
    };
    void tick();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, [setModels, setSelectedModel]);

  // Search Hugging Face GGUF models (debounced; backend falls back to a
  // curated list when the network/NAT64 link is unavailable). The special
  // "strata" category loads the read-only Strata family catalog instead.
  useEffect(() => {
    if (tab !== 'hf') return;
    let cancelled = false;
    setHfError(null);
    setStrataError(null);
    if (hfCategory === 'strata') {
      setHfLoading(false);
      setStrataLoading(true);
      const timer = window.setTimeout(async () => {
        try {
          const catalog = await fetchStrataCatalog(query);
          if (cancelled) return;
          setStrataFamilies(catalog.families || []);
          setStrataMeta(catalog);
        } catch (e: any) {
          if (cancelled) return;
          setStrataError(e?.message || 'Failed to load Strata catalog');
        } finally {
          if (!cancelled) setStrataLoading(false);
        }
      }, query.trim() ? 250 : 0);
      return () => {
        cancelled = true;
        window.clearTimeout(timer);
      };
    }
    setHfLoading(true);
    setStrataLoading(false);
    const timer = window.setTimeout(async () => {
      try {
        const result = await searchHfModels(query, hfCategory);
        if (cancelled) return;
        setHfModels(result.models || []);
        setHfFacets(result.categories || []);
        setHfSource(result.source || '');
        setHfWarning(result.warning || null);
      } catch (e: any) {
        if (cancelled) return;
        setHfError(e?.message || 'Failed to search Hugging Face');
      } finally {
        if (!cancelled) setHfLoading(false);
      }
    }, query.trim() ? 350 : 0);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [tab, query, hfCategory]);

  const customPreview = useMemo(() => {
    const raw = customModel.trim();
    if (!raw) return { value: '', error: '' };
    try {
      return { value: normalizeModelRef(raw), error: '' };
    } catch (e: any) {
      return { value: '', error: e?.message || 'Invalid model reference' };
    }
  }, [customModel]);

  const activeJobs = pullJobs.filter(
    (j) => j.state === 'queued' || j.state === 'starting' || j.state === 'pulling',
  );
  const activeFor = (modelId: string) =>
    activeJobs.find(
      (j) => j.model === modelId || j.model.toLowerCase() === modelId.toLowerCase(),
    );
  const isHfInstalled = (repo: string) => {
    const base = `hf.co/${repo}`.toLowerCase();
    return [...installedIds].some(
      (id) => id.toLowerCase() === base || id.toLowerCase().startsWith(`${base}:`),
    );
  };

  const dismissGuide = () => {
    setGuideDismissed(true);
    try {
      localStorage.setItem(GUIDE_KEY, '1');
    } catch {
      // Storage unavailable — the guide stays dismissed for this session.
    }
  };

  const handleSelect = async (modelId: string, owner?: string) => {
    const previousModel = selectedModel;
    setSelectedModel(modelId);
    setCommandPaletteOpen(false);

    if (modelId !== previousModel) {
      const { setModelLoading, addLogEntry } = useAppStore.getState();
      setModelLoading(true);
      addLogEntry({ timestamp: Date.now(), level: 'info', category: 'model', message: `Switching to ${modelId}...` });
      try {
        await preloadModel(modelId, owner);
        addLogEntry({ timestamp: Date.now(), level: 'info', category: 'model', message: `${modelId} loaded` });
      } catch (e: any) {
        addLogEntry({ timestamp: Date.now(), level: 'error', category: 'model', message: `Failed to load ${modelId}: ${e.message}` });
      } finally {
        setModelLoading(false);
      }
    }
  };

  const refreshModels = async () => {
    try {
      const m = await fetchModels();
      setModels(m);
    } catch {}
  };

  const handlePull = async (modelInput: string) => {
    setPullError(null);
    setPullSuccess(null);
    let modelId: string;
    try {
      modelId = normalizeModelRef(modelInput);
    } catch (e: any) {
      setPullError(e?.message || 'Invalid model reference');
      return;
    }
    if (isTauri()) {
      // Desktop shell pulls via the Rust command (no streaming progress).
      setPulling(modelId);
      try {
        await pullModel(modelId);
        setPullSuccess(modelId);
        useAppStore.getState().addLogEntry({
          timestamp: Date.now(), level: 'info', category: 'model',
          message: `Downloaded ${modelId}`,
        });
        await refreshModels();
        setSelectedModel(modelId);
      } catch (e: any) {
        setPullError(e.message || 'Download failed');
        useAppStore.getState().addLogEntry({
          timestamp: Date.now(), level: 'error', category: 'model',
          message: `Download failed for ${modelId}: ${e.message}`,
        });
      } finally {
        setPulling(null);
      }
      return;
    }
    try {
      const result = await startModelPull(modelId);
      if (result.job) {
        const started = result.job;
        setPullJobs((prev) => [...prev.filter((j) => j.id !== started.id), started]);
      }
      useAppStore.getState().addLogEntry({
        timestamp: Date.now(), level: 'info', category: 'model',
        message: `Download started: ${result.model || modelId}`,
      });
    } catch (e: any) {
      setPullError(e?.message || 'Download failed');
      useAppStore.getState().addLogEntry({
        timestamp: Date.now(), level: 'error', category: 'model',
        message: `Download failed for ${modelInput}: ${e?.message || e}`,
      });
    }
  };

  const handleDelete = async (modelId: string) => {
    setDeleting(modelId);
    try {
      await deleteModel(modelId);
      useAppStore.getState().addLogEntry({
        timestamp: Date.now(), level: 'info', category: 'model',
        message: `Deleted ${modelId}`,
      });
      await refreshModels();
      if (selectedModel === modelId) {
        const remaining = models.filter((m) => m.id !== modelId);
        if (remaining.length > 0) setSelectedModel(remaining[0].id);
      }
    } catch {} finally {
      setDeleting(null);
    }
  };

  const handleCustomPull = async () => {
    const name = customModel.trim();
    if (!name) return;
    let target: string;
    try {
      target = normalizeModelRef(name);
    } catch {
      return; // error already shown under the input
    }
    await handlePull(target);
    setCustomModel('');
  };

  const handleSaveKey = async (provider: CloudProvider, value: string) => {
    const keyValue = value.trim();
    setSavingKey(provider.envKey);
    setCloudKeyError(null);

    try {
      await saveCloudKey(provider.envKey, keyValue);
      setApiKeys((prev) => ({ ...prev, [provider.envKey]: '' }));
      await refreshCloudKeyStatus();
      if (provider.envKey === 'OPENROUTER_API_KEY') {
        if (keyValue) {
          setOpenRouterLoaded(true);
          void loadOpenRouterModels(true);
        } else {
          setOpenRouterModels([]);
          setOpenRouterSource('');
          setOpenRouterLoaded(false);
          setOpenRouterError(null);
        }
      }
      useAppStore.getState().addLogEntry({
        timestamp: Date.now(), level: 'info', category: 'model',
        message: `${provider.name} API key ${keyValue ? 'saved' : 'removed'}. Refreshing model list...`,
      });
      await refreshModels();
    } catch (e: any) {
      setCloudKeyError(e?.message || `Failed to save ${provider.name} API key`);
    } finally {
      setSavingKey(null);
    }
  };

  const handleKeyBlur = (provider: CloudProvider) => {
    const draft = apiKeys[provider.envKey] || '';
    if (draft.trim()) void handleSaveKey(provider, draft);
  };

  const resetCustomForm = () => {
    setCustomEditingId(null);
    setCustomName('');
    setCustomBaseUrl('');
    setCustomApiKey('');
    setCustomModels('');
  };

  const handleEditCustomProvider = (provider: CustomProvider) => {
    setCustomProviderError(null);
    setCustomEditingId(provider.id);
    setCustomName(provider.name);
    setCustomBaseUrl(provider.base_url);
    setCustomModels(provider.models.join(', '));
    setCustomApiKey('');
  };

  const handleSaveCustomProvider = async () => {
    setCustomProviderError(null);
    const models = customModels
      .split(/[\n,]+/)
      .map((m) => m.trim())
      .filter(Boolean);
    if (!customName.trim() || !customBaseUrl.trim() || models.length === 0) {
      setCustomProviderError('Name, base URL and at least one model ID are required.');
      return;
    }
    setCustomSaving(true);
    try {
      const providers = await saveCustomProvider({
        ...(customEditingId ? { id: customEditingId } : {}),
        name: customName.trim(),
        base_url: customBaseUrl.trim(),
        models,
        ...(customApiKey.trim() ? { api_key: customApiKey.trim() } : {}),
      });
      setCustomProviders(providers);
      resetCustomForm();
      await refreshCloudKeyStatus();
    } catch (e: any) {
      setCustomProviderError(e?.message || 'Failed to save custom provider');
    } finally {
      setCustomSaving(false);
    }
  };

  const handleDeleteCustomProvider = async (providerId: string) => {
    setCustomProviderError(null);
    setCustomDeleting(providerId);
    try {
      const providers = await deleteCustomProvider(providerId);
      setCustomProviders(providers);
      if (customEditingId === providerId) resetCustomForm();
      await refreshCloudKeyStatus();
    } catch (e: any) {
      setCustomProviderError(e?.message || 'Failed to remove custom provider');
    } finally {
      setCustomDeleting(null);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Escape') {
      setCommandPaletteOpen(false);
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      setSelectedIdx((i) => Math.min(i + 1, filtered.length - 1));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setSelectedIdx((i) => Math.max(i - 1, 0));
    } else if (e.key === 'Enter' && tab === 'installed' && filtered.length > 0) {
      e.preventDefault();
      const model = filtered[selectedIdx] as (typeof models)[number];
      handleSelect(model.id, model.owned_by);
    }
  };

  const TAB_LABELS: Record<Tab, string> = {
    installed: `Installed (${models.length})`,
    catalogue: 'Download',
    hf: 'Hugging Face',
    cloud: 'Cloud Models',
  };

  const showGuide = (tab === 'catalogue' || tab === 'hf') && !guideDismissed;

  const customAdd = (
    <div className="px-4 py-3 mt-1" style={{ borderTop: '1px solid var(--color-border)' }}>
      <div className="text-[11px] mb-2" style={{ color: 'var(--color-text-tertiary)' }}>
        Add a custom model — Ollama name, <code>hf.co/owner/repo:QUANT</code>, or a Hugging Face link:
      </div>
      <div className="flex gap-2">
        <input
          type="text"
          value={customModel}
          onChange={(e) => setCustomModel(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault();
              handleCustomPull();
            }
          }}
          aria-label="Custom model or Hugging Face link"
          placeholder="e.g. codellama:7b or https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
          className="flex-1 text-sm px-3 py-1.5 rounded-lg outline-none min-w-0"
          style={{ background: 'var(--color-bg-secondary)', color: 'var(--color-text)', border: '1px solid var(--color-border)' }}
        />
        {(() => {
          const customJob = customPreview.value ? activeFor(customPreview.value) : undefined;
          const busy = !!customJob || (isTauri() && !!pulling);
          const percent = customJob ? Math.max(0, Math.min(100, Math.round(customJob.percent || 0))) : 0;
          return (
            <button
              onClick={handleCustomPull}
              disabled={!customPreview.value || !!customJob || (isTauri() && !!pulling)}
              className="relative overflow-hidden flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer shrink-0"
              style={{
                background: 'var(--color-accent)',
                color: 'var(--color-on-accent)',
                opacity: (!customPreview.value || busy) ? 0.6 : 1,
              }}
            >
              {customJob && (
                <span
                  aria-hidden="true"
                  className="absolute left-0 top-0 bottom-0"
                  style={{ width: `${percent}%`, background: 'rgba(255,255,255,0.28)', transition: 'width .4s ease' }}
                />
              )}
              <span className="relative flex items-center gap-1.5">
                {customJob ? <><Loader2 size={12} className="animate-spin" /> {percent}%</> : <><Download size={12} /> Pull</>}
              </span>
            </button>
          );
        })()}
      </div>
      {customPreview.error && (
        <div className="text-[11px] mt-1.5" style={{ color: 'var(--color-error)' }}>
          {customPreview.error}
        </div>
      )}
      {customPreview.value && !customPreview.error && (
        <div className="text-[11px] mt-1.5 flex items-center gap-1" style={{ color: 'var(--color-text-secondary)' }}>
          <Check size={11} style={{ color: 'var(--color-success)' }} />
          Will pull <code className="font-mono">{customPreview.value}</code>
        </div>
      )}
    </div>
  );

  const jobRow = (modelId: string, job: PullJob) => {
    const percent = Math.max(0, Math.min(100, Math.round(job.percent || 0)));
    const detail = jobDetail(job);
    return (
      <div className="px-4 pb-2 -mt-1">
        <div
          className="h-1 rounded-full overflow-hidden"
          style={{ background: 'var(--color-border)' }}
          role="progressbar"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={percent}
          aria-label={`Downloading ${modelId}`}
        >
          <div
            style={{
              width: `${percent}%`,
              height: '100%',
              background: 'var(--color-accent)',
              transition: 'width .4s ease',
            }}
          />
        </div>
        <div className="text-[10px] mt-1 truncate" style={{ color: 'var(--color-text-tertiary)' }}>
          {[job.state === 'queued' ? 'Queued' : job.message, detail].filter(Boolean).join(' · ') ||
            `Downloading ${modelId}`}
        </div>
      </div>
    );
  };

  const categoryChips = buildCategoryChips(
    hfFacets,
    hfCategory === 'strata' && strataFamilies.length > 0 ? strataFamilies.length : undefined,
  );
  const hfGroups = groupHfModels(hfModels);

  const hfRow = (item: HfModel) => {
    const target = hfTarget(item.repo, hfQuant);
    const job = activeFor(target);
    const installed = isHfInstalled(item.repo);
    const justInstalled = pullSuccess === target;
    const percent = job ? Math.max(0, Math.min(100, Math.round(job.percent || 0))) : 0;
    const smallTag = (item.categories || []).includes('small') && item.category !== 'small'
      ? 'Small (CPU)'
      : '';
    const sizeGb = item.sizes_gb ? item.sizes_gb[hfQuant] : item.size_gb;
    const meta = [
      sizeGb ? `Download size: ${sizeGb} GB` : '',
      hfCategoryLabel(item.category),
      smallTag,
      item.desc,
      item.downloads ? `${item.downloads.toLocaleString()} downloads` : '',
      item.likes ? `${item.likes} likes` : '',
      target,
    ].filter(Boolean).join(' · ');
    return (
      <div key={item.repo}>
        <div className="flex items-center gap-3 w-full px-4 py-2.5">
          <Download size={16} style={{ color: 'var(--color-text-tertiary)' }} />
          <div className="flex-1 min-w-0">
            <div className="text-sm truncate flex items-center gap-1.5" style={{ color: 'var(--color-text)' }}>
              <a
                {...externalLinkProps(`https://huggingface.co/${item.repo}`)}
                title={`Open ${item.repo} on Hugging Face`}
                data-testid={`hf-link-${item.repo}`}
                className="truncate hover:underline inline-flex items-center gap-1 min-w-0"
                style={{ color: 'inherit' }}
              >
                <span className="truncate">{item.repo}</span>
                <ExternalLink size={10} className="shrink-0" style={{ color: 'var(--color-text-tertiary)' }} />
              </a>
              <span
                className="text-[10px] px-1.5 py-0.5 rounded-full shrink-0"
                style={{ background: 'var(--color-bg-tertiary)', color: 'var(--color-text-secondary)' }}
              >
                {hfCategoryLabel(item.category)}
              </span>
            </div>
            <div className="text-[11px] truncate" data-testid={`hf-meta-${item.repo}`} style={{ color: 'var(--color-text-tertiary)' }}>{meta}</div>
          </div>
          <button
            onClick={() => handlePull(target)}
            disabled={!!job || installed || justInstalled}
            data-testid={`download-hf-${item.repo}`}
            className="relative overflow-hidden flex items-center gap-1.5 px-3 py-1 rounded-lg text-xs font-medium cursor-pointer shrink-0"
            style={{
              background: installed || justInstalled ? 'var(--color-accent-subtle)' : 'var(--color-accent)',
              color: installed || justInstalled ? 'var(--color-accent)' : 'var(--color-on-accent)',
              opacity: (!!job || installed || justInstalled) ? 0.85 : 1,
            }}
          >
            {job && (
              <span
                aria-hidden="true"
                className="absolute left-0 top-0 bottom-0"
                style={{
                  width: `${percent}%`,
                  background: 'rgba(255,255,255,0.28)',
                  transition: 'width .4s ease',
                }}
              />
            )}
            <span className="relative flex items-center gap-1.5">
              {job ? (
                <><Loader2 size={12} className="animate-spin" /> {job.state === 'pulling' ? `${percent}%` : job.state === 'queued' ? 'Queued' : '...'}</>
              ) : installed || justInstalled ? (
                <><Check size={12} /> Installed</>
              ) : (
                <><Download size={12} /> Add</>
              )}
            </span>
          </button>
        </div>
        {job && jobRow(target, job)}
      </div>
    );
  };

  const presetPanelVisible = tab === 'catalogue' || (tab === 'hf' && hfCategory !== 'strata');
  const selectedPreset = presetsData?.presets.find((p) => p.id === presetSelected) || null;
  const presetOptions = presetsData?.presets?.length
    ? presetsData.presets.map((p) => ({ id: p.id, label: p.label }))
    : PRESET_OPTIONS;
  const fitColor = (fit: string) =>
    fit === 'fits'
      ? 'var(--color-success)'
      : fit === 'tight'
        ? '#d97706'
        : fit === 'too_large'
          ? 'var(--color-error)'
          : 'var(--color-text-tertiary)';

  const hfScanNotice =
    "Go to Hugging Face, pick the module you want, and we'll download and set it up for you.";

  const scanModuleRow = (mod: PresetModule, bucket: 'top' | 'largest') => {
    const target = mod.model;
    const job = activeFor(target);
    const installed = isHfInstalled(mod.repo);
    const justInstalled = pullSuccess === target;
    const percent = job ? Math.max(0, Math.min(100, Math.round(job.percent || 0))) : 0;
    const meta = [
      mod.size_gb ? `Download size: ${mod.size_gb} GB` : '',
      mod.quant,
      mod.downloads ? `${mod.downloads.toLocaleString()} downloads` : '',
      mod.likes ? `${mod.likes} likes` : '',
    ].filter(Boolean).join(' · ');
    const url = mod.url || `https://huggingface.co/${mod.repo}`;
    return (
      <div
        key={`${bucket}-${mod.repo}-${mod.quant || ''}`}
        data-testid={`hf-scan-${bucket}-row-${mod.repo}`}
      >
        <div className="flex items-center gap-2.5 py-2">
          <div className="flex-1 min-w-0">
            <div className="text-xs truncate flex items-center gap-1.5" style={{ color: 'var(--color-text)' }}>
              <a
                {...externalLinkProps(url)}
                title={`Open ${mod.repo} on Hugging Face`}
                data-testid={`hf-scan-${bucket}-link-${mod.repo}`}
                className="truncate hover:underline inline-flex items-center gap-1 min-w-0"
                style={{ color: 'inherit' }}
              >
                <span className="truncate">{mod.repo}</span>
                <ExternalLink size={10} className="shrink-0" style={{ color: 'var(--color-text-tertiary)' }} />
              </a>
            </div>
            <div className="text-[10px] truncate" data-testid={`hf-scan-${bucket}-meta-${mod.repo}`} style={{ color: 'var(--color-text-tertiary)' }}>
              {[meta, mod.desc].filter(Boolean).join(' · ')}
            </div>
            <div className="text-[10px] mt-0.5" style={{ color: fitColor(mod.fit) }}>
              {mod.fit_label || mod.fit}
            </div>
          </div>
          <button
            onClick={() => handlePull(target)}
            disabled={!!job || installed || justInstalled}
            data-testid={`hf-scan-${bucket}-add-${mod.repo}`}
            className="relative overflow-hidden flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-medium cursor-pointer shrink-0"
            style={{
              background: installed || justInstalled ? 'var(--color-accent-subtle)' : 'var(--color-accent)',
              color: installed || justInstalled ? 'var(--color-accent)' : 'var(--color-on-accent)',
              opacity: (!!job || installed || justInstalled) ? 0.85 : 1,
            }}
          >
            {job && (
              <span
                aria-hidden="true"
                className="absolute left-0 top-0 bottom-0"
                style={{ width: `${percent}%`, background: 'rgba(255,255,255,0.28)', transition: 'width .4s ease' }}
              />
            )}
            <span className="relative flex items-center gap-1.5">
              {job ? (
                <><Loader2 size={11} className="animate-spin" /> {job.state === 'pulling' ? `${percent}%` : job.state === 'queued' ? 'Queued' : '...'}</>
              ) : installed || justInstalled ? (
                <><Check size={11} /> Installed</>
              ) : (
                <><Download size={11} /> Add</>
              )}
            </span>
          </button>
        </div>
        {job && jobRow(target, job)}
      </div>
    );
  };

  const hfScanPanel = tab === 'hf' && hfCategory === 'all' && !query.trim() ? (
    <div
      data-testid="hf-scan"
      className="mx-4 mt-2 mb-2 rounded-lg p-3"
      style={{ background: 'var(--color-bg-secondary)', border: '1px solid var(--color-border)' }}
    >
      <div className="flex items-center gap-2 mb-1.5">
        <Download size={13} style={{ color: 'var(--color-accent)' }} />
        <span className="text-xs font-semibold" style={{ color: 'var(--color-text)' }}>
          Hugging Face auto-scan
        </span>
        {hfScan && (
          <span
            className="text-[9px] px-1.5 py-0.5 rounded-full"
            style={{ background: 'var(--color-bg-tertiary)', color: 'var(--color-text-secondary)' }}
          >
            {hfScan.source === 'live' ? 'Live' : 'Verified offline'}
          </span>
        )}
        <a
          {...externalLinkProps(
            hfScan?.huggingface_url || 'https://huggingface.co/models?library=gguf&sort=downloads',
          )}
          data-testid="hf-scan-open"
          title="Open Hugging Face GGUF models"
          className="ml-auto text-[10px] inline-flex items-center gap-1 hover:underline"
          style={{ color: 'var(--color-accent)' }}
        >
          Hugging Face <ExternalLink size={10} />
        </a>
        <button
          onClick={() => void loadHfScan(true)}
          disabled={hfScanLoading}
          data-testid="hf-scan-refresh"
          className="text-[10px] px-2 py-1 rounded-lg cursor-pointer shrink-0 inline-flex items-center gap-1"
          style={{
            color: 'var(--color-text-secondary)',
            border: '1px solid var(--color-border)',
            opacity: hfScanLoading ? 0.5 : 1,
          }}
        >
          <RefreshCw size={10} className={hfScanLoading ? 'animate-spin' : ''} />
          {hfScanLoading ? 'Scanning…' : 'Refresh'}
        </button>
      </div>
      <div data-testid="hf-scan-note" className="text-[11px] mb-1.5" style={{ color: 'var(--color-text-secondary)' }}>
        {hfScanNotice}
      </div>
      {hfScanError && (
        <div className="text-[11px] mb-1" style={{ color: 'var(--color-error)' }}>
          {hfScanError}
        </div>
      )}
      {hfScanLoading && !hfScan ? (
        <div className="text-[11px] flex items-center gap-1.5" style={{ color: 'var(--color-text-tertiary)' }}>
          <Loader2 size={12} className="animate-spin" /> Scanning Hugging Face for top and largest GGUF modules…
        </div>
      ) : hfScan ? (
        <div className="flex flex-col">
          {hfScan.warning && (
            <div className="text-[10px] mb-1" style={{ color: 'var(--color-text-tertiary)' }}>
              {hfScan.warning}
            </div>
          )}
          <div className="text-[9px] uppercase tracking-wide pt-1" style={{ color: 'var(--color-text-tertiary)' }}>
            Top modules · most downloaded
          </div>
          {(hfScan.top || []).map((mod) => scanModuleRow(mod, 'top'))}
          <div className="text-[9px] uppercase tracking-wide pt-2" style={{ color: 'var(--color-text-tertiary)' }}>
            Largest modules
          </div>
          {(hfScan.largest || []).map((mod) => scanModuleRow(mod, 'largest'))}
        </div>
      ) : null}
    </div>
  ) : null;

  const presetModuleRow = (mod: PresetModule) => {
    const target = mod.model;
    const job = activeFor(target);
    const installed = isHfInstalled(mod.repo);
    const justInstalled = pullSuccess === target;
    const percent = job ? Math.max(0, Math.min(100, Math.round(job.percent || 0))) : 0;
    const meta = [
      mod.size_gb ? `Download size: ${mod.size_gb} GB` : '',
      mod.quant,
      mod.downloads ? `${mod.downloads.toLocaleString()} downloads` : '',
      mod.likes ? `${mod.likes} likes` : '',
    ].filter(Boolean).join(' · ');
    return (
      <div key={`${mod.repo}-${mod.quant || ''}`} data-testid={`preset-module-${mod.repo}`}>
        <div className="flex items-center gap-2.5 py-2">
          <div className="flex-1 min-w-0">
            <div className="text-xs truncate flex items-center gap-1.5" style={{ color: 'var(--color-text)' }}>
              <a
                {...externalLinkProps(mod.url || `https://huggingface.co/${mod.repo}`)}
                title={`Open ${mod.repo} on Hugging Face`}
                data-testid={`preset-link-${mod.repo}`}
                className="truncate hover:underline inline-flex items-center gap-1 min-w-0"
                style={{ color: 'inherit' }}
              >
                <span className="truncate">{mod.repo}</span>
                <ExternalLink size={10} className="shrink-0" style={{ color: 'var(--color-text-tertiary)' }} />
              </a>
              {mod.recommended && (
                <span
                  className="text-[9px] px-1.5 py-0.5 rounded-full shrink-0"
                  style={{ background: 'var(--color-accent-subtle)', color: 'var(--color-accent)' }}
                >
                  Recommended
                </span>
              )}
            </div>
            <div className="text-[10px] truncate" data-testid={`preset-meta-${mod.repo}`} style={{ color: 'var(--color-text-tertiary)' }}>
              {[meta, mod.desc].filter(Boolean).join(' · ')}
            </div>
            <div
              data-testid={`preset-fit-${mod.repo}`}
              className="text-[10px] mt-0.5"
              style={{ color: fitColor(mod.fit) }}
            >
              {mod.fit_label || mod.fit}
            </div>
          </div>
          <button
            onClick={() => handlePull(target)}
            disabled={!!job || installed || justInstalled}
            data-testid={`preset-add-${mod.repo}`}
            className="relative overflow-hidden flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-medium cursor-pointer shrink-0"
            style={{
              background: installed || justInstalled ? 'var(--color-accent-subtle)' : 'var(--color-accent)',
              color: installed || justInstalled ? 'var(--color-accent)' : 'var(--color-on-accent)',
              opacity: (!!job || installed || justInstalled) ? 0.85 : 1,
            }}
          >
            {job && (
              <span
                aria-hidden="true"
                className="absolute left-0 top-0 bottom-0"
                style={{ width: `${percent}%`, background: 'rgba(255,255,255,0.28)', transition: 'width .4s ease' }}
              />
            )}
            <span className="relative flex items-center gap-1.5">
              {job ? (
                <><Loader2 size={11} className="animate-spin" /> {job.state === 'pulling' ? `${percent}%` : job.state === 'queued' ? 'Queued' : '...'}</>
              ) : installed || justInstalled ? (
                <><Check size={11} /> Installed</>
              ) : (
                <><Download size={11} /> Add</>
              )}
            </span>
          </button>
        </div>
        {job && jobRow(target, job)}
      </div>
    );
  };

  const presetPanel = presetPanelVisible ? (
    <div
      data-testid="assistant-presets"
      className="mx-4 mt-3 mb-2 rounded-lg p-3"
      style={{ background: 'var(--color-bg-secondary)', border: '1px solid var(--color-border)' }}
    >
      <div className="flex items-center gap-2 mb-2">
        <Cpu size={13} style={{ color: 'var(--color-accent)' }} />
        <span className="text-xs font-semibold" style={{ color: 'var(--color-text)' }}>
          Assistant presets
        </span>
        <select
          aria-label="Assistant preset"
          data-testid="preset-select"
          value={presetSelected}
          onChange={(e) => setPresetSelected(e.target.value)}
          className="ml-auto text-[11px] px-2 py-1 rounded-lg outline-none cursor-pointer"
          style={{
            background: 'var(--color-bg-tertiary)',
            color: 'var(--color-text)',
            border: '1px solid var(--color-border)',
          }}
        >
          <option value="">Select a preset…</option>
          {presetOptions.map((opt) => (
            <option key={opt.id} value={opt.id}>{opt.label}</option>
          ))}
        </select>
        <button
          onClick={() => void loadPresets()}
          disabled={presetsLoading}
          data-testid="preset-check"
          className="text-[10px] px-2 py-1 rounded-lg cursor-pointer shrink-0"
          style={{
            color: 'var(--color-text-secondary)',
            border: '1px solid var(--color-border)',
            opacity: presetsLoading ? 0.5 : 1,
          }}
        >
          {presetsLoading ? 'Checking…' : 'Re-check'}
        </button>
      </div>
      {presetsError && (
        <div className="text-[11px] mb-1.5" style={{ color: 'var(--color-error)' }}>
          {presetsError}
        </div>
      )}
      {presetsData?.system && (
        <div data-testid="preset-system" className="text-[10px] mb-1.5" style={{ color: 'var(--color-text-tertiary)' }}>
          System check: {presetsData.system.label}
        </div>
      )}
      {presetsLoading && !presetsData ? (
        <div className="text-[11px] flex items-center gap-1.5" style={{ color: 'var(--color-text-tertiary)' }}>
          <Loader2 size={12} className="animate-spin" /> Checking this system and Hugging Face matches…
        </div>
      ) : !selectedPreset ? (
        <div className="text-[11px]" style={{ color: 'var(--color-text-secondary)' }}>
          Choose an assistant preset — Gemini, Gemini Neon, ChatGPT-Astra-6.3, ChatGPT-Astra-6, Claude Code or Codex — to find matching modules on Hugging Face and see which fit this system.
        </div>
      ) : (
        <div data-testid={`preset-panel-${selectedPreset.id}`}>
          {selectedPreset.note && (
            <div className="text-[10px] mb-1" style={{ color: 'var(--color-text-tertiary)' }}>
              {selectedPreset.note}
            </div>
          )}
          {selectedPreset.warning && (
            <div className="text-[10px] mb-1" style={{ color: 'var(--color-text-tertiary)' }}>
              {selectedPreset.warning}
            </div>
          )}
          <div className="text-[10px] mb-1 flex items-center gap-1.5" style={{ color: 'var(--color-text-secondary)' }}>
            <span>
              {selectedPreset.recommended.length > 0
                ? `${selectedPreset.recommended.length} recommended for this system`
                : 'No exact fit for this system'}
              {' · '}
              {selectedPreset.modules.length} Hugging Face {selectedPreset.modules.length === 1 ? 'module' : 'modules'}
            </span>
            <span className="ml-auto" style={{ color: 'var(--color-text-tertiary)' }}>
              {selectedPreset.source === 'live' ? 'Live Hugging Face' : 'Curated fallback'}
            </span>
          </div>
          {selectedPreset.modules.length === 0 ? (
            <div className="text-[11px]" style={{ color: 'var(--color-text-tertiary)' }}>
              No matching GGUF modules found on Hugging Face.
            </div>
          ) : (
            <div className="flex flex-col">
              {selectedPreset.recommended.length > 0 && (
                <>
                  <div className="text-[9px] uppercase tracking-wide pt-1" style={{ color: 'var(--color-text-tertiary)' }}>
                    Recommended
                  </div>
                  {selectedPreset.recommended.map(presetModuleRow)}
                </>
              )}
              {selectedPreset.modules.filter((m) => !m.recommended).length > 0 && (
                <>
                  <div className="text-[9px] uppercase tracking-wide pt-1" style={{ color: 'var(--color-text-tertiary)' }}>
                    Other matches
                  </div>
                  {selectedPreset.modules.filter((m) => !m.recommended).map(presetModuleRow)}
                </>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  ) : null;

  const guideCard = showGuide ? (
    <div
      data-testid="first-download-guide"
      className="mx-4 my-3 rounded-lg p-3"
      style={{ background: 'var(--color-bg-secondary)', border: '1px solid var(--color-border)' }}
    >
      <div className="flex items-center gap-2 mb-2">
        <BookOpen size={14} style={{ color: 'var(--color-accent)' }} />
        <span className="text-xs font-semibold" style={{ color: 'var(--color-text)' }}>
          First time adding a model?
        </span>
        <button
          onClick={dismissGuide}
          aria-label="Dismiss download guide"
          className="ml-auto text-[11px] px-2 py-0.5 rounded cursor-pointer"
          style={{
            background: 'var(--color-bg-tertiary)',
            color: 'var(--color-text-secondary)',
            border: '1px solid var(--color-border)',
          }}
        >
          Got it
        </button>
      </div>
      <ol className="text-[11px] leading-relaxed pl-4 list-decimal" style={{ color: 'var(--color-text-secondary)' }}>
        <li>Or pick an assistant preset (Gemini, Gemini Neon, ChatGPT-Astra-6.3, ChatGPT-Astra-6, Claude Code, Codex) at the top — Bennu checks this system's CPU/RAM and recommends matching Hugging Face modules that fit.</li>
        <li>Pick a category chip on Hugging Face (Coding, Reasoning, Vision, Chat, Embedding, Small (CPU), Strata picks), use the automatic scan for top/largest modules, choose a model below, or paste any Ollama name or Hugging Face link (e.g. <code>hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M</code>).</li>
        <li>Press Download — the button and the sidebar corner show a live progress bar with size, speed and ETA.</li>
        <li>Wait for “Installed”; the new model is selected automatically and queued downloads run one by one.</li>
        <li>Smart mode then picks the best installed model for each task (coding, reasoning, vision, quick chat).</li>
      </ol>
    </div>
  ) : null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-[15vh]"
      onClick={() => setCommandPaletteOpen(false)}
    >
      <div className="fixed inset-0" style={{ background: 'rgba(0,0,0,0.5)' }} />

      <div
        className="relative w-full max-w-lg rounded-xl overflow-hidden"
        style={{
          background: 'var(--color-surface)',
          border: '1px solid var(--color-border)',
          boxShadow: 'var(--shadow-lg)',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        {/* Tabs */}
        <div className="flex" style={{ borderBottom: '1px solid var(--color-border)' }}>
          {(['installed', 'catalogue', 'hf', 'cloud'] as Tab[]).map((t) => (
            <button
              key={t}
              onClick={() => setTab(t)}
              className="flex-1 px-3 py-2.5 text-xs font-medium transition-colors cursor-pointer"
              style={{
                color: tab === t ? 'var(--color-accent)' : 'var(--color-text-tertiary)',
                borderBottom: tab === t ? '2px solid var(--color-accent)' : '2px solid transparent',
                background: 'transparent',
              }}
            >
              {TAB_LABELS[t]}
            </button>
          ))}
        </div>

        {/* Search (not for cloud tab) */}
        {tab !== 'cloud' && (
          <div
            className="flex items-center gap-3 px-4 py-3"
            style={{ borderBottom: '1px solid var(--color-border)' }}
          >
            <Search size={18} style={{ color: 'var(--color-text-tertiary)' }} />
            <input
              ref={inputRef}
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={
                tab === 'installed'
                  ? 'Search installed models...'
                  : tab === 'hf'
                    ? 'Search Hugging Face GGUF models...'
                    : 'Search models to download...'
              }
              className="flex-1 bg-transparent outline-none text-sm"
              style={{ color: 'var(--color-text)' }}
            />
            <button
              onClick={() => setCommandPaletteOpen(false)}
              className="p-1 rounded cursor-pointer"
              style={{ color: 'var(--color-text-tertiary)' }}
            >
              <X size={16} />
            </button>
          </div>
        )}

        {/* Status messages */}
        {pullError && (
          <div className="px-4 py-2 text-xs" style={{ color: 'var(--color-error)', background: 'rgba(220,38,38,0.05)' }}>
            {pullError}
          </div>
        )}
        {pullSuccess && (
          <div className="px-4 py-2 text-xs flex items-center gap-1.5" style={{ color: 'var(--color-success)', background: 'color-mix(in srgb, var(--color-success) 5%, transparent)' }}>
            <Check size={12} /> Downloaded {pullSuccess} successfully
          </div>
        )}
        {tab === 'cloud' && cloudKeyError && (
          <div className="px-4 py-2 text-xs" style={{ color: 'var(--color-error)', background: 'rgba(220,38,38,0.05)' }}>
            {cloudKeyError}
          </div>
        )}

        {presetPanel}
        {guideCard}

        {/* Results */}
        <div className="max-h-[400px] overflow-y-auto py-2">
          {tab === 'installed' ? (
            filtered.length === 0 ? (
              <div className="px-4 py-6 text-center text-sm" style={{ color: 'var(--color-text-tertiary)' }}>
                {models.length === 0
                  ? 'No models available — switch to "Download" to get started'
                  : 'No matching models'}
              </div>
            ) : (
              (filtered as typeof models).map((model, idx) => {
                const isActive = model.id === selectedModel;
                const isSelected = idx === selectedIdx;
                const isDeleting = deleting === model.id;
                return (
                  <div
                    key={model.id}
                    className="flex items-center gap-3 w-full px-4 py-2.5 transition-colors"
                    style={{ background: isSelected ? 'var(--color-bg-secondary)' : 'transparent' }}
                    onMouseEnter={() => setSelectedIdx(idx)}
                  >
                    <button
                      onClick={() => handleSelect(model.id, model.owned_by)}
                      className="flex items-center gap-3 flex-1 min-w-0 text-left cursor-pointer"
                      style={{ background: 'none', border: 'none', padding: 0 }}
                    >
                      {model.owned_by === 'litellm' ? (
                        <Cloud size={16} style={{ color: isActive ? 'var(--color-accent)' : 'var(--color-text-tertiary)' }} />
                      ) : (
                        <Cpu size={16} style={{ color: isActive ? 'var(--color-accent)' : 'var(--color-text-tertiary)' }} />
                      )}
                      <div className="flex-1 min-w-0">
                        <div className="text-sm truncate" style={{ color: isActive ? 'var(--color-accent)' : 'var(--color-text)', fontWeight: isActive ? 500 : 400 }}>
                          {model.id}
                        </div>
                      </div>
                      {isActive && (
                        <span className="text-[10px] px-2 py-0.5 rounded-full" style={{ background: 'var(--color-accent-subtle)', color: 'var(--color-accent)' }}>
                          Active
                        </span>
                      )}
                    </button>
                    {model.owned_by !== 'litellm' && (
                      <button
                        onClick={() => handleDelete(model.id)}
                        disabled={isDeleting}
                        className="p-1 rounded transition-colors cursor-pointer"
                        style={{ color: 'var(--color-text-tertiary)', opacity: 0 }}
                        title="Delete model"
                        onMouseEnter={(e) => { e.currentTarget.style.opacity = '1'; e.currentTarget.style.color = 'var(--color-error)'; }}
                        onMouseLeave={(e) => { e.currentTarget.style.opacity = '0'; e.currentTarget.style.color = 'var(--color-text-tertiary)'; }}
                      >
                        {isDeleting ? <Loader2 size={14} className="animate-spin" /> : <Trash2 size={14} />}
                      </button>
                    )}
                  </div>
                );
              })
            )
          ) : tab === 'catalogue' ? (
            <>
              {(filtered as typeof CATALOGUE_MODELS).map((model) => {
                const job = activeFor(model.id);
                const isPulling = !!job || pulling === model.id;
                const justInstalled = pullSuccess === model.id;
                const percent = job ? Math.max(0, Math.min(100, Math.round(job.percent || 0))) : 0;
                return (
                  <div key={model.id}>
                    <div className="flex items-center gap-3 w-full px-4 py-2.5">
                      <Download size={16} style={{ color: 'var(--color-text-tertiary)' }} />
                      <div className="flex-1 min-w-0">
                        <div className="text-sm truncate" style={{ color: 'var(--color-text)' }}>{model.id}</div>
                        <div className="text-[11px]" style={{ color: 'var(--color-text-tertiary)' }}>{model.desc} &middot; {model.size}</div>
                      </div>
                      <button
                        onClick={() => handlePull(model.id)}
                        disabled={isPulling || justInstalled}
                        data-testid={`download-${model.id}`}
                        className="relative overflow-hidden flex items-center gap-1.5 px-3 py-1 rounded-lg text-xs font-medium cursor-pointer"
                        style={{
                          background: justInstalled ? 'var(--color-accent-subtle)' : 'var(--color-accent)',
                          color: justInstalled ? 'var(--color-accent)' : 'var(--color-on-accent)',
                          opacity: (isPulling || justInstalled) ? 0.85 : 1,
                        }}
                      >
                        {job && (
                          <span
                            aria-hidden="true"
                            className="absolute left-0 top-0 bottom-0"
                            style={{
                              width: `${percent}%`,
                              background: 'rgba(255,255,255,0.28)',
                              transition: 'width .4s ease',
                            }}
                          />
                        )}
                        <span className="relative flex items-center gap-1.5">
                          {job ? (
                            <><Loader2 size={12} className="animate-spin" /> {job.state === 'pulling' ? `${percent}%` : job.state === 'queued' ? 'Queued' : '...'}</>
                          ) : isPulling ? (
                            <><Loader2 size={12} className="animate-spin" /> Downloading...</>
                          ) : justInstalled ? (
                            <><Check size={12} /> Installed</>
                          ) : (
                            <><Download size={12} /> Download</>
                          )}
                        </span>
                      </button>
                    </div>
                    {job && jobRow(model.id, job)}
                  </div>
                );
              })}
              {customAdd}
            </>
          ) : tab === 'hf' ? (
            <>
              <div
                className="flex items-center gap-1.5 px-4 pb-2 overflow-x-auto"
                role="group"
                aria-label="Hugging Face model categories"
              >
                {categoryChips.map((chip) => (
                  <button
                    key={chip.id}
                    onClick={() => setHfCategory(chip.id)}
                    aria-pressed={hfCategory === chip.id}
                    data-testid={`hf-category-${chip.id}`}
                    title={HF_CATEGORY_DESCRIPTIONS[chip.id] || chip.label}
                    className="px-2 py-1 rounded-full text-[11px] whitespace-nowrap cursor-pointer shrink-0"
                    style={{
                      background: hfCategory === chip.id ? 'var(--color-accent)' : 'var(--color-bg-secondary)',
                      color: hfCategory === chip.id ? 'var(--color-on-accent)' : 'var(--color-text-secondary)',
                      border: '1px solid var(--color-border)',
                    }}
                  >
                    {chip.label}{chip.count > 0 ? ` (${chip.count})` : ''}
                  </button>
                ))}
              </div>
              {hfCategory !== 'strata' && (
                <div
                  className="flex items-center gap-2 px-4 pb-2 text-[11px]"
                  style={{ color: 'var(--color-text-tertiary)' }}
                >
                  <span>Quantization</span>
                  <select
                    aria-label="Hugging Face quantization"
                    value={hfQuant}
                    onChange={(e) => setHfQuant(e.target.value)}
                    className="text-[11px] px-2 py-1 rounded-lg outline-none cursor-pointer"
                    style={{
                      background: 'var(--color-bg-secondary)',
                      color: 'var(--color-text)',
                      border: '1px solid var(--color-border)',
                    }}
                  >
                    {HF_QUANTS.map((q) => (
                      <option key={q} value={q}>{q}</option>
                    ))}
                  </select>
                  <span className="ml-auto">
                    {hfLoading
                      ? 'Searching Hugging Face...'
                      : hfSource === 'live'
                        ? 'Live Hugging Face results'
                        : hfSource
                          ? 'Curated GGUF models'
                          : ''}
                  </span>
                </div>
              )}
              {hfCategory === 'strata' ? (
                <>
                  {strataMeta?.notice && (
                    <div
                      data-testid="strata-notice"
                      className="mx-4 mb-2 rounded-lg px-3 py-2 text-[11px]"
                      style={{
                        background: 'var(--color-bg-secondary)',
                        border: '1px solid var(--color-border)',
                        color: 'var(--color-text-secondary)',
                      }}
                    >
                      {strataMeta.notice}
                    </div>
                  )}
                  {strataError && (
                    <div className="px-4 py-2 text-xs" style={{ color: 'var(--color-error)' }}>
                      {strataError}
                    </div>
                  )}
                  {strataLoading && strataFamilies.length === 0 ? (
                    <div className="px-4 py-6 text-center text-sm flex items-center justify-center gap-2" style={{ color: 'var(--color-text-tertiary)' }}>
                      <Loader2 size={14} className="animate-spin" /> Loading Strata catalog...
                    </div>
                  ) : strataFamilies.length === 0 ? (
                    <div className="px-4 py-6 text-center text-sm" style={{ color: 'var(--color-text-tertiary)' }}>
                      {strataError
                        ? 'Strata catalog unavailable.'
                        : `No Strata families found${query.trim() ? ` for "${query.trim()}"` : ''}.`}
                    </div>
                  ) : (
                    strataFamilies.map((family) => (
                      <div
                        key={family.id}
                        data-testid={`strata-family-${family.id}`}
                        className="mx-4 mb-2 rounded-lg p-3"
                        style={{ background: 'var(--color-bg-secondary)', border: '1px solid var(--color-border)' }}
                      >
                        <div className="flex items-center gap-2 mb-1">
                          <span className="text-sm font-medium" style={{ color: 'var(--color-text)' }}>
                            {family.title}
                          </span>
                          <span
                            className="text-[10px] px-1.5 py-0.5 rounded-full"
                            style={{ background: 'var(--color-bg-tertiary)', color: 'var(--color-text-secondary)' }}
                          >
                            {hfCategoryLabel(family.category)}
                          </span>
                          <span className="ml-auto text-[10px]" style={{ color: 'var(--color-text-tertiary)' }}>
                            Strata · GPU
                          </span>
                        </div>
                        <div className="text-[11px] mb-1.5" style={{ color: 'var(--color-text-secondary)' }}>
                          {family.summary}
                        </div>
                        {family.hardware && (
                          <div className="text-[10px] mb-1.5" style={{ color: 'var(--color-text-tertiary)' }}>
                            Hardware: {family.hardware}
                          </div>
                        )}
                        {(family.packs || []).length > 0 && (
                          <div className="flex flex-wrap gap-1.5 mb-1.5">
                            {(family.packs || []).map((pack, idx) => (
                              <span
                                key={`${family.id}-${idx}`}
                                className="text-[10px] px-2 py-0.5 rounded-md"
                                style={{
                                  background: 'var(--color-bg-tertiary)',
                                  border: '1px solid var(--color-border)',
                                  color: 'var(--color-text-secondary)',
                                }}
                              >
                                {pack.provider} · {pack.quant}
                                {pack.size ? ` · ${pack.size}` : ''}
                                {pack.note ? ` (${pack.note})` : ''}
                              </span>
                            ))}
                          </div>
                        )}
                        {(family.links || []).length > 0 && (
                          <div className="flex flex-wrap gap-2 text-[10px]">
                            {(family.links || []).map((link) => (
                              <a
                                key={link.url}
                                {...externalLinkProps(link.url)}
                                className="inline-flex items-center gap-1 hover:underline"
                                style={{ color: 'var(--color-accent)' }}
                              >
                                {link.label} <ExternalLink size={10} />
                              </a>
                            ))}
                          </div>
                        )}
                      </div>
                    ))
                  )}
                  {strataMeta?.provider_order && (
                    <div className="px-4 py-1 text-[10px]" style={{ color: 'var(--color-text-tertiary)' }} data-testid="strata-provider-order">
                      Provider preference: {strataMeta.provider_order.join(' → ')}
                    </div>
                  )}
                  {strataMeta?.source && (
                    <div className="px-4 py-1 text-[10px]" style={{ color: 'var(--color-text-tertiary)' }} data-testid="strata-source">
                      Adapted from {strataMeta.source.repo} · v{strataMeta.source.version} · {strataMeta.source.license} · commit {strataMeta.source.commit.slice(0, 12)}
                    </div>
                  )}
                </>
              ) : (
                <>
                  {hfScanPanel}
                  {hfWarning && (
                    <div
                      className="mx-4 mb-2 rounded-lg px-3 py-2 text-[11px]"
                      style={{
                        background: 'var(--color-bg-secondary)',
                        border: '1px solid var(--color-border)',
                        color: 'var(--color-text-secondary)',
                      }}
                    >
                      {hfWarning}
                    </div>
                  )}
                  {hfError && (
                    <div className="px-4 py-2 text-xs" style={{ color: 'var(--color-error)' }}>
                      {hfError}
                    </div>
                  )}
                  {hfLoading && hfModels.length === 0 ? (
                    <div className="px-4 py-6 text-center text-sm flex items-center justify-center gap-2" style={{ color: 'var(--color-text-tertiary)' }}>
                      <Loader2 size={14} className="animate-spin" /> Searching Hugging Face...
                    </div>
                  ) : hfModels.length === 0 ? (
                    <div className="px-4 py-6 text-center text-sm" style={{ color: 'var(--color-text-tertiary)' }}>
                      {hfError
                        ? 'Search failed — paste a Hugging Face link below to download any model.'
                        : `No ${hfCategory === 'all' ? 'GGUF' : hfCategoryLabel(hfCategory)} models found${query.trim() ? ` for "${query.trim()}"` : ''} — paste any Hugging Face link below.`}
                    </div>
                  ) : hfCategory === 'all' ? (
                    hfGroups.map((group) => (
                      <div key={group.category}>
                        <div
                          className="px-4 pt-2 pb-1 text-[10px] uppercase tracking-wide font-medium"
                          style={{ color: 'var(--color-text-tertiary)' }}
                          data-testid={`hf-group-${group.category}`}
                        >
                          {group.label} ({group.models.length})
                        </div>
                        {group.models.map(hfRow)}
                      </div>
                    ))
                  ) : (
                    hfModels.map(hfRow)
                  )}
                </>
              )}
              {customAdd}
            </>
          ) : (
            /* ── Cloud Models tab ── */
            <div className="px-4 py-2">
              <div className="text-[11px] mb-3" style={{ color: 'var(--color-text-tertiary)' }}>
                {desktopKeyStorage
                  ? 'Add your API keys to use cloud models. Keys are stored in secure desktop storage.'
                  : 'Add your API keys to use cloud models. Keys are saved locally on this machine (cloud-keys.env) and only sent to the provider you choose.'}
              </div>

              {CLOUD_PROVIDERS.map((provider) => {
                const key = apiKeys[provider.envKey] || '';
                const hasSavedKey = !!cloudKeyStatus[provider.envKey];
                const hasKey = hasSavedKey || !!key.trim();
                const isVisible = showKeys[provider.envKey];
                const isSaving = savingKey === provider.envKey;

                return (
                  <div key={provider.name} className="mb-4">
                    <div className="flex items-center gap-2 mb-2">
                      <Cloud size={14} style={{ color: hasKey ? 'var(--color-success)' : 'var(--color-text-tertiary)' }} />
                      <span className="text-xs font-medium" style={{ color: 'var(--color-text)' }}>{provider.name}</span>
                      {hasKey && (
                        <span className="text-[10px] px-1.5 py-0.5 rounded-full" style={{ background: 'color-mix(in srgb, var(--color-success) 10%, transparent)', color: 'var(--color-success)' }}>
                          Connected
                        </span>
                      )}
                    </div>

                    {/* API key input */}
                    <div className="flex gap-1.5 mb-2">
                      <div className="flex-1 flex items-center rounded-lg" style={{ background: 'var(--color-bg-secondary)', border: '1px solid var(--color-border)' }}>
                        <Key size={12} className="ml-2.5 shrink-0" style={{ color: 'var(--color-text-tertiary)' }} />
                        <input
                          type={isVisible ? 'text' : 'password'}
                          value={key}
                          onChange={(e) => setApiKeys((prev) => ({ ...prev, [provider.envKey]: e.target.value }))}
                          onBlur={() => handleKeyBlur(provider)}
                          placeholder={hasSavedKey ? (desktopKeyStorage ? 'Saved in secure storage' : 'Saved on this machine') : provider.envKey}
                          disabled={isSaving}
                          className="flex-1 text-xs px-2 py-1.5 bg-transparent outline-none font-mono"
                          style={{ color: 'var(--color-text)' }}
                        />
                        <button
                          onClick={() => setShowKeys((prev) => ({ ...prev, [provider.envKey]: !prev[provider.envKey] }))}
                          className="px-2 cursor-pointer" style={{ color: 'var(--color-text-tertiary)' }}
                        >
                          {isVisible ? <EyeOff size={12} /> : <Eye size={12} />}
                        </button>
                      </div>
                      {hasSavedKey && (
                        <button
                          onClick={() => handleSaveKey(provider, '')}
                          disabled={isSaving}
                          className="px-2 py-1 rounded-lg text-[10px] cursor-pointer"
                          style={{ color: 'var(--color-error)', border: '1px solid var(--color-error)', opacity: isSaving ? 0.5 : 1 }}
                        >
                          {isSaving ? 'Saving' : 'Remove'}
                        </button>
                      )}
                    </div>

                    {/* Models for this provider (only show if key is set) */}
                    {hasKey && provider.envKey === 'OPENROUTER_API_KEY' && (
                      <div className="ml-5 flex flex-col gap-1">
                        <div className="flex items-center gap-2 mb-1">
                          <input
                            type="text"
                            value={openRouterQuery}
                            onChange={(e) => setOpenRouterQuery(e.target.value)}
                            placeholder={`Search OpenRouter models (${openRouterCatalog.length})...`}
                            className="flex-1 text-xs px-2 py-1 rounded-lg outline-none"
                            style={{ background: 'var(--color-bg-secondary)', color: 'var(--color-text)', border: '1px solid var(--color-border)' }}
                          />
                          <button
                            onClick={() => { setOpenRouterLoaded(true); void loadOpenRouterModels(true); }}
                            disabled={openRouterLoading}
                            className="text-[10px] px-2 py-1 rounded-lg cursor-pointer"
                            style={{ color: 'var(--color-text-secondary)', border: '1px solid var(--color-border)', opacity: openRouterLoading ? 0.5 : 1 }}
                          >
                            {openRouterLoading ? 'Loading...' : 'Refresh'}
                          </button>
                        </div>
                        <div className="text-[10px] mb-1" style={{ color: 'var(--color-text-tertiary)' }}>
                          {openRouterLoading
                            ? 'Fetching models from openrouter.ai...'
                            : openRouterSource === 'fallback' || openRouterModels.length === 0
                            ? 'Built-in OpenRouter models'
                            : `${openRouterCatalog.length} live OpenRouter models${openRouterQuery.trim() ? ` · ${filteredOpenRouter.length} match` : ''}`}
                          {filteredOpenRouter.length > visibleOpenRouter.length
                            ? ` · showing first ${visibleOpenRouter.length}; type to search more`
                            : ''}
                        </div>
                        {openRouterError && (
                          <div className="text-[10px] mb-1" style={{ color: 'var(--color-error)' }}>
                            {openRouterError}
                          </div>
                        )}
                        <div className="max-h-64 overflow-y-auto flex flex-col gap-1 pr-1">
                          {visibleOpenRouter.map((model) => {
                            const isActive = model.model_id === selectedModel;
                            return (
                              <button
                                key={model.model_id}
                                onClick={() => handleSelect(model.model_id)}
                                title={model.description}
                                className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-left cursor-pointer transition-colors"
                                style={{ background: isActive ? 'var(--color-accent-subtle)' : 'transparent' }}
                                onMouseEnter={(e) => { if (!isActive) e.currentTarget.style.background = 'var(--color-bg-secondary)'; }}
                                onMouseLeave={(e) => { if (!isActive) e.currentTarget.style.background = 'transparent'; }}
                              >
                                <Cloud size={12} style={{ color: isActive ? 'var(--color-accent)' : 'var(--color-text-tertiary)' }} />
                                <div className="flex-1 min-w-0">
                                  <div className="text-xs truncate" style={{ color: isActive ? 'var(--color-accent)' : 'var(--color-text)', fontWeight: isActive ? 500 : 400 }}>
                                    {model.name || model.model_id}
                                  </div>
                                  <div className="text-[10px] truncate" style={{ color: 'var(--color-text-tertiary)' }}>
                                    {formatOpenRouterMeta(model)}
                                  </div>
                                </div>
                                {model.free && (
                                  <span className="text-[9px] px-1.5 py-0.5 rounded-full shrink-0" style={{ background: 'color-mix(in srgb, var(--color-success) 12%, transparent)', color: 'var(--color-success)' }}>
                                    Free
                                  </span>
                                )}
                                {isActive && (
                                  <span className="text-[9px] px-1.5 py-0.5 rounded-full shrink-0" style={{ background: 'var(--color-accent-subtle)', color: 'var(--color-accent)' }}>
                                    Active
                                  </span>
                                )}
                              </button>
                            );
                          })}
                          {visibleOpenRouter.length === 0 && (
                            <div className="text-[11px] px-2 py-3" style={{ color: 'var(--color-text-tertiary)' }}>
                              No OpenRouter models match "{openRouterQuery}".
                            </div>
                          )}
                        </div>
                      </div>
                    )}

                    {hasKey && provider.envKey !== 'OPENROUTER_API_KEY' && (
                      <div className="ml-5 flex flex-col gap-1">
                        {provider.models.map((model) => {
                          const isActive = model.id === selectedModel;
                          return (
                            <button
                              key={model.id}
                              onClick={() => handleSelect(model.id)}
                              className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-left cursor-pointer transition-colors"
                              style={{ background: isActive ? 'var(--color-accent-subtle)' : 'transparent' }}
                              onMouseEnter={(e) => { if (!isActive) e.currentTarget.style.background = 'var(--color-bg-secondary)'; }}
                              onMouseLeave={(e) => { if (!isActive) e.currentTarget.style.background = 'transparent'; }}
                            >
                              <Cloud size={12} style={{ color: isActive ? 'var(--color-accent)' : 'var(--color-text-tertiary)' }} />
                              <div className="flex-1 min-w-0">
                                <div className="text-xs truncate" style={{ color: isActive ? 'var(--color-accent)' : 'var(--color-text)', fontWeight: isActive ? 500 : 400 }}>
                                  {model.id}
                                </div>
                                <div className="text-[10px] truncate" style={{ color: 'var(--color-text-tertiary)' }}>
                                  {model.desc}
                                </div>
                              </div>
                              {isActive && (
                                <span className="text-[9px] px-1.5 py-0.5 rounded-full shrink-0" style={{ background: 'var(--color-accent-subtle)', color: 'var(--color-accent)' }}>
                                  Active
                                </span>
                              )}
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>
                );
              })}

              {/* Custom OpenAI-compatible API providers */}
              <div
                data-testid="custom-providers"
                className="mt-4 pt-3"
                style={{ borderTop: '1px solid var(--color-border)' }}
              >
                <div className="flex items-center gap-2 mb-2">
                  <Cloud size={14} style={{ color: 'var(--color-text-tertiary)' }} />
                  <span className="text-xs font-medium" style={{ color: 'var(--color-text)' }}>
                    Custom API providers
                  </span>
                  <span
                    className="text-[10px] px-1.5 py-0.5 rounded-full"
                    style={{ background: 'var(--color-bg-secondary)', color: 'var(--color-text-tertiary)' }}
                  >
                    OpenAI-compatible
                  </span>
                </div>
                <div className="text-[11px] mb-3" style={{ color: 'var(--color-text-tertiary)' }}>
                  Use any OpenAI-compatible endpoint with its own base URL, API key and model IDs.
                  Keys are stored locally in cloud-keys.env and only sent to the endpoint you choose.
                </div>

                {customProviders.map((provider) => (
                  <div
                    key={provider.id}
                    data-testid={`custom-provider-${provider.id}`}
                    className="mb-3 rounded-lg p-2"
                    style={{ background: 'var(--color-bg-secondary)', border: '1px solid var(--color-border)' }}
                  >
                    <div className="flex items-center gap-2 mb-1">
                      <span className="text-xs font-medium truncate" style={{ color: 'var(--color-text)' }}>
                        {provider.name}
                      </span>
                      {provider.has_key ? (
                        <span
                          className="text-[10px] px-1.5 py-0.5 rounded-full"
                          style={{ background: 'color-mix(in srgb, var(--color-success) 10%, transparent)', color: 'var(--color-success)' }}
                        >
                          Connected
                        </span>
                      ) : (
                        <span
                          className="text-[10px] px-1.5 py-0.5 rounded-full"
                          style={{ background: 'var(--color-bg-tertiary)', color: 'var(--color-text-tertiary)' }}
                        >
                          No key
                        </span>
                      )}
                      <button
                        onClick={() => handleEditCustomProvider(provider)}
                        className="ml-auto text-[10px] px-2 py-0.5 rounded cursor-pointer"
                        style={{ color: 'var(--color-text-secondary)', border: '1px solid var(--color-border)' }}
                      >
                        Edit
                      </button>
                      <button
                        data-testid={`custom-remove-${provider.id}`}
                        onClick={() => handleDeleteCustomProvider(provider.id)}
                        disabled={customDeleting === provider.id}
                        className="text-[10px] px-2 py-0.5 rounded cursor-pointer"
                        style={{
                          color: 'var(--color-error)',
                          border: '1px solid var(--color-error)',
                          opacity: customDeleting === provider.id ? 0.5 : 1,
                        }}
                      >
                        {customDeleting === provider.id ? 'Removing' : 'Remove'}
                      </button>
                    </div>
                    <div className="text-[10px] truncate mb-2 font-mono" style={{ color: 'var(--color-text-tertiary)' }}>
                      {provider.base_url}
                    </div>
                    <div className="flex flex-col gap-1">
                      {provider.models.map((modelId) => {
                        const ref = `custom/${provider.id}/${modelId}`;
                        const isActive = ref === selectedModel;
                        return (
                          <button
                            key={ref}
                            data-testid={`custom-model-${provider.id}-${modelId}`}
                            onClick={() => handleSelect(ref)}
                            className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-left cursor-pointer transition-colors"
                            style={{ background: isActive ? 'var(--color-accent-subtle)' : 'transparent' }}
                            onMouseEnter={(e) => { if (!isActive) e.currentTarget.style.background = 'var(--color-bg-tertiary)'; }}
                            onMouseLeave={(e) => { if (!isActive) e.currentTarget.style.background = 'transparent'; }}
                          >
                            <Cloud size={12} style={{ color: isActive ? 'var(--color-accent)' : 'var(--color-text-tertiary)' }} />
                            <div className="flex-1 min-w-0">
                              <div className="text-xs truncate" style={{ color: isActive ? 'var(--color-accent)' : 'var(--color-text)', fontWeight: isActive ? 500 : 400 }}>
                                {modelId}
                              </div>
                              <div className="text-[10px] truncate font-mono" style={{ color: 'var(--color-text-tertiary)' }}>
                                {ref}
                              </div>
                            </div>
                            {isActive && (
                              <span className="text-[9px] px-1.5 py-0.5 rounded-full shrink-0" style={{ background: 'var(--color-accent-subtle)', color: 'var(--color-accent)' }}>
                                Active
                              </span>
                            )}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ))}

                <div
                  data-testid="custom-provider-form"
                  className="rounded-lg p-2"
                  style={{ background: 'var(--color-bg-secondary)', border: '1px solid var(--color-border)' }}
                >
                  <div className="text-[11px] font-medium mb-2" style={{ color: 'var(--color-text-secondary)' }}>
                    {customEditingId ? 'Edit custom provider' : 'Add custom provider'}
                  </div>
                  <div className="flex flex-col gap-1.5">
                    <input
                      type="text"
                      data-testid="custom-name"
                      value={customName}
                      onChange={(e) => setCustomName(e.target.value)}
                      placeholder="Provider name (e.g. My OpenAI-compatible API)"
                      className="text-xs px-2 py-1.5 rounded-lg outline-none"
                      style={{ background: 'var(--color-bg)', color: 'var(--color-text)', border: '1px solid var(--color-border)' }}
                    />
                    <input
                      type="text"
                      data-testid="custom-base-url"
                      value={customBaseUrl}
                      onChange={(e) => setCustomBaseUrl(e.target.value)}
                      placeholder="Base URL (https://api.example.com/v1)"
                      className="text-xs px-2 py-1.5 rounded-lg outline-none font-mono"
                      style={{ background: 'var(--color-bg)', color: 'var(--color-text)', border: '1px solid var(--color-border)' }}
                    />
                    <input
                      type="password"
                      data-testid="custom-api-key"
                      value={customApiKey}
                      onChange={(e) => setCustomApiKey(e.target.value)}
                      placeholder={
                        customEditingId && customProviders.find((p) => p.id === customEditingId)?.has_key
                          ? 'API key saved locally (leave blank to keep)'
                          : 'API key (optional for local endpoints)'
                      }
                      autoComplete="off"
                      className="text-xs px-2 py-1.5 rounded-lg outline-none font-mono"
                      style={{ background: 'var(--color-bg)', color: 'var(--color-text)', border: '1px solid var(--color-border)' }}
                    />
                    <textarea
                      data-testid="custom-models"
                      value={customModels}
                      onChange={(e) => setCustomModels(e.target.value)}
                      rows={2}
                      placeholder="Model IDs, comma or newline separated (e.g. gpt-4o-mini, llama-3.3-70b)"
                      className="text-xs px-2 py-1.5 rounded-lg outline-none resize-y font-mono"
                      style={{ background: 'var(--color-bg)', color: 'var(--color-text)', border: '1px solid var(--color-border)' }}
                    />
                    {customProviderError && (
                      <div className="text-[10px]" style={{ color: 'var(--color-error)' }}>
                        {customProviderError}
                      </div>
                    )}
                    <div className="flex items-center gap-2">
                      <button
                        data-testid="custom-save"
                        onClick={() => void handleSaveCustomProvider()}
                        disabled={customSaving}
                        className="text-[11px] px-2.5 py-1.5 rounded-lg cursor-pointer"
                        style={{
                          background: 'var(--color-accent)',
                          color: 'var(--color-on-accent)',
                          opacity: customSaving ? 0.6 : 1,
                        }}
                      >
                        {customSaving ? 'Saving…' : customEditingId ? 'Save provider' : 'Add provider'}
                      </button>
                      {customEditingId && (
                        <button
                          onClick={resetCustomForm}
                          className="text-[11px] px-2.5 py-1.5 rounded-lg cursor-pointer"
                          style={{ color: 'var(--color-text-secondary)', border: '1px solid var(--color-border)' }}
                        >
                          Cancel
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div
          className="flex items-center gap-4 px-4 py-2 text-[11px]"
          style={{ borderTop: '1px solid var(--color-border)', color: 'var(--color-text-tertiary)' }}
        >
          {tab === 'installed' ? (
            <>
              <span><kbd className="font-mono">↑↓</kbd> Navigate</span>
              <span><kbd className="font-mono">Enter</kbd> Select</span>
              <span><kbd className="font-mono">Esc</kbd> Close</span>
            </>
          ) : tab === 'catalogue' || tab === 'hf' ? (
            <>
              <span>
                {tab === 'hf'
                  ? 'Add any Hugging Face GGUF model — progress shows on the button and in the sidebar'
                  : 'Models download from Ollama or Hugging Face — progress shows on the button and in the sidebar'}
              </span>
              {!guideDismissed ? (
                <span className="ml-auto" />
              ) : (
                <button
                  type="button"
                  onClick={() => setGuideDismissed(false)}
                  className="ml-auto underline cursor-pointer"
                  style={{ background: 'transparent', border: 'none', color: 'inherit' }}
                >
                  How downloads work
                </button>
              )}
            </>
          ) : (
            <span>API keys are stored locally and never sent to Bennu servers</span>
          )}
        </div>
      </div>
    </div>
  );
}
