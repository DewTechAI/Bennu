export interface HfCategoryInfo {
  id: string;
  label: string;
  count: number;
}

export const HF_CATEGORY_ORDER = [
  'all',
  'coding',
  'reasoning',
  'vision',
  'chat',
  'embedding',
  'small',
  'strata',
] as const;

export const HF_CATEGORY_LABELS: Record<string, string> = {
  all: 'All',
  coding: 'Coding',
  reasoning: 'Reasoning',
  vision: 'Vision',
  chat: 'Chat',
  embedding: 'Embedding',
  small: 'Small (CPU)',
  strata: 'Strata picks',
};

export const HF_CATEGORY_DESCRIPTIONS: Record<string, string> = {
  all: 'Every matched model',
  coding: 'Code generation, edits and debugging',
  reasoning: 'Step-by-step reasoning and math',
  vision: 'Image understanding and multimodal chat',
  chat: 'General conversation and writing',
  embedding: 'Search, RAG and memory vectors',
  small: 'Up to ~3B parameters for CPU-only laptops',
  strata: 'Strata model families (GPU engine required)',
};

export function hfCategoryLabel(id: string | undefined): string {
  if (!id) return HF_CATEGORY_LABELS.chat;
  return HF_CATEGORY_LABELS[id] || id;
}

/** Build the ordered category-chip list from backend facet counts. */
export function buildCategoryChips(
  facets: HfCategoryInfo[] | undefined,
  strataCount?: number,
): HfCategoryInfo[] {
  const byId = new Map((facets || []).map((f) => [f.id, f]));
  return HF_CATEGORY_ORDER.map((id) => {
    const facet = byId.get(id);
    return {
      id,
      label: HF_CATEGORY_LABELS[id] || id,
      count: id === 'strata' && strataCount != null ? strataCount : (facet?.count ?? 0),
    };
  });
}

/**
 * Group HF results by primary category when showing "All". Categories keep
 * the shared order; models without a known category fall back to Chat.
 */
export function groupHfModels<T extends { category?: string; categories?: string[] }>(
  models: T[],
): { category: string; label: string; models: T[] }[] {
  const buckets = new Map<string, T[]>();
  for (const model of models) {
    const primary =
      model.category && model.category !== 'small' && HF_CATEGORY_LABELS[model.category]
        ? model.category
        : 'chat';
    const list = buckets.get(primary) || [];
    list.push(model);
    buckets.set(primary, list);
  }
  return HF_CATEGORY_ORDER.filter(
    (id) => id !== 'all' && id !== 'small' && id !== 'strata' && buckets.has(id),
  ).map((id) => ({
    category: id,
    label: HF_CATEGORY_LABELS[id] || id,
    models: buckets.get(id) || [],
  }));
}
