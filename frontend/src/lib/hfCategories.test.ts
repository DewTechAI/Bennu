import { describe, expect, it } from 'vitest';
import { buildCategoryChips, groupHfModels, hfCategoryLabel } from './hfCategories';

describe('HF download categories', () => {
  it('builds ordered chips with facet counts and a Stratas count', () => {
    const chips = buildCategoryChips(
      [
        { id: 'all', label: 'All', count: 4 },
        { id: 'coding', label: 'Coding', count: 2 },
        { id: 'strata', label: 'Strata picks', count: 0 },
      ],
      7,
    );
    expect(chips[0]).toEqual({ id: 'all', label: 'All', count: 4 });
    expect(chips[1]).toEqual({ id: 'coding', label: 'Coding', count: 2 });
    expect(chips.find((c) => c.id === 'strata')?.count).toBe(7);
    expect(chips.every((c) => c.label)).toBe(true);
  });

  it('groups results by primary category in shared order', () => {
    const grouped = groupHfModels([
      { repo: 'a/one', category: 'chat' },
      { repo: 'a/two', category: 'coding', categories: ['coding', 'small'] },
      { repo: 'a/three', category: 'vision' },
      { repo: 'a/four', category: 'unknown' },
    ]);
    expect(grouped.map((g) => g.category)).toEqual(['coding', 'vision', 'chat']);
    expect(grouped[0].models.map((m) => m.repo)).toEqual(['a/two']);
    expect(grouped[2].models.map((m) => m.repo)).toEqual(['a/one', 'a/four']);
  });

  it('has a label fallback for unknown categories', () => {
    expect(hfCategoryLabel('embedding')).toBe('Embedding');
    expect(hfCategoryLabel(undefined)).toBe('Chat');
    expect(hfCategoryLabel('weird')).toBe('weird');
  });
});
