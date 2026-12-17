import { describe, expect, it } from 'vitest';
import { classifyTask, resolveThinking, THINKING_OPTIONS } from './thinking';

describe('thinking levels', () => {
  it('offers smart, low, high and max', () => {
    expect(THINKING_OPTIONS.map((o) => o.value)).toEqual(['smart', 'low', 'high', 'max']);
  });

  it('smart keeps simple chat low and complex work high/max', () => {
    expect(classifyTask('hi')).toBe('low');
    expect(classifyTask('What is TypeScript?')).toBe('low');
    expect(classifyTask('Explain how React hooks work')).toBe('high');
    expect(classifyTask('Write a Python script to sort a list')).toBe('high');
    expect(classifyTask('Prove this theorem step by step and check all edge cases')).toBe('max');
    expect(classifyTask('')).toBe('low');
  });

  it('resolves explicit levels without reclassifying', () => {
    expect(resolveThinking('low', 'Prove this theorem step by step')).toBe('low');
    expect(resolveThinking('high', 'hi')).toBe('high');
    expect(resolveThinking('max', 'hi')).toBe('max');
    expect(resolveThinking('smart', 'Write a Python function with tests')).toBe('high');
    expect(resolveThinking(undefined, 'hello')).toBe('low');
  });
});
