import { describe, expect, it } from 'vitest';
import type { ModelInfo } from '../types';
import { classifySmartRole, paramBillion, pickSmartModel } from './smartModel';

const model = (id: string): ModelInfo => ({
  id,
  object: 'model',
  created: 0,
  owned_by: 'ollama',
});

const installed = [
  model('qwen2.5:1.5b'),
  model('qwen2.5-coder:7b'),
  model('deepseek-r1:8b'),
  model('llava:7b'),
  model('qwen2.5:3b'),
  model('nomic-embed-text'),
];

describe('smart model selection', () => {
  it('classifies tasks into roles', () => {
    expect(classifySmartRole('Fix this TypeScript function bug')).toBe('coding');
    expect(classifySmartRole('Prove this math theorem step by step')).toBe('reasoning');
    expect(classifySmartRole('What is in this image?')).toBe('vision');
    expect(classifySmartRole('hi')).toBe('fast');
    expect(classifySmartRole('Tell me a story about a lighthouse keeper who lives on a rocky island far from town')).toBe('general');
  });

  it('picks specialist models when installed', () => {
    expect(pickSmartModel('Refactor this Python code', installed, 'qwen2.5:3b').model).toBe('qwen2.5-coder:7b');
    expect(pickSmartModel('Solve this math puzzle and prove it', installed, 'qwen2.5:3b').model).toBe('deepseek-r1:8b');
    expect(pickSmartModel('Describe this image', installed, 'qwen2.5:3b').model).toBe('llava:7b');
  });

  it('picks the small model for quick chat and ignores embedders', () => {
    const pick = pickSmartModel('hello there', installed, 'qwen2.5:3b');
    expect(pick.role).toBe('fast');
    expect(pick.model).toBe('qwen2.5:1.5b');
    expect(pick.model).not.toBe('nomic-embed-text');
  });

  it('falls back to the selected model when nothing is installed', () => {
    const pick = pickSmartModel('write a function', [], 'cloud-model');
    expect(pick.model).toBe('cloud-model');
    expect(pick.role).toBe('coding');
  });

  it('parses parameter sizes from model names', () => {
    expect(paramBillion('qwen2.5:1.5b')).toBe(1.5);
    expect(paramBillion('hf.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M')).toBe(7);
    expect(paramBillion('llama3.3:latest')).toBeNull();
  });
});
