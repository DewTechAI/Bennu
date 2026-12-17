import { describe, expect, it } from 'vitest';
import { CLOUD_MODEL_PREFIXES, hfTarget, isCloudModelRef, normalizeModelRef } from './modelRefs';

describe('normalizeModelRef', () => {
  it('keeps plain Ollama names unchanged', () => {
    expect(normalizeModelRef('qwen2.5:3b')).toBe('qwen2.5:3b');
    expect(normalizeModelRef('  codellama:7b  ')).toBe('codellama:7b');
  });

  it('turns Hugging Face links into hf.co references', () => {
    expect(normalizeModelRef('https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF')).toBe(
      'hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF',
    );
    expect(normalizeModelRef('huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M')).toBe(
      'hf.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M',
    );
    expect(
      normalizeModelRef('https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/blob/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf'),
    ).toBe('hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M');
    expect(normalizeModelRef('https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF?quant=Q5_K_M')).toBe(
      'hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q5_K_M',
    );
  });

  it('keeps valid hf.co references', () => {
    expect(normalizeModelRef('hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M')).toBe(
      'hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M',
    );
    expect(hfTarget('Qwen/Qwen2.5-3B-Instruct-GGUF', 'Q8_0')).toBe(
      'hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q8_0',
    );
  });

  it('rejects empty, unsafe and malformed input', () => {
    expect(() => normalizeModelRef('')).toThrow(/Enter a model name/);
    expect(() => normalizeModelRef('rm -rf /')).toThrow(/no spaces or shell characters/);
    expect(() => normalizeModelRef('https://huggingface.co/onlyone')).toThrow(/owner\/repo/);
    expect(() => normalizeModelRef('https://huggingface.co/a/b?quant=bad quant')).toThrow();
    expect(() => normalizeModelRef('-bad')).toThrow();
  });

  it('recognizes cloud and custom provider model refs', () => {
    expect(isCloudModelRef('custom/my-gateway/gpt-x')).toBe(true);
    expect(isCloudModelRef('openrouter/auto')).toBe(true);
    expect(isCloudModelRef('claude-sonnet-4.5')).toBe(true);
    expect(isCloudModelRef('qwen2.5:1.5b')).toBe(false);
    expect(isCloudModelRef('hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M')).toBe(false);
    expect(CLOUD_MODEL_PREFIXES).toContain('custom/');
  });
});
