import { afterEach, describe, expect, it, vi } from 'vitest';

const shellOpen = vi.fn();

vi.mock('@tauri-apps/plugin-shell', () => ({
  open: (...args: any[]) => shellOpen(...args),
}));

import { externalLinkProps, normalizeExternalUrl, openExternalUrl } from './externalLinks';

afterEach(() => {
  vi.unstubAllGlobals();
  shellOpen.mockReset();
});

describe('external links', () => {
  it('only accepts http(s) URLs', () => {
    expect(normalizeExternalUrl('https://huggingface.co/org/model')).toBe(
      'https://huggingface.co/org/model',
    );
    expect(normalizeExternalUrl('http://example.com/a')).toBe('http://example.com/a');
    expect(normalizeExternalUrl('javascript:alert(1)')).toBe('');
    expect(normalizeExternalUrl('file:///etc/passwd')).toBe('');
    expect(normalizeExternalUrl('ftp://example.com')).toBe('');
    expect(normalizeExternalUrl('')).toBe('');
    expect(normalizeExternalUrl(undefined)).toBe('');
  });

  it('uses the browser native anchor props in a regular browser', () => {
    const props = externalLinkProps('https://huggingface.co/org/model');
    expect(props.href).toBe('https://huggingface.co/org/model');
    expect(props.target).toBe('_blank');
    expect(props.rel).toBe('noopener noreferrer');
    const preventDefault = vi.fn();
    props.onClick({ preventDefault } as any);
    expect(preventDefault).not.toHaveBeenCalled();
  });

  it('opens through the Tauri shell plugin inside the desktop app', async () => {
    vi.stubGlobal('window', { __TAURI_INTERNALS__: {}, open: vi.fn() });
    const props = externalLinkProps('https://huggingface.co/org/model');
    const preventDefault = vi.fn();
    props.onClick({ preventDefault } as any);
    expect(preventDefault).toHaveBeenCalled();
    await vi.waitFor(() => expect(shellOpen).toHaveBeenCalledWith('https://huggingface.co/org/model'));
  });

  it('opens links in a new browser tab and rejects unsafe URLs', async () => {
    const open = vi.fn(() => ({ opener: null }));
    vi.stubGlobal('window', { open });
    expect(await openExternalUrl('https://huggingface.co/org/model')).toBe(true);
    expect(open).toHaveBeenCalledWith(
      'https://huggingface.co/org/model',
      '_blank',
      'noopener,noreferrer',
    );
    open.mockClear();
    expect(await openExternalUrl('javascript:alert(1)')).toBe(false);
    expect(open).not.toHaveBeenCalled();
    const props = externalLinkProps('javascript:alert(1)');
    expect(props.href).toBeUndefined();
  });
});
