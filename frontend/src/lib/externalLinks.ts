import type { MouseEvent } from 'react';
import { isTauri } from './api';

/**
 * Keep external links to http(s) only so user/UI supplied text can never
 * trigger javascript:, file: or other local handlers.
 */
export function normalizeExternalUrl(raw: string | undefined | null): string {
  const value = (raw || '').trim();
  if (!value) return '';
  try {
    const url = new URL(value);
    if (url.protocol === 'https:' || url.protocol === 'http:') return url.toString();
  } catch {
    // Not an absolute URL — reject it.
  }
  return '';
}

/**
 * Resolve URLs for opening: external http(s) links, plus same-origin relative
 * paths (used by local OAuth start endpoints). Any other scheme is rejected.
 */
function resolveOpenUrl(raw: string | undefined | null): string {
  const absolute = normalizeExternalUrl(raw);
  if (absolute) return absolute;
  const value = (raw || '').trim();
  if (!value.startsWith('/') || value.startsWith('//')) return '';
  try {
    const location = typeof window !== 'undefined' ? (window as any).location : undefined;
    if (location?.href) {
      const resolved = new URL(value, location.href);
      if (resolved.protocol === 'https:' || resolved.protocol === 'http:') {
        return resolved.toString();
      }
    }
  } catch {
    // Fall through to letting the browser resolve the relative path.
  }
  if (typeof window === 'undefined' || isTauri()) return '';
  return value;
}

/**
 * Open an external link in the system browser. Inside the Tauri desktop app
 * (Windows/Linux/macOS) links go through the shell plugin so they do not
 * replace the app window; in a regular browser tab they open a new tab.
 */
export async function openExternalUrl(raw: string): Promise<boolean> {
  const url = resolveOpenUrl(raw);
  if (!url) return false;
  if (isTauri()) {
    try {
      const shell = await import('@tauri-apps/plugin-shell');
      await shell.open(url);
      return true;
    } catch {
      // Fall back to the browser path below if the shell plugin is missing.
    }
  }
  try {
    const opened = window.open(url, '_blank', 'noopener,noreferrer');
    if (opened) opened.opener = null;
    return true;
  } catch {
    return false;
  }
}

/**
 * Anchor props for a safe external link: native new-tab behavior in browsers,
 * and the Tauri shell plugin in the desktop app on Windows/Linux/macOS.
 */
export function externalLinkProps(raw: string | undefined | null) {
  const url = normalizeExternalUrl(raw);
  return {
    href: url || undefined,
    target: '_blank',
    rel: 'noopener noreferrer',
    onClick: (event: MouseEvent<HTMLAnchorElement>) => {
      if (!url) {
        event.preventDefault();
        return;
      }
      if (isTauri()) {
        event.preventDefault();
        void openExternalUrl(url);
      }
    },
  };
}
