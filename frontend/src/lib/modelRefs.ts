/** Normalize custom model input the same way the backend does.
 *
 * Accepts Ollama names (qwen2.5:3b), hf.co/owner/repo:QUANT and Hugging Face
 * links (including blob .../model-Q4_K_M.gguf links). HF links become
 * hf.co/owner/repo[:quant] so Ollama can pull them directly.
 */

const SAFE_REF = /^[A-Za-z0-9][A-Za-z0-9._/@:+-]{0,199}$/;
const HF_URL = /^(?:https?:\/\/)?(?:www\.)?huggingface\.co\/([^?#\s]+)(?:\?([^\s#]*))?/i;
const REPO_PART = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;
const QUANT_PART = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;
const QUANT_IN_FILE = /(?:^|[-_.])((?:IQ\d(?:_[A-Z0-9]+)+|Q\d(?:_[A-Z0-9]+)+|F16|F32|BF16))\.gguf$/i;

export function normalizeModelRef(raw: string): string {
  const text = String(raw ?? '').trim().replace(/^["']+|["']+$/g, '').trim();
  if (!text) {
    throw new Error('Enter a model name or Hugging Face link.');
  }
  if (text.length > 200) {
    throw new Error('Model reference is too long (200 characters max).');
  }

  const url = HF_URL.exec(text);
  if (url) {
    if (url[0].length !== text.length) {
      throw new Error(
        'Use hf.co/owner/repo:Q4_K_M or a Hugging Face link (no spaces or trailing text).',
      );
    }
    const pathPart = url[1];
    const query = url[2] || '';
    const segments = pathPart.split('/').filter(Boolean);
    if (segments.length < 2) {
      throw new Error(
        'Hugging Face link needs owner/repo, e.g. https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF',
      );
    }
    const owner = segments[0];
    let repo = segments[1];
    let quant = '';
    if (repo.includes(':')) {
      const idx = repo.indexOf(':');
      quant = repo.slice(idx + 1);
      repo = repo.slice(0, idx);
    }
    if (!REPO_PART.test(owner) || !REPO_PART.test(repo)) {
      throw new Error('That Hugging Face repository name looks invalid.');
    }
    if (!quant) {
      for (const segment of segments.slice(2)) {
        if (segment.toLowerCase().endsWith('.gguf')) {
          const found = QUANT_IN_FILE.exec(segment);
          if (found) quant = found[1];
          break;
        }
      }
    }
    if (!quant && query) {
      const params = new URLSearchParams(query);
      const values = params.get('quant') || params.get('q');
      if (values) {
        quant = values;
      } else {
        const tail = text.slice(text.lastIndexOf(':') + 1);
        if (tail && !tail.includes('/') && QUANT_PART.test(tail)) quant = tail;
      }
    }
    if (quant && !QUANT_PART.test(quant)) {
      throw new Error('Quantization tag looks invalid (e.g. Q4_K_M).');
    }
    return `hf.co/${owner}/${repo}${quant ? `:${quant}` : ''}`;
  }

  if (text.toLowerCase().startsWith('hf.co/')) {
    if (!SAFE_REF.test(text)) {
      throw new Error('Use hf.co/owner/repo:Q4_K_M (no spaces or shell characters).');
    }
    const body = text.slice('hf.co/'.length);
    const colon = body.indexOf(':');
    const repoPart = colon >= 0 ? body.slice(0, colon) : body;
    const quantPart = colon >= 0 ? body.slice(colon + 1) : '';
    const repoParts = repoPart.split('/').filter(Boolean);
    if (repoParts.length < 2 || !repoParts.every((p) => REPO_PART.test(p))) {
      throw new Error('Use hf.co/owner/repo:Q4_K_M.');
    }
    if (colon >= 0 && !QUANT_PART.test(quantPart)) {
      throw new Error('Quantization tag looks invalid (e.g. Q4_K_M).');
    }
    return text;
  }

  if (!SAFE_REF.test(text) || text.startsWith('-')) {
    throw new Error(
      'Use a model name like qwen2.5:3b or hf.co/owner/repo:Q4_K_M (no spaces or shell characters).',
    );
  }
  return text;
}

export function isHfModelRef(model: string): boolean {
  return model.toLowerCase().startsWith('hf.co/');
}

export function hfTarget(repo: string, quant = 'Q4_K_M'): string {
  const cleanRepo = String(repo || '').trim().replace(/^\/+|\/+$/g, '');
  const cleanQuant = String(quant || '').trim();
  return `hf.co/${cleanRepo}${cleanQuant ? `:${cleanQuant}` : ''}`;
}

export const HF_QUANTS = ['Q4_K_M', 'Q4_K_S', 'Q5_K_M', 'Q8_0', 'F16'] as const;

/** Model IDs served directly by the hub cloud router (not by local Ollama). */
export const CLOUD_MODEL_PREFIXES = [
  'gpt-', 'o1-', 'o3-', 'o4-', 'claude-', 'gemini-',
  'openrouter/', 'atlascloud/', 'MiniMax-', 'custom/',
] as const;

export function isCloudModelRef(model: string): boolean {
  return CLOUD_MODEL_PREFIXES.some((prefix) => String(model || '').startsWith(prefix));
}
