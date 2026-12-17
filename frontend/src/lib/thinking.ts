/** Thinking levels mirroring src/ultron/server/thinking.py.
 *
 * `smart` picks a level from the task text; `low`, `high` and `max` are
 * explicit. The backend also applies temperature, token budget and a
 * reasoning directive from `thinking_level` on the chat request.
 */

export type ThinkingSetting = 'smart' | 'low' | 'high' | 'max';
export type ResolvedThinking = 'low' | 'high' | 'max';

export const THINKING_LEVELS: ThinkingSetting[] = ['smart', 'low', 'high', 'max'];

export interface ThinkingOption {
  value: ThinkingSetting;
  label: string;
  short: string;
  description: string;
}

export const THINKING_OPTIONS: ThinkingOption[] = [
  {
    value: 'smart',
    label: 'Smart',
    short: 'Smart',
    description: 'Pick the thinking depth automatically for each task',
  },
  {
    value: 'low',
    label: 'Low',
    short: 'Low',
    description: 'Quick, direct answers with minimal reasoning',
  },
  {
    value: 'high',
    label: 'High',
    short: 'High',
    description: 'Step-by-step reasoning for coding, math and multi-part questions',
  },
  {
    value: 'max',
    label: 'Max',
    short: 'Max',
    description: 'Deepest reasoning with more tokens and stricter checking',
  },
];

const SIMPLE_RE =
  /^(?:hi|hello|hey|yo|thanks|thank you|ok|okay|yes|no|good (?:morning|afternoon|evening)|how are you|what'?s up)[\s!.,?]*$/i;
const HIGH_RE =
  /```|\b(?:code|coding|program|script|function|class|debug|bug|error|fix|refactor|implement|algorithm|compile|regex|sql|api|python|javascript|typescript|react|css|html|rust|java|c\+\+|explain|calculate|compute|solve|equation|math|analy[sz]e|compare|contrast|plan|strategy|design|research|summari[sz]e|summary|report|essay|outline)\b|\b(?:write|build|create|develop)\b.*\b(?:app|website|site|script|program|function|class|api|server|tool|game|page|component)\b/i;
const MAX_RE =
  /\b(?:prove|theorem|derivation|step[- ]by[- ]step|architecture|distributed|optimi[sz]e|optimi[sz]ation|complexity|trade[- ]?offs?|comprehensive|in[- ]depth|detailed (?:plan|analysis|guide)|all edge cases)\b/i;
const SIMPLE_QUESTION_RE = /^(?:what|who|when|where|which)\s+(?:is|are|was|were)\s+.+\?$/i;

export function classifyTask(text: string): ResolvedThinking {
  const t = String(text || '').trim();
  if (!t) return 'low';
  if (t.length <= 60 && SIMPLE_RE.test(t)) return 'low';
  if (t.length <= 80 && SIMPLE_QUESTION_RE.test(t)) return 'low';
  let score = 0;
  if (t.includes('```')) score += 2;
  if (HIGH_RE.test(t)) score += 2;
  if (MAX_RE.test(t)) score += 4;
  if (t.length > 600) score += 2;
  else if (t.length > 220) score += 1;
  if ((t.match(/\?/g) || []).length >= 2) score += 1;
  if (/(?:^|\n)\s*(?:\d+[.)]|[-*])\s+\S/.test(t)) score += 1;
  if (score >= 4) return 'max';
  if (score >= 2 || t.length >= 120) return 'high';
  return 'low';
}

export function isThinkingSetting(value: unknown): value is ThinkingSetting {
  return typeof value === 'string' && (THINKING_LEVELS as string[]).includes(value);
}

/** Resolve a setting (possibly `smart`) to the level sent to the backend. */
export function resolveThinking(setting: string | undefined, text = ''): ResolvedThinking {
  const key = String(setting || '').trim().toLowerCase();
  if (key === 'smart') return classifyTask(text);
  if (key === 'high' || key === 'max' || key === 'low') return key;
  return classifyTask(text);
}
