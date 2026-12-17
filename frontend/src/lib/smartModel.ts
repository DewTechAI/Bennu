/** Smart mode: pick the best installed model for the task at hand. */

import type { ModelInfo } from '../types';
import { isEmbedOnlyModel } from './model-capabilities';

export type SmartRole = 'vision' | 'coding' | 'reasoning' | 'fast' | 'general';

export interface SmartPick {
  model: string;
  role: SmartRole;
  reason: string;
}

export const ROLE_LABELS: Record<SmartRole, string> = {
  vision: 'Vision',
  coding: 'Coding',
  reasoning: 'Reasoning',
  fast: 'Quick chat',
  general: 'General',
};

const VISION_TASK =
  /\b(?:image|images|photo|picture|pictures|screenshot|screenshots|screen ?shot|diagram|chart|graph|vision|ocr|look at (?:this|the) (?:image|photo|picture|screenshot)|what(?:'s| is) in (?:this|the) (?:image|photo|picture|screenshot)|describe (?:this|the) (?:image|photo|picture|screenshot))\b/i;
const CODING_TASK =
  /```|\b(?:code|coding|program|script|function|class|debug|bug|error|traceback|fix|refactor|implement|algorithm|compile|regex|sql|api|python|javascript|typescript|react|css|html|rust|java|c\+\+|backend|frontend|endpoint|unit test|git|docker|component)\b|\b(?:write|build|create|develop)\b.*\b(?:app|website|site|script|program|function|class|api|server|tool|game|page|component)\b/i;
const REASONING_TASK =
  /\b(?:prove|theorem|derivation|derive|step[- ]by[- ]step|math|calculate|compute|equation|logic|puzzle|riddle|optimi[sz]e|optimi[sz]ation|complexity|trade[- ]?offs?|architecture|distributed|analy[sz]e|analysis|compare|contrast|plan|strategy|why|in depth|detailed|research)\b/i;
const SIMPLE_CHAT =
  /^(?:hi|hello|hey|yo|thanks|thank you|ok|okay|yes|no|good (?:morning|afternoon|evening)|how are you|what'?s up)[\s!.,?]*$/i;

const VISION_MODEL =
  /vision|llava|bakllava|moondream|minicpm-v|llama3\.2-vision|gemma3|qwen[^:]*vl|internvl|pixtral|glm-4v|smolvlm/i;
const CODING_MODEL =
  /coder|codellama|codeqwen|starcoder|codegemma|deepseek-coder|devstral|codex/i;
const REASONING_MODEL =
  /deepseek-r1|(?:^|[:\-_/])r1(?:[:\-_/]|$)|qwq|reason|thinking|magistral|phi-?4|marco-o1|(?:^|[:\-_/])o[134]-|deepseek-reasoner/i;

const TARGETS: Record<SmartRole, number> = {
  fast: 1.5,
  general: 4,
  coding: 7,
  reasoning: 8,
  vision: 4,
};

export function classifySmartRole(text: string): SmartRole {
  const t = String(text || '').trim();
  if (!t) return 'general';
  if (VISION_TASK.test(t)) return 'vision';
  if (CODING_TASK.test(t)) return 'coding';
  if (REASONING_TASK.test(t)) return 'reasoning';
  if (t.length <= 70 || SIMPLE_CHAT.test(t)) return 'fast';
  return 'general';
}

export function paramBillion(id: string): number | null {
  const match = /(?:^|[:\-_/])(\d+(?:\.\d+)?)\s*b(?![a-z])/.exec(String(id || '').toLowerCase());
  if (!match) return null;
  const value = parseFloat(match[1]);
  return Number.isFinite(value) && value > 0 ? value : null;
}

function modelScore(id: string, role: SmartRole): number {
  const lower = id.toLowerCase();
  const isVision = VISION_MODEL.test(lower);
  const isCoding = CODING_MODEL.test(lower);
  const isReasoning = REASONING_MODEL.test(lower);
  let score = 0;

  if (role === 'vision') {
    if (isVision) score += 40;
    else score -= 25;
  } else if (role === 'coding') {
    if (isCoding) score += 32;
    else if (isReasoning) score += 8;
    if (isVision && !isCoding) score -= 4;
  } else if (role === 'reasoning') {
    if (isReasoning) score += 32;
    else if (isCoding) score += 6;
    if (isVision && !isReasoning) score -= 4;
  } else if (role === 'fast') {
    if (isCoding || isReasoning) score -= 6;
  } else {
    if (isCoding || isReasoning) score -= 4;
  }

  const size = paramBillion(id);
  if (size != null) {
    const distance = Math.abs(Math.log2(size / TARGETS[role]));
    score += Math.max(0, 10 - distance * 4);
    if (size <= 1.6) score += 1;
  } else {
    score += 2;
  }
  return score;
}

export function pickSmartModel(
  text: string,
  models: ModelInfo[],
  fallback = '',
): SmartPick {
  const role = classifySmartRole(text);
  const candidates = (models || []).filter(
    (m) => m && typeof m.id === 'string' && m.id && !isEmbedOnlyModel(m.id),
  );
  if (candidates.length === 0) {
    return {
      model: fallback,
      role,
      reason: fallback ? `Selected model (${ROLE_LABELS[role]})` : 'No model available',
    };
  }
  let best = candidates[0];
  let bestScore = -Infinity;
  for (const model of candidates) {
    const score = modelScore(model.id, role);
    if (score > bestScore) {
      best = model;
      bestScore = score;
    }
  }
  return {
    model: best.id,
    role,
    reason: `${ROLE_LABELS[role]} · ${best.id}`,
  };
}
